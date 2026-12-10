"""LightGBM / XGBoost / CatBoost 训练、早停与 Optuna 调参。

函数签名只接受 Train 与 Valid，Holdout 无法进入任何训练或调参过程。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from src.metrics.risk_metrics import compute_auc


class CategoryEncoder:
    """类别编码，全部字典仅来自 Train。

    低基数（<= max_levels）：整数编码，缺失与未见类别共用末位编码 len(字典)，作为原生类别特征；
    高基数：替换为该类别在 Train 中的频率（未见/缺失为 0），作为数值特征，避免类别分裂过拟合。
    """

    def __init__(self, max_levels: int = 200) -> None:
        self.max_levels = max_levels
        self.maps: dict[str, dict[str, int]] = {}
        self.freq: dict[str, dict[str, float]] = {}

    def fit(self, train: pd.DataFrame, features: list[str]) -> "CategoryEncoder":
        for c in features:
            s = train[c]
            if pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
                continue
            vc = s.dropna().astype(str).value_counts()
            if len(vc) <= self.max_levels:
                self.maps[c] = {v: i for i, v in enumerate(sorted(vc.index))}
            else:
                self.freq[c] = (vc / len(s)).to_dict()
        return self

    def transform(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        cols = {}
        for c in features or list(df.columns):
            s = df[c]
            if c in self.maps:
                m = self.maps[c]
                cols[c] = s.astype(object).map(lambda v, m=m: len(m) if pd.isna(v) else m.get(str(v), len(m))).astype("int32")
            elif c in self.freq:
                f = self.freq[c]
                cols[c] = s.astype(object).map(lambda v, f=f: 0.0 if pd.isna(v) else f.get(str(v), 0.0)).astype("float32")
            else:
                cols[c] = s.astype("float32")
        return pd.DataFrame(cols, index=df.index)

    @property
    def cats(self) -> list[str]:
        return list(self.maps)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps({"max_levels": self.max_levels, "maps": self.maps, "freq": self.freq}, ensure_ascii=False),
                        encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "CategoryEncoder":
        d = json.loads(path.read_text(encoding="utf-8"))
        enc = cls(d["max_levels"])
        enc.maps, enc.freq = d["maps"], d["freq"]
        return enc


@dataclass
class Fitted:
    name: str
    model: Any
    features: list[str]
    best_iter: int
    seconds: float
    params: dict[str, Any] = field(default_factory=dict)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        x = x[self.features]
        if isinstance(self.model, lgb.Booster):
            return self.model.predict(x, num_iteration=self.best_iter)
        if isinstance(self.model, xgb.Booster):
            return self.model.predict(xgb.DMatrix(x), iteration_range=(0, self.best_iter))
        return self.model.predict_proba(x)[:, 1]


def lgb_default_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return {"objective": "binary", "metric": "auc", "learning_rate": cfg["gbdt"]["learning_rate"],
            "seed": cfg["seed"], "deterministic": True, "force_row_wise": True, "verbosity": -1,
            "num_threads": cfg["runtime"]["model_threads"]}


def train_lgb(xtr: pd.DataFrame, ytr: pd.Series, xva: pd.DataFrame, yva: pd.Series, cats: list[str],
              cfg: dict[str, Any], rounds: int, extra: dict[str, Any] | None = None, name: str = "lgb",
              trial: optuna.Trial | None = None, weight: np.ndarray | None = None) -> Fitted:
    p = lgb_default_params(cfg) | (extra or {})
    t0 = time.perf_counter()
    cat = [c for c in cats if c in xtr.columns]
    dtr = lgb.Dataset(xtr, ytr, weight=weight, categorical_feature=cat, free_raw_data=False)   # 样本权重只作用于 Train
    dva = lgb.Dataset(xva, yva, reference=dtr, categorical_feature=cat, free_raw_data=False)
    m = lgb.train(p, dtr, rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(cfg["gbdt"]["early_stopping_rounds"], verbose=False)])
    return Fitted(name, m, list(xtr.columns), int(m.best_iteration or rounds), time.perf_counter() - t0, p)


def select_by_gain(f: Fitted, keep: float) -> list[str]:
    """保留累计 gain 达到 keep 的特征（重要性来自 Train 拟合的模型）。"""
    g = pd.Series(f.model.feature_importance("gain", iteration=f.best_iter), index=f.features).sort_values(ascending=False)
    g = g[g > 0]
    share = g.cumsum() / g.sum()
    return g.index[: int((share < keep).sum()) + 1].tolist()


def tune_lgb(xtr: pd.DataFrame, ytr: pd.Series, xva: pd.DataFrame, yva: pd.Series, cats: list[str],
             cfg: dict[str, Any], rounds: int, n_trials: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Optuna TPE，目标为 Valid AUC；scale_pos_weight 纳入搜索以处理类别不平衡。"""
    ratio = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))

    def objective(t: optuna.Trial) -> float:
        p = {"num_leaves": t.suggest_int("num_leaves", 15, 127, log=True),
             "min_data_in_leaf": t.suggest_int("min_data_in_leaf", 50, 2000, log=True),
             "feature_fraction": t.suggest_float("feature_fraction", 0.1, 0.8),
             "bagging_fraction": t.suggest_float("bagging_fraction", 0.5, 1.0), "bagging_freq": 1,
             "lambda_l1": t.suggest_float("lambda_l1", 1e-3, 10, log=True),
             "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 100, log=True),
             "scale_pos_weight": t.suggest_float("scale_pos_weight", 1.0, ratio, log=True)}
        f = train_lgb(xtr, ytr, xva, yva, cats, cfg, rounds, p)
        t.set_user_attr("best_iter", f.best_iter)
        t.set_user_attr("seconds", f.seconds)
        return compute_auc(yva, f.predict(xva))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    st.optimize(objective, n_trials=n_trials)
    hist = [{"trial": t.number, "valid_auc": t.value, **t.params, **t.user_attrs} for t in st.trials]
    return st.best_params | {"bagging_freq": 1}, hist


def train_xgb(xtr: pd.DataFrame, ytr: pd.Series, xva: pd.DataFrame, yva: pd.Series,
              cfg: dict[str, Any], rounds: int) -> Fitted:
    p = {"objective": "binary:logistic", "eval_metric": "auc", "eta": cfg["gbdt"]["learning_rate"], "max_depth": 6,
         "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.5, "lambda": 5, "tree_method": "hist",
         "seed": cfg["seed"], "nthread": cfg["runtime"]["model_threads"]}
    t0 = time.perf_counter()
    m = xgb.train(p, xgb.DMatrix(xtr, ytr), rounds, evals=[(xgb.DMatrix(xva, yva), "valid")],
                  early_stopping_rounds=cfg["gbdt"]["early_stopping_rounds"], verbose_eval=False)
    return Fitted("xgb", m, list(xtr.columns), m.best_iteration + 1, time.perf_counter() - t0, p)


def train_cat(xtr: pd.DataFrame, ytr: pd.Series, xva: pd.DataFrame, yva: pd.Series, cats: list[str],
              cfg: dict[str, Any], rounds: int) -> Fitted:
    p = {"loss_function": "Logloss", "eval_metric": "AUC", "learning_rate": cfg["gbdt"]["learning_rate"], "depth": 6,
         "l2_leaf_reg": 5, "random_seed": cfg["seed"], "thread_count": cfg["runtime"]["model_threads"],
         "allow_writing_files": False, "verbose": False}
    t0 = time.perf_counter()
    m = cb.CatBoostClassifier(iterations=rounds, **p)
    m.fit(xtr, ytr, cat_features=[c for c in cats if c in xtr.columns], eval_set=(xva, yva),
          early_stopping_rounds=cfg["gbdt"]["early_stopping_rounds"], use_best_model=True)
    return Fitted("cat", m, list(xtr.columns), int(m.tree_count_), time.perf_counter() - t0, p)


def rank_average(preds: list[np.ndarray]) -> np.ndarray:
    """同一数据集内的百分位秩平均。"""
    return np.mean([pd.Series(p).rank(pct=True).to_numpy() for p in preds], axis=0)


def fit_lgb_on(df: pd.DataFrame, feats: list[str], split: pd.Series, cfg: dict[str, Any], rounds: int,
               extra: dict[str, Any] | None = None, weight: np.ndarray | None = None) -> tuple[np.ndarray, Fitted]:
    """在给定切分上训练 LightGBM（编码字典只 fit Train，早停只用 Valid，Valid 不加权），返回全部行的预测。
    weight 与 Train 行一一对应（可选，用于时间衰减加权）。"""
    tr, va = (split == "train").to_numpy(), (split == "valid").to_numpy()
    enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(df[tr], feats)
    x = enc.transform(df, feats)
    f = train_lgb(x[tr], df["y"][tr], x[va], df["y"][va], enc.cats, cfg, rounds, extra, weight=weight)
    return f.predict(x), f


_KIND = {lgb.Booster: ("lgb", ".lgb.txt"), xgb.Booster: ("xgb", ".xgb.json"), cb.CatBoostClassifier: ("cat", ".cbm")}


def save_fitted(f: Fitted, out_dir: Path, key: str) -> Path:
    """落盘模型与元数据（特征顺序、best_iter、参数），供事后解释/复核时免重训加载。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    kind, ext = _KIND[type(f.model)]
    path = out_dir / f"{key}{ext}"
    if kind == "lgb":
        f.model.save_model(str(path), num_iteration=f.best_iter)
    else:
        f.model.save_model(str(path))
    meta = {"key": key, "kind": kind, "file": path.name, "name": f.name, "features": f.features, "best_iter": f.best_iter,
            "seconds": f.seconds, "params": {k: v for k, v in f.params.items() if isinstance(v, (int, float, str, bool))}}
    (out_dir / f"{key}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_fitted(out_dir: Path, key: str) -> Fitted:
    meta = json.loads((out_dir / f"{key}.meta.json").read_text(encoding="utf-8"))
    path = str(out_dir / meta["file"])
    if meta["kind"] == "lgb":
        m: Any = lgb.Booster(model_file=path)
    elif meta["kind"] == "xgb":
        m = xgb.Booster()
        m.load_model(path)
    else:
        m = cb.CatBoostClassifier()
        m.load_model(path)
    return Fitted(meta["name"], m, meta["features"], meta["best_iter"], meta["seconds"], meta["params"])
