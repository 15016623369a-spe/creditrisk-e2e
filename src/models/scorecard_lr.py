"""WOE + L2 逻辑回归评分卡：共线性治理、系数方向校验、PDO 刻度。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features.binning_woe import WOEBinner


def vif_values(x: pd.DataFrame) -> pd.Series:
    """VIF_j = [R^{-1}]_jj，R 为相关矩阵（等价于 1/(1-R_j^2)）。"""
    if x.shape[1] < 2:
        return pd.Series(1.0, index=x.columns)
    r = np.corrcoef(x.to_numpy(), rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(r)), index=x.columns)


def scale_params(base_score: float, base_odds: float, pdo: float) -> tuple[float, float]:
    """Score = A - B*ln(odds_bad)；B = PDO/ln2；A 使 odds=base_odds 时得分为 base_score。"""
    b = pdo / np.log(2)
    return base_score + b * np.log(base_odds), b


@dataclass
class ScorecardModel:
    cfg: dict[str, Any]
    seed: int = 42
    binner: WOEBinner | None = None
    features: list[str] = field(default_factory=list)
    coef: np.ndarray | None = None
    intercept: float = 0.0
    log: dict[str, Any] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, y: pd.Series, candidates: list[str]) -> "ScorecardModel":
        """全部筛选与拟合仅使用 Train。"""
        sc, bn = self.cfg["scorecard"], self.cfg["binning"]
        miss = train[candidates].isna().mean()
        high_miss = [c for c in candidates if miss[c] > sc["max_missing"]]          # 缺失率过高（仅看 Train）
        candidates = [c for c in candidates if c not in set(high_miss)]
        self.binner = WOEBinner(**bn, seed=self.seed, n_jobs=self.cfg["runtime"]["model_threads"]).fit(train, y, candidates)
        iv = self.binner.iv_table()
        keep = iv[iv["iv"] >= sc["iv_min"]]["feature"].tolist()
        self.log = {"n_dropped_high_missing": len(high_miss), "n_candidates": len(candidates), "n_binned": len(iv), "n_iv_pass": len(keep)}
        if not keep:
            raise ValueError("没有特征通过 IV 门槛")
        w = self.binner.transform(train, keep)
        corr = np.abs(np.corrcoef(w.to_numpy(), rowvar=False)).reshape(len(keep), len(keep))
        sel: list[int] = []                                     # 按 IV 降序贪心：与已选特征 |r|>阈值则剔除
        for i in range(len(keep)):
            if all(corr[i, j] <= sc["corr_max"] for j in sel):
                sel.append(i)
        feats = [keep[i] for i in sel]
        self.log["n_corr_pass"] = len(feats)
        feats = feats[: sc["max_features"]]
        dropped_vif = []
        while len(feats) > 1:
            v = vif_values(w[feats])
            if v.max() < sc["vif_max"]:
                break
            dropped_vif.append({"feature": v.idxmax(), "vif": float(v.max())})
            feats.remove(v.idxmax())
        dropped_sign = []
        while True:
            lr = LogisticRegression(C=sc["C"], max_iter=1000, solver="lbfgs")
            lr.fit(w[feats], y)
            c = lr.coef_[0]
            if c.min() > 0:
                break
            j = int(c.argmin())
            dropped_sign.append({"feature": feats[j], "coef": float(c[j])})
            feats.pop(j)
            if not feats:
                raise ValueError("符号校验后无剩余特征")
        self.features, self.coef, self.intercept = feats, c, float(lr.intercept_[0])
        self.log |= {"dropped_vif": dropped_vif, "dropped_sign_reversal": dropped_sign,
                     "n_final": len(feats), "max_vif": float(vif_values(w[feats]).max()),
                     "all_coef_positive": bool((c > 0).all())}
        return self

    def logit(self, df: pd.DataFrame) -> np.ndarray:
        return self.binner.transform(df, self.features).to_numpy() @ self.coef + self.intercept

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(df)))

    def score(self, df: pd.DataFrame) -> np.ndarray:
        s = self.cfg["scorecard"]
        a, b = scale_params(s["base_score"], s["base_odds"], s["pdo"])
        return a - b * self.logit(df)

    def scorecard_table(self) -> pd.DataFrame:
        """打分明细：总分 = 基础分 + Σ 各特征命中箱 points。"""
        s = self.cfg["scorecard"]
        a, b = scale_params(s["base_score"], s["base_odds"], s["pdo"])
        rows = [{"feature": "BASE", "bin": "-", "points": a - b * self.intercept}]
        for f, c in zip(self.features, self.coef):
            fb = self.binner.bins[f]
            for r in fb.table.itertuples():
                rows.append({"feature": f, "bin": r.label, "n": r.n, "share": r.share, "bad_rate": r.bad_rate,
                             "woe": r.woe, "coef": c, "iv": fb.iv, "points": -b * c * r.woe})
        t = pd.DataFrame(rows)
        t["points"] = t["points"].round(4)
        return t
