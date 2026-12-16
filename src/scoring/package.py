"""离线评分包：把训练好的评分卡、冠军 GBDT、校准器与冻结阈值固定成一个可单独加载的目录，按行打分。

包内容（全部来自训练流水线，不在此重新拟合）：
- manifest.json：版本、输入特征清单与类型、冠军模型文件与最佳迭代轮次、规则与配置的内容哈希，以及下面每个模型文件的 SHA-256；
- scorecard.json：评分卡入模特征、每个特征的分箱边界 / 类别排序 / WOE / 缺失归箱、LR 系数与截距、PDO 刻度；
- 冠军模型文件（LightGBM 文本 / XGBoost JSON / CatBoost）、模型元数据与 category_encoder.json；
- delivery.json（交付清单）：manifest.json 的 SHA-256、Platt 参数与冻结阈值。

加载时必须给出交付清单的 SHA-256（由导出方记录在 artifacts/scoring_replay.json）。解析任何模型文件之前依次校验：
交付清单摘要、包版本、manifest 摘要、每个模型文件摘要；任何一项不符即拒绝加载（PackageIntegrityError）。

打分逐行独立：输入先按清单校验与转换类型（缺列、数值列出现非数值即报错），不使用批次内的排名或分位数，
因此同一申请单独打分与混在任意批次中打分结果相同。批次内百分位秩平均（V4_rank_avg）依赖批次构成，不放进评分包。
评分包的输入是特征表的一行（DuckDB 特征层之后），不重放原始多表 SQL。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.gbdt_trainer import CategoryEncoder, load_fitted

PACKAGE_VERSION = 2


class PackageIntegrityError(ValueError):
    """评分包内容与清单不符：拒绝加载。"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha16(path: Path) -> str:
    return sha256(path)[:16]


# ---------------- 导出 ----------------
def scorecard_to_dict(sc: Any, scale: tuple[float, float]) -> dict[str, Any]:
    """ScorecardModel → 纯数据：每个入模特征的分箱规则与 WOE、系数、截距、刻度 (A, B)，Score = A − B·logit。"""
    bins = {}
    for f in sc.features:
        b = sc.binner.bins[f]
        bins[f] = {"is_cat": bool(b.is_cat), "edges": [float(e) for e in b.edges], "woe": {str(int(k)): float(v) for k, v in b.woe.items()},
                   "cat_rank": {str(k): float(v) for k, v in (b.cat_rank or {}).items()}, "missing_to": int(b.missing_to)}
    return {"features": list(sc.features), "coef": [float(c) for c in sc.coef], "intercept": float(sc.intercept),
            "scale_offset": float(scale[0]), "scale_factor": float(scale[1]), "bins": bins}


def export_package(out: Path, *, scorecard: dict[str, Any], champion_key: str, model_dir: Path, platt: tuple[float, float],
                   thresholds: dict[str, Any], input_schema: dict[str, str], provenance: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """导出评分包，返回 (manifest, 交付清单 delivery.json 的 SHA-256)。"""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    meta = json.loads((model_dir / f"{champion_key}.meta.json").read_text(encoding="utf-8"))
    for f in (meta["file"], f"{champion_key}.meta.json", "category_encoder.json"):
        shutil.copy2(model_dir / f, out / f)
    (out / "scorecard.json").write_text(json.dumps(scorecard, ensure_ascii=False), encoding="utf-8")
    need = sorted(set(scorecard["features"]) | set(meta["features"]))
    files = {f: sha256(out / f) for f in ("scorecard.json", meta["file"], f"{champion_key}.meta.json", "category_encoder.json")}
    manifest = {
        "package_version": PACKAGE_VERSION,
        "input": {"features": need, "types": {f: input_schema[f] for f in need},
                  "note": "特征表的一行（DuckDB 特征层之后）；数值列可为空，类别列取原始字符串，未见过的类别按缺失 / 末位编码处理"},
        "scorecard": {"file": "scorecard.json", "n_features": len(scorecard["features"])},
        "champion": {"key": champion_key, "kind": meta["kind"], "file": meta["file"], "best_iter": meta["best_iter"],
                     "n_features": len(meta["features"]), "encoder": "category_encoder.json"},
        "files_sha256": files,
        "provenance": provenance,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    delivery = {"package_version": PACKAGE_VERSION, "manifest_sha256": sha256(out / "manifest.json"),
                "calibration": {"method": "platt", "fit_split": "valid", "slope": platt[0], "intercept": platt[1], "applies_to": "冠军原始概率"},
                "thresholds": {k: thresholds[k] for k in ("base_cut", "challenger_cut", "rate", "target_bad_rate", "fit_split", "fit_weeks",
                                                          "score_scale", "tie_policy", "models")}}
    (out / "delivery.json").write_text(json.dumps(delivery, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest | {"calibration": delivery["calibration"], "thresholds": delivery["thresholds"]}, sha256(out / "delivery.json")


def verify_package(root: Path, expected_delivery_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """解析模型文件前的完整性校验，返回 (manifest, delivery)。"""
    d_path, m_path = root / "delivery.json", root / "manifest.json"
    if not expected_delivery_sha256:
        raise PackageIntegrityError("必须给出交付清单的 SHA-256 才能加载评分包")
    if sha256(d_path) != expected_delivery_sha256:
        raise PackageIntegrityError("交付清单（阈值 / 校准 / manifest 摘要）与登记的摘要不符")
    delivery = json.loads(d_path.read_text(encoding="utf-8"))
    if delivery.get("package_version") != PACKAGE_VERSION:
        raise PackageIntegrityError(f"评分包版本 {delivery.get('package_version')} 与加载器版本 {PACKAGE_VERSION} 不符")
    if sha256(m_path) != delivery["manifest_sha256"]:
        raise PackageIntegrityError("manifest.json 与交付清单登记的摘要不符")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    if manifest.get("package_version") != PACKAGE_VERSION:
        raise PackageIntegrityError("manifest 版本与加载器版本不符")
    bad = [f for f, h in manifest["files_sha256"].items() if not (root / f).is_file() or sha256(root / f) != h]
    if bad:
        raise PackageIntegrityError(f"以下文件与清单摘要不符或缺失：{bad}")
    return manifest, delivery


# ---------------- 加载与打分 ----------------
def platt_transform(p: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Platt 映射（与 src/models/calibration.PlattCalibrator.predict 相同：先转 float64、截断到 [1e-9, 1 − 1e-9] 再取 logit）。"""
    q = np.clip(np.asarray(p, dtype="float64"), 1e-9, 1 - 1e-9)
    return 1 / (1 + np.exp(-(slope * np.log(q / (1 - q)) + intercept)))


class ScoringPackage:
    """只依赖评分包目录：load → validate → score。"""

    def __init__(self, root: Path, expected_delivery_sha256: str) -> None:
        self.root = root
        manifest, delivery = verify_package(root, expected_delivery_sha256)       # 先校验，后解析
        self.manifest = manifest | {"calibration": delivery["calibration"], "thresholds": delivery["thresholds"]}
        self.sc = json.loads((root / "scorecard.json").read_text(encoding="utf-8"))
        ch = self.manifest["champion"]
        self.champion = load_fitted(root, ch["key"])
        self.encoder = CategoryEncoder.from_json(root / ch["encoder"])
        self.types = self.manifest["input"]["types"]
        self._woe = {f: (np.array(sorted(int(k) for k in b["woe"])), np.array([b["woe"][str(k)] for k in sorted(int(k) for k in b["woe"])]))
                     for f, b in self.sc["bins"].items()}

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """缺列报错；数值列转 float64（非数值报错）；类别列转 object 字符串，空值为 None。"""
        miss = [f for f in self.types if f not in df.columns]
        if miss:
            raise KeyError(f"缺少 {len(miss)} 个输入特征：{miss[:5]}")
        cols = {}
        for f, t in self.types.items():
            s = df[f]
            if t == "numeric":
                cols[f] = pd.to_numeric(s.astype(object).where(s.notna(), None), errors="raise").astype("float64")
            else:
                cols[f] = s.astype(object).map(lambda v: None if pd.isna(v) else str(v))
        return pd.DataFrame(cols, index=df.index)

    def _woe_matrix(self, x: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(x), len(self.sc["features"])))
        for j, f in enumerate(self.sc["features"]):
            b = self.sc["bins"][f]
            if b["is_cat"]:
                r = b["cat_rank"]
                v = x[f].map(lambda u: np.nan if u is None else r.get(u, r.get("__OTHER__", np.nan))).to_numpy(dtype=float)
            else:
                v = x[f].to_numpy(dtype=float)
            edges = np.asarray(b["edges"], dtype=float)
            ix = np.where(np.isnan(v), -1 if b["missing_to"] == -1 else b["missing_to"], np.searchsorted(edges, v, side="left"))
            keys, vals = self._woe[f]
            out[:, j] = vals[np.searchsorted(keys, ix)]
        return out

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self.validate(df)
        logit = self._woe_matrix(x) @ np.asarray(self.sc["coef"]) + self.sc["intercept"]
        v1 = 1.0 / (1.0 + np.exp(-logit))
        # XGBoost 等模型输出 float32：先转 float64 再校准，与训练时的 PlattCalibrator 一致（否则 logit 在 float32 精度下计算）
        raw = np.asarray(self.champion.predict(self.encoder.transform(x, self.champion.features)), dtype="float64")
        cal = self.manifest["calibration"]
        platt = platt_transform(raw, cal["slope"], cal["intercept"])
        th = self.manifest["thresholds"]
        out = pd.DataFrame({"v1_pd": v1, "v1_points": self.sc["scale_offset"] - self.sc["scale_factor"] * logit,
                            "champion_pd_raw": raw, "champion_pd_platt": platt}, index=df.index)
        if th.get("base_cut") is not None and th.get("challenger_cut") is not None:      # 冻结阈值不可行时不给批准决策
            out["v1_approve"], out["champion_approve"] = v1 <= th["base_cut"], raw <= th["challenger_cut"]
        return out
