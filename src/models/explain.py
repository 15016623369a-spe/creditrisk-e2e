"""SHAP 全局与局部归因图（原生 TreeSHAP，截断到 best_iter，带可加性校验）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import catboost as cb
import lightgbm as lgb
import shap
import xgboost as xgb

from src.models.gbdt_trainer import Fitted


def tree_contributions(f: Fitted, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """用各库原生 TreeSHAP 计算贡献值（log-odds 尺度），严格截断到预测实际使用的树（best_iter）。

    返回 (n×p 贡献矩阵, 每行基准值)。并校验可加性：贡献和 + 基准值 = 模型预测的 log-odds，不满足即报错。
    """
    x = x[f.features]
    if isinstance(f.model, lgb.Booster):
        c = f.model.predict(x, num_iteration=f.best_iter, pred_contrib=True)
    elif isinstance(f.model, xgb.Booster):
        c = f.model.predict(xgb.DMatrix(x), pred_contribs=True, iteration_range=(0, f.best_iter))
    else:
        c = f.model.get_feature_importance(cb.Pool(x, cat_features=f.model.get_cat_feature_indices()), type="ShapValues")
    c = np.asarray(c, dtype=float)
    sv, base = c[:, :-1], c[:, -1]
    p = np.clip(f.predict(x), 1e-12, 1 - 1e-12)
    err = float(np.max(np.abs(sv.sum(axis=1) + base - np.log(p / (1 - p)))))
    if err > 1e-3:
        raise ValueError(f"SHAP 可加性校验失败：最大误差 {err:.2e}")
    return sv, base


def shap_report(f: Fitted, x: pd.DataFrame, out: Path, top: int = 20) -> tuple[pd.DataFrame, dict[str, Any]]:
    """生成全局重要性、蜂群图与最高风险客户的局部瀑布图（log-odds 尺度），返回重要性表与可加性校验信息。"""
    x = x[f.features]
    sv, base = tree_contributions(f, x)
    p = np.clip(f.predict(x), 1e-12, 1 - 1e-12)
    info = {"rows": int(len(x)), "n_features": len(f.features), "best_iter": f.best_iter,
            "method": "原生 TreeSHAP 贡献（LightGBM pred_contrib / XGBoost pred_contribs / CatBoost ShapValues），截断到 best_iter",
            "additivity_max_abs_err": float(np.max(np.abs(sv.sum(axis=1) + base - np.log(p / (1 - p)))))}
    e = shap.Explanation(values=sv, base_values=base, data=x.to_numpy(dtype=float), feature_names=f.features)
    for name, fn in (("shap_global_bar.png", lambda: shap.plots.bar(e, max_display=top, show=False)),
                     ("shap_beeswarm.png", lambda: shap.plots.beeswarm(e, max_display=top, show=False)),
                     ("shap_local_waterfall.png",
                      lambda: shap.plots.waterfall(e[int(sv.sum(axis=1).argmax())], max_display=12, show=False))):
        plt.figure()
        fn()
        plt.savefig(out / name, dpi=160, bbox_inches="tight")
        plt.close("all")
    imp = pd.DataFrame({"feature": f.features, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)
    return imp, info
