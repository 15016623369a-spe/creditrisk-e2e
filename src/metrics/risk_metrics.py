"""手写风控核心指标（纯 NumPy / Pandas）。约定：y=1 为坏客户，score 越大风险越高。"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _check(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray]:
    y, s = np.asarray(y_true, dtype=float), np.asarray(y_score, dtype=float)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true 与 y_score 必须为等长一维数组")
    if not np.isin(y, (0, 1)).all() or y.min() == y.max():
        raise ValueError("y_true 必须同时包含 0 与 1")
    if np.isnan(s).any():
        raise ValueError("y_score 含 NaN")
    return y, s


def compute_auc(y_true: Any, y_score: Any) -> float:
    """Mann-Whitney U：AUC = (R_bad - n1(n1+1)/2) / (n1*n0)，并列分取平均秩。"""
    y, s = _check(y_true, y_score)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)
    avg_rank = end - (cnt - 1) / 2.0            # 该取值所占名次区间的中点（1-based）
    r_bad = avg_rank[inv][y == 1].sum()
    n1, n0 = y.sum(), (1 - y).sum()
    return float((r_bad - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def compute_ks(y_true: Any, y_score: Any) -> tuple[float, float]:
    """KS = max_t |F_bad(t) - F_good(t)|，返回 (KS, 取到最大值的分数阈值)。"""
    y, s = _check(y_true, y_score)
    uniq, inv = np.unique(s, return_inverse=True)
    bad = np.bincount(inv, weights=y, minlength=len(uniq))
    good = np.bincount(inv, weights=1 - y, minlength=len(uniq))
    gap = np.abs(np.cumsum(bad) / bad.sum() - np.cumsum(good) / good.sum())
    i = int(gap.argmax())
    return float(gap[i]), float(uniq[i])


def compute_gini(y_true: Any, y_score: Any) -> float:
    """Gini = 2*AUC - 1。"""
    return 2.0 * compute_auc(y_true, y_score) - 1.0


def compute_lift_table(y_true: Any, y_score: Any, n_bins: int = 10) -> pd.DataFrame:
    """按风险从高到低等分，第 1 箱风险最高。

    lift = 箱坏账率 / 总坏账率；capture_rate = 箱坏样本 / 全部坏样本。
    """
    y, s = _check(y_true, y_score)
    order = np.argsort(-s, kind="stable")
    rows = [{"decile": i + 1, "n": len(ix), "bads": y[ix].sum(), "min_score": s[ix].min()}
            for i, ix in enumerate(np.array_split(order, n_bins))]
    t = pd.DataFrame(rows)
    base = y.mean()
    t["bad_rate"] = t["bads"] / t["n"]
    t["capture_rate"] = t["bads"] / y.sum()
    t["cum_capture_rate"] = t["capture_rate"].cumsum()
    t["lift"] = t["bad_rate"] / base
    t["cum_lift"] = t["bads"].cumsum() / t["n"].cumsum() / base
    return t


def compute_woe_iv(feature_binned: Any, y_true: Any, eps: float = 1e-6) -> tuple[pd.DataFrame, float]:
    """WOE_i = ln(Bad%_i / Good%_i)；IV = Σ (Bad%_i - Good%_i) * WOE_i。

    占比加 eps 防零除；NaN 视为独立箱。
    """
    f = pd.Series(np.asarray(feature_binned)).astype(object)
    f = f.where(f.notna(), "Missing")
    y = np.asarray(y_true, dtype=float)
    g = pd.DataFrame({"bin": f.to_numpy(), "y": y}).groupby("bin", sort=False)["y"]
    t = pd.DataFrame({"n": g.size(), "bads": g.sum()})
    t["goods"] = t["n"] - t["bads"]
    t["share"] = t["n"] / t["n"].sum()
    t["bad_rate"] = t["bads"] / t["n"]
    t["bad_pct"] = t["bads"] / t["bads"].sum() + eps
    t["good_pct"] = t["goods"] / t["goods"].sum() + eps
    t["woe"] = np.log(t["bad_pct"] / t["good_pct"])
    t["iv"] = (t["bad_pct"] - t["good_pct"]) * t["woe"]
    return t.reset_index(), float(t["iv"].sum())


def psi_level(psi: float) -> str:
    """业界经验分级：<0.1 稳定；0.1–0.25 关注；>0.25 显著漂移。"""
    return "stable" if psi < 0.1 else ("watch" if psi <= 0.25 else "significant_drift")


def _psi_from_pct(e: np.ndarray, a: np.ndarray, eps: float) -> float:
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(((a - e) * np.log(a / e)).sum())


def compute_psi(expected: Any, actual: Any, bins: int = 10, eps: float = 1e-6) -> tuple[float, str]:
    """PSI = Σ (A_i - E_i) * ln(A_i / E_i)。

    切点仅由 expected（Train）等频分位数决定；数值型缺失单独成箱；类别型按取值成箱。
    """
    e, a = pd.Series(expected).reset_index(drop=True), pd.Series(actual).reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(e) and not pd.api.types.is_bool_dtype(e):
        ev, av = e.to_numpy(dtype=float, na_value=np.nan), a.to_numpy(dtype=float, na_value=np.nan)
        finite = ev[~np.isnan(ev)]
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])) if len(finite) else np.array([])
        k = len(edges) + 2                        # 末箱存放缺失值

        def pct(v: np.ndarray) -> np.ndarray:
            idx = np.where(np.isnan(v), k - 1, np.searchsorted(edges, v, side="left"))
            return np.bincount(idx, minlength=k) / len(v)

        psi = _psi_from_pct(pct(ev), pct(av), eps)
    else:
        es, as_ = (x.astype(object).where(x.notna(), "Missing").astype(str) for x in (e, a))
        p, q = es.value_counts(normalize=True), as_.value_counts(normalize=True)
        idx = p.index.union(q.index)
        psi = _psi_from_pct(p.reindex(idx, fill_value=0).to_numpy(), q.reindex(idx, fill_value=0).to_numpy(), eps)
    return psi, psi_level(psi)


def compute_csi(train_df: pd.DataFrame, oot_df: pd.DataFrame, feature_cols: list[str],
                bins: int = 10) -> pd.DataFrame:
    """逐特征计算分布漂移指数（公式同 PSI，切点来自 train_df），按 CSI 降序输出。

    oot_df 可以是 Valid 或 OOT；用于特征决策时调用方只能传 Valid。
    """
    rows = []
    for c in feature_cols:
        v, level = compute_psi(train_df[c], oot_df[c], bins=bins)
        rows.append({"feature": c, "csi": v, "level": level})
    return pd.DataFrame(rows, columns=["feature", "csi", "level"]).sort_values(
        "csi", ascending=False, kind="stable").reset_index(drop=True)


def slope_standard_error(weekly_gini: dict[Any, float]) -> float:
    """逐周 Gini 对周次做 OLS 时斜率 a 的标准误：SE(a) = sqrt( Σresid² / (n-2) / Σ(w - w̄)² )。

    用于判断 88·min(0, a) 惩罚项中有多少来自周次噪声；周数 ≤ 2 时返回 NaN。
    """
    x = np.asarray([float(k) for k in weekly_gini], dtype=float)
    g = np.asarray(list(weekly_gini.values()), dtype=float)
    if len(x) <= 2:
        return float("nan")
    xc = x - x.mean()
    a = (xc * (g - g.mean())).sum() / (xc * xc).sum()
    resid = g - (g.mean() + a * xc)
    return float(np.sqrt((resid ** 2).sum() / (len(x) - 2) / (xc * xc).sum()))


def compute_gini_stability(y_true: Any, y_score: Any, week_num: Any, w_fallingrate: float = 88.0,
                           w_resstd: float = -0.5) -> dict[str, Any]:
    """Kaggle 2024 跨周稳定性指标。

    Gini_w = 2*AUC_w - 1（逐周）；最小二乘拟合 Gini_w = a*w + b；
    stability = mean(Gini_w) + w_fallingrate*min(0, a) + w_resstd*std(Gini_w - (a*w + b))。
    只含单一类别的周无法计算 AUC，跳过并在 skipped_weeks 中列出。std 取总体标准差（ddof=0）。
    """
    y, s = _check(y_true, y_score)
    w = np.asarray(week_num)
    weeks, ginis, skipped = [], [], []
    for wk in np.unique(w):
        m = w == wk
        if y[m].min() == y[m].max():
            skipped.append(wk)
            continue
        weeks.append(float(wk))
        ginis.append(compute_gini(y[m], s[m]))
    return {**stability_from_weekly(dict(zip(weeks, ginis)), w_fallingrate, w_resstd), "skipped_weeks": skipped,
            "weekly_gini": dict(zip(weeks, ginis))}


def stability_from_weekly(weekly_gini: dict[Any, float], w_fallingrate: float = 88.0, w_resstd: float = -0.5) -> dict[str, Any]:
    """由逐周 Gini 计算稳定性分数（compute_gini_stability 的后半段），供逐周剔除等敏感性分析直接复用。"""
    if len(weekly_gini) < 2:
        raise ValueError("可计算 Gini 的周数不足 2")
    x = np.asarray([float(k) for k in weekly_gini], dtype=float)
    g = np.asarray(list(weekly_gini.values()), dtype=float)
    xc = x - x.mean()
    a = float((xc * (g - g.mean())).sum() / (xc * xc).sum())        # 最小二乘斜率
    b = float(g.mean() - a * x.mean())
    resid_std = float(np.std(g - (a * x + b)))
    return {"stability_score": float(g.mean() + w_fallingrate * min(0.0, a) + w_resstd * resid_std),
            "mean_gini": float(g.mean()), "slope_a": a, "intercept_b": b, "falling_rate": min(0.0, a),
            "residual_std": resid_std, "slope_se": slope_standard_error(weekly_gini), "n_weeks": len(x)}


def evaluate(y_true: Any, y_score: Any) -> dict[str, float]:
    """汇总 AUC / KS / Gini / Top10% Lift / 坏账率。"""
    ks, thr = compute_ks(y_true, y_score)
    return {"auc": compute_auc(y_true, y_score), "ks": ks, "ks_threshold": thr,
            "gini": compute_gini(y_true, y_score),
            "lift_top10": float(compute_lift_table(y_true, y_score)["lift"].iloc[0]),
            "bad_rate": float(np.mean(y_true)), "n": int(len(y_true))}


def psi_by_group(expected: Any, actual: Any, groups: Any, bins: int = 10, eps: float = 1e-6) -> dict[Any, float]:
    """对 actual 按 groups（如周次）分组，逐组计算相对同一 expected 切点的 PSI（数值型）。"""
    e = np.asarray(expected, dtype=float)
    a, g = np.asarray(actual, dtype=float), np.asarray(groups)
    finite = e[~np.isnan(e)]
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)[1:-1])) if len(finite) else np.array([])
    k = len(edges) + 2

    def pct(v: np.ndarray) -> np.ndarray:
        idx = np.where(np.isnan(v), k - 1, np.searchsorted(edges, v, side="left"))
        return np.bincount(idx, minlength=k) / max(1, len(v))

    pe = pct(e)
    return {grp: _psi_from_pct(pe, pct(a[g == grp]), eps) for grp in np.unique(g)}


def evaluate_splits(y: Any, p: Any, split: Any, week: Any, stab: dict[str, float]) -> dict[str, Any]:
    """各切分 AUC/KS/Lift + Valid/OOT 的 Gini Stability + 模型分 PSI（OOT/Valid 相对 Train）。"""
    y, p, split, week = (np.asarray(v) for v in (y, p, split, week))
    out: dict[str, Any] = {}
    for s in ("train", "valid", "oot"):
        m = split == s
        out[s] = evaluate(y[m], p[m])
        if s != "train":
            out[s]["stability"] = compute_gini_stability(y[m], p[m], week[m], **stab)
            out[s]["psi_vs_train"] = compute_psi(p[split == "train"], p[m])[0]
    return out


def univariate_proxy_auc(train_x: pd.Series, train_z: Any, eval_x: pd.Series, eval_z: Any,
                         bins: int = 10, rare: float = 0.01) -> float:
    """单个特征对二元受保护属性（如性别）的预测力，用于代理变量检测。

    只在 Train 上定箱：数值型按等频 bins 箱 + 缺失箱；类别型取值占比 < rare 的并为“其他”，缺失单列。
    以 Train 各箱内属性为 1 的比例作为打分，映射到评估集（未见箱用 Train 总体比例），返回评估集 AUC：
    0.5 = 不含该属性信息，越接近 1 代理性越强。
    """
    tz, ez = np.asarray(train_z, dtype=float), np.asarray(eval_z, dtype=float)
    if pd.api.types.is_numeric_dtype(train_x) and not pd.api.types.is_bool_dtype(train_x) \
            and not isinstance(train_x.dtype, pd.CategoricalDtype):
        v = train_x.to_numpy(dtype=float, na_value=np.nan)
        ok = v[~np.isnan(v)]
        edges = np.unique(np.quantile(ok, np.linspace(0, 1, bins + 1)[1:-1])) if len(ok) else np.array([])

        def code(s: pd.Series) -> np.ndarray:
            a = s.to_numpy(dtype=float, na_value=np.nan)
            return np.where(np.isnan(a), -1, np.searchsorted(edges, a, side="left"))
    else:
        def as_text(s: pd.Series) -> pd.Series:
            return s.astype(object).where(s.notna(), "__MISSING__").astype(str)
        share = as_text(train_x).value_counts(normalize=True)
        keep = set(share[share >= rare].index) | {"__MISSING__"}

        def code(s: pd.Series) -> np.ndarray:
            t = as_text(s)
            return t.where(t.isin(keep), "__OTHER__").to_numpy()
    rate = pd.Series(tz).groupby(code(train_x)).mean()
    score = pd.Series(code(eval_x)).map(rate).fillna(tz.mean()).to_numpy(dtype=float)
    return compute_auc(ez, score)


def brier_score(y_true: Any, y_prob: Any) -> float:
    """Brier Score = mean((p_i - y_i)^2)，越小越好；同时反映区分度与校准。"""
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true: Any, y_prob: Any, bins: int = 10, strategy: str = "quantile") -> tuple[float, pd.DataFrame]:
    """ECE = Σ_b (n_b / N) · |mean(y)_b − mean(p)_b|。

    strategy = "quantile"：按预测概率等频分 bins 箱（违约率低、概率集中在 0 附近时更稳定）；
    strategy = "uniform"：[0, 1] 等宽分 bins 箱。返回 (ECE, 每箱 n / 平均预测 / 实际违约率 表)。
    """
    y, p = np.asarray(y_true, dtype=float), np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    elif strategy == "uniform":
        edges = np.linspace(0, 1, bins + 1)[1:-1]
    else:
        raise ValueError(strategy)
    b = np.searchsorted(edges, p, side="right")
    t = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(n=("y", "size"), mean_pred=("p", "mean"), actual=("y", "mean")).reset_index(drop=True)
    ece = float((t["n"] / len(y) * (t["actual"] - t["mean_pred"]).abs()).sum())
    return ece, t


def _logistic_newton(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 100) -> np.ndarray:
    """无惩罚逻辑回归的牛顿法：logit P(y=1) = X·β + offset。"""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ beta + offset)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def calibration_intercept_slope(y_true: Any, y_prob: Any) -> dict[str, float]:
    """逻辑重校准：logit P(y=1) = α + β·logit(p)。

    calibration_slope = β（< 1 表示预测过于分散，> 1 表示过于集中）；
    calibration_intercept = 固定 β = 1（以 logit(p) 为偏移）时的 α，即“整体校准”截距（< 0 表示整体高估，> 0 表示整体低估）。"""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-9, 1 - 1e-9)
    lp = np.log(p / (1 - p))
    ab = _logistic_newton(np.column_stack([np.ones_like(lp), lp]), y, np.zeros_like(lp))
    citl = _logistic_newton(np.ones((len(lp), 1)), y, lp)
    return {"calibration_intercept": float(citl[0]), "calibration_slope": float(ab[1]), "slope_model_intercept": float(ab[0])}
