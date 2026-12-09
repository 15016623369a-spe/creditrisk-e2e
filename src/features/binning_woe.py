"""决策树预分箱 + 单调合并 + WOE 编码。所有 fit 仅接受 Train 数据。

WOE = ln(Bad% / Good%)，WOE 越大风险越高，因此 LR 系数应全部为正。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier

from src.metrics.risk_metrics import compute_woe_iv

MISSING = "Missing"


@dataclass
class FeatureBins:
    """单特征分箱结果。bin 下标 0..k-1 为有序箱，-1 为缺失箱。"""
    name: str
    is_cat: bool
    edges: np.ndarray
    woe: dict[int, float]
    iv: float
    table: pd.DataFrame
    cat_rank: dict[str, float] = field(default_factory=dict)
    missing_to: int = -1
    direction: str = "increasing"


def _codes(x: pd.Series, cat_rank: dict[str, float] | None) -> np.ndarray:
    """统一转成可分箱的浮点数组；未见过的类别按缺失处理。"""
    if cat_rank is not None:
        return x.astype(object).map(lambda v: np.nan if pd.isna(v) else cat_rank.get(str(v), cat_rank.get("__OTHER__", np.nan))).to_numpy(dtype=float)
    return x.to_numpy(dtype=float, na_value=np.nan)


def _merge_monotone(edges: np.ndarray, v: np.ndarray, y: np.ndarray, sign: int) -> np.ndarray:
    """PAVA 式合并：反复合并违反单调方向的相邻箱。"""
    edges = list(edges)
    while edges:
        ix = np.searchsorted(edges, v, side="left")
        n = np.bincount(ix, minlength=len(edges) + 1)
        rate = np.bincount(ix, weights=y, minlength=len(edges) + 1) / np.maximum(n, 1)
        bad = np.flatnonzero(sign * np.diff(rate) <= 0)
        if len(bad) == 0:
            break
        # 先合并违反幅度最大的一对
        edges.pop(int(bad[np.argmax(np.abs(np.diff(rate))[bad])]))
    return np.asarray(edges, dtype=float)


def fit_feature(x: pd.Series, y: np.ndarray, max_bins: int, min_bin: float, rare: float,
                eps: float, seed: int) -> FeatureBins | None:
    """在 Train 上拟合单特征分箱；常量或无有效切点时返回 None。"""
    is_cat = not pd.api.types.is_numeric_dtype(x)
    rank: dict[str, float] | None = None
    if is_cat:
        s = x.astype(object)
        s = s[s.notna()].astype(str)
        if s.empty:
            return None
        share = s.value_counts(normalize=True)
        s = s.where(s.map(share) >= rare, "__OTHER__")
        yy = pd.Series(y, index=x.index).loc[s.index]
        g = yy.groupby(s.to_numpy())
        prior = float(yy.mean())
        rate = (g.sum() + 100 * prior) / (g.size() + 100)      # 平滑坏账率排序，仅用 Train
        rank = {k: float(i) for i, k in enumerate(rate.sort_values().index)}
    v = _codes(x, rank)
    nan = np.isnan(v)
    if (~nan).sum() < 2 or len(np.unique(v[~nan])) < 2 or len(y) == 0:
        return None
    n_total = len(v)
    tree = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=max(1, int(np.ceil(min_bin * n_total))),
                                  random_state=seed)
    try:
        tree.fit(v[~nan].reshape(-1, 1), y[~nan])
    except ValueError:
        return None                                              # 非缺失样本不足以满足最小箱约束
    raw = np.sort(tree.tree_.threshold[tree.tree_.feature >= 0])
    if len(raw) == 0 and not nan.any():
        return None
    best: tuple[float, np.ndarray, str] | None = None
    for sign, name in ((1, "increasing"), (-1, "decreasing")):
        e = _merge_monotone(raw, v[~nan], y[~nan], sign)
        iv = compute_woe_iv(np.searchsorted(e, v[~nan], side="left"), y[~nan], eps)[1]
        if best is None or iv > best[0]:
            best = (iv, e, name)
    _, edges, direction = best
    ix = np.searchsorted(edges, v, side="left")
    miss_to = -1
    if nan.any() and nan.mean() < min_bin:                       # 缺失占比不足 5%：并入坏账率最接近的箱
        rates = np.array([y[~nan & (ix == b)].mean() for b in range(len(edges) + 1)])
        miss_to = int(np.argmin(np.abs(rates - y[nan].mean())))
    ix = np.where(nan, miss_to, ix)
    if len(np.unique(ix)) < 2:
        return None
    t, iv = compute_woe_iv(ix, y, eps)
    t = t.sort_values("bin").reset_index(drop=True)
    woe = {int(b): float(w) for b, w in zip(t["bin"], t["woe"])}
    woe.setdefault(-1, 0.0 if miss_to == -1 else woe[miss_to])   # Train 无缺失时未来缺失取中性 WOE
    t["label"] = [_label(int(b), edges, rank, miss_to) for b in t["bin"]]
    return FeatureBins(str(x.name), is_cat, edges, woe, iv, t, rank or {}, miss_to, direction)


def _label(b: int, edges: np.ndarray, rank: dict[str, float] | None, miss_to: int) -> str:
    if b == -1:
        return MISSING
    lo = -np.inf if b == 0 else edges[b - 1]
    hi = np.inf if b == len(edges) else edges[b]
    if rank:
        s = "{" + ", ".join(k for k, r in rank.items() if lo < r <= hi) + "}"
    else:
        s = f"({lo:.6g}, {hi:.6g}]"
    return s + (" + Missing" if b == miss_to else "")


class WOEBinner:
    """批量 WOE 编码器：fit 仅接受 Train；transform 为只读。"""

    def __init__(self, max_bins: int = 6, min_bin_size: float = 0.05, rare_level: float = 0.01,
                 smooth_eps: float = 1e-6, seed: int = 42, n_jobs: int = 8) -> None:
        self.p = (max_bins, min_bin_size, rare_level, smooth_eps, seed)
        self.n_jobs = n_jobs
        self.bins: dict[str, FeatureBins] = {}

    def fit(self, train: pd.DataFrame, y: pd.Series, features: list[str]) -> "WOEBinner":
        yv = np.asarray(y, dtype=float)
        res = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(fit_feature)(train[c], yv, *self.p) for c in features)
        self.bins = {c: b for c, b in zip(features, res) if b is not None}
        return self

    def transform(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        out = {}
        for c in features or list(self.bins):
            b = self.bins[c]
            v = _codes(df[c], b.cat_rank if b.is_cat else None)
            ix = np.where(np.isnan(v), -1 if b.missing_to == -1 else b.missing_to,
                          np.searchsorted(b.edges, v, side="left"))
            keys = np.array(sorted(b.woe))
            vals = np.array([b.woe[int(k)] for k in keys])
            out[c] = vals[np.searchsorted(keys, ix)]
        return pd.DataFrame(out, index=df.index)

    def iv_table(self) -> pd.DataFrame:
        return pd.DataFrame([{"feature": c, "iv": b.iv, "n_bins": len(b.table), "direction": b.direction}
                             for c, b in self.bins.items()],
                            columns=["feature", "iv", "n_bins", "direction"]).sort_values(
            "iv", ascending=False, kind="stable").reset_index(drop=True)
