"""阈值策略：通过率-坏账率曲线、Swap-in/out、单位经济收益仿真。score 越大风险越高。"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def approve_top(score: np.ndarray, rate: float) -> np.ndarray:
    """批准风险最低的 rate 比例客户；并列分按原始次序稳定截断，确保人数精确一致。"""
    m = np.zeros(len(score), dtype=bool)
    m[np.argsort(score, kind="stable")[: int(round(rate * len(score)))]] = True
    return m


def approval_parity(approved: np.ndarray, group: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """按组（如性别）比较通过率：各组通过率、实际违约率、通过客群违约率，组间通过率差（百分点）
    与 Disparate Impact Ratio = 低通过率组通过率 / 高通过率组通过率（1 为完全均等）。"""
    approved, group, y = np.asarray(approved, dtype=bool), np.asarray(group, dtype=object), np.asarray(y)
    out: dict[str, Any] = {}
    for g in sorted({v for v in group if isinstance(v, str)}):
        m = group == g
        out[g] = {"n": int(m.sum()), "approval_rate": float(approved[m].mean()), "bad_rate": float(y[m].mean()),
                  "approved_bad_rate": float(y[m & approved].mean()) if (m & approved).any() else None}
    rates = {g: v["approval_rate"] for g, v in out.items()}
    hi, lo = max(rates, key=rates.get), min(rates, key=rates.get)
    return {"groups": out, "high_group": hi, "low_group": lo, "gap_pp": (rates[hi] - rates[lo]) * 100,
            "disparate_impact_ratio": rates[lo] / rates[hi] if rates[hi] > 0 else None,
            "n_group_missing": int(sum(1 for v in group if not isinstance(v, str)))}


def tradeoff_curve(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """通过率 -> 已批客群坏账率。"""
    o = np.argsort(score, kind="stable")
    n = np.arange(1, len(y) + 1)
    return pd.DataFrame({"approval_rate": n / len(y), "bad_rate": np.cumsum(y[o]) / n})


def max_approval_at_bad_rate(y: np.ndarray, score: np.ndarray, target: float) -> float:
    c = tradeoff_curve(y, score)
    ok = c[c["bad_rate"] <= target + 1e-12]
    return float(ok["approval_rate"].max()) if len(ok) else 0.0


def swap_analysis(y: np.ndarray, base: np.ndarray, chal: np.ndarray, rate: float) -> dict[str, Any]:
    """固定通过率下的 Swap 矩阵 + 固定坏账率（锚定基线）下的通过率提升。"""
    a, b = approve_top(base, rate), approve_top(chal, rate)

    def seg(m: np.ndarray) -> dict[str, Any]:
        return {"n": int(m.sum()), "bads": int(y[m].sum()), "bad_rate": float(y[m].mean()) if m.any() else None}

    br_a, br_b = float(y[a].mean()), float(y[b].mean())
    ar_b = max_approval_at_bad_rate(y, chal, br_a)
    ar_a = float(a.mean())
    return {"approval_rate": rate,
            "matrix": {"both_approve": seg(a & b), "swap_in": seg(~a & b), "swap_out": seg(a & ~b), "both_reject": seg(~a & ~b)},
            "same_approval": {"base_bad_rate": br_a, "challenger_bad_rate": br_b, "abs_change": br_b - br_a,
                              "rel_change": (br_b - br_a) / br_a if br_a else None},
            "same_bad_rate": {"target_bad_rate": br_a, "base_approval": ar_a, "challenger_approval": ar_b,
                              "abs_change": ar_b - ar_a, "rel_change": (ar_b - ar_a) / ar_a}}


def loan_profit(y: np.ndarray, amount: np.ndarray, rate: float, lgd: float, ead: float) -> np.ndarray:
    """单笔利润：好客 = amount*rate；坏客 = -amount*ead*lgd。"""
    return np.where(y == 1, -amount * ead * lgd, amount * rate)


def best_cutoff(score: np.ndarray, profit: np.ndarray) -> tuple[float, float]:
    """返回最大化累计利润的分数阈值（批准 score <= 阈值）及该样本上的通过率。"""
    o = np.argsort(score, kind="stable")
    c = np.cumsum(profit[o])
    s = score[o]
    last = np.append(s[1:] != s[:-1], True)                       # 并列分必须整体批准
    i = np.flatnonzero(last)[int(np.argmax(c[last]))]
    return (float(s[i]), (i + 1) / len(s)) if c[i] > 0 else (-np.inf, 0.0)


def simulate_profit(valid: dict[str, np.ndarray], hold: dict[str, np.ndarray], score_key: str,
                    rate: float, lgd: float, ead: float) -> dict[str, Any]:
    """阈值仅在 Valid 上寻优，固定后应用到 OOT。"""
    cut, ar_v = best_cutoff(valid[score_key], loan_profit(valid["y"], valid["amount"], rate, lgd, ead))
    p = loan_profit(hold["y"], hold["amount"], rate, lgd, ead)
    m = hold[score_key] <= cut
    return {"interest_rate": rate, "lgd": lgd, "cutoff": cut, "valid_approval": ar_v,
            "oot_approval": float(m.mean()), "oot_bad_rate": float(hold["y"][m].mean()) if m.any() else None,
            "oot_profit": float(p[m].sum()), "approve_all_profit": float(p.sum()),
            "profit_per_applicant": float(p[m].sum() / len(p))}


# ---------- 冻结阈值（只在拟合时段定阈值，之后逐笔按固定规则执行，不使用评估时段标签） ----------
def fit_frozen_pair(y: Any, baseline: Any, challenger: Any, rate: float = 0.80, min_approved: int = 1) -> dict[str, Any]:
    """在拟合时段（Valid）上：基线按目标通过率取完整并列分组的阈值（达到配额的最小阈值，并列分可稍超配额），
    以基线批准客群的坏账率为上限；挑战者取满足上限、批准数不少于 min_approved 且批准人数最多的完整并列分组阈值。
    分数越高风险越高，批准 score <= 阈值。无可行阈值时 status = "infeasible"，不自动放宽目标。"""
    y, b, c = (np.asarray(a, dtype=float) for a in (y, baseline, challenger))
    if y.ndim != 1 or y.shape != b.shape or y.shape != c.shape or not y.size:
        raise ValueError("输入必须是非空、等长的一维数组")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(b).all() or not np.isfinite(c).all():
        raise ValueError("标签或分数无效")
    if not 0 < rate <= 1 or not 1 <= min_approved <= y.size:
        raise ValueError("配额或最少批准数无效")
    k = max(1, int(round(rate * y.size)))
    base_cut = float(np.partition(b, k - 1)[k - 1])
    accepted = b <= base_cut
    if accepted.sum() < min_approved:
        raise ValueError("基线批准样本不足")
    limit = float(y[accepted].mean())
    order = np.argsort(c, kind="stable")
    ranked = c[order]
    n = np.arange(1, y.size + 1)
    at_end = np.r_[ranked[:-1] != ranked[1:], True]                     # 只在完整并列分组的末尾取阈值
    feasible = at_end & (n >= min_approved) & (np.cumsum(y[order]) / n <= limit)
    idx = np.flatnonzero(feasible)
    return {"rate": rate, "min_approved": min_approved, "base_cut": base_cut, "base_fit_approved": int(accepted.sum()),
            "target_bad_rate": limit, "challenger_cut": float(ranked[idx[-1]]) if idx.size else None,
            "challenger_fit_approved": int(n[idx[-1]]) if idx.size else 0, "status": "ok" if idx.size else "infeasible"}


def apply_cut(scores: Any, cut: float | None) -> np.ndarray:
    """逐笔执行冻结阈值：只接收分数，不接收任何标签。"""
    x = np.asarray(scores, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or cut is None or not np.isfinite(cut):
        raise ValueError("无法执行该策略（分数无效或阈值不可行）")
    return x <= cut


def frozen_outcomes(approved: np.ndarray, y: np.ndarray, amount: np.ndarray, groups: np.ndarray | None = None) -> pd.DataFrame:
    """执行结果汇总（可按周分组）：申请数、批准数、违约数、通过率、批准坏账率（先汇总分子分母再相除）、批准金额、违约金额。"""
    df = pd.DataFrame({"g": groups if groups is not None else "all", "a": approved, "y": y, "amt": amount})
    df["bad_appr"] = df["a"] & (df["y"] == 1)
    out = df.groupby("g").agg(n=("a", "size"), approved=("a", "sum"), bads=("bad_appr", "sum"),
                              approved_amount=("amt", lambda s: float(s[df.loc[s.index, "a"]].sum())),
                              default_amount=("amt", lambda s: float(s[df.loc[s.index, "bad_appr"]].sum())))
    out["approval_rate"] = out["approved"] / out["n"]
    out["bad_rate"] = out["bads"] / out["approved"].where(out["approved"] > 0)
    return out.reset_index()
