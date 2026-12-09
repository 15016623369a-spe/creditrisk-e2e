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
