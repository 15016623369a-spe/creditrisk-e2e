"""配对比较与区间（纯 NumPy）：配对 DeLong、按连续周的移动块自助法、按周加权的排序与配额指标、Wilson 区间、Holm 校正。

约定与 risk_metrics 一致：y = 1 为违约，score 越大风险越高；差值一律为 模型 a − 模型 b。
自助法只对已有模型分重采样，刻画的是“固定模型、这批评估周”下的评估不确定性，不涉及重新训练。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

Z975 = 1.959963984540054                 # 标准正态 97.5% 分位数


# ---------------------------------------------------------------- 配对 DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    """1 起算的平均秩：并列值取其所占名次区间的中点。"""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = xs[1:] != xs[:-1]
    start = np.flatnonzero(new)
    end = np.append(start[1:], n)
    out = np.empty(n, dtype=float)
    out[order] = np.repeat((start + end + 1) / 2.0, end - start)
    return out


def delong_components(y: Any, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DeLong 结构分量（Sun & Xu 2014 的快速算法）。scores 形状为 (模型数, 样本数)。

    对违约样本 i：V01_i = P(非违约分 < s_i) + 0.5·P(非违约分 = s_i)；
    对非违约样本 j：V10_j = P(违约分 > s_j) + 0.5·P(违约分 = s_j)；AUC = mean(V01) = mean(V10)。
    """
    y = np.asarray(y, dtype=float)
    s = np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        raise ValueError("y 必须同时包含 0 与 1")
    k = s.shape[0]
    auc, v01, v10 = np.empty(k), np.empty((k, m)), np.empty((k, n))
    for r in range(k):
        sp, sn = s[r, pos], s[r, neg]
        tz = _midrank(np.concatenate([sp, sn]))
        tx, ty = _midrank(sp), _midrank(sn)
        v01[r] = (tz[:m] - tx) / n
        v10[r] = 1.0 - (tz[m:] - ty) / m
        auc[r] = v01[r].mean()
    return auc, v01, v10


def delong_paired(y: Any, score_a: Any, score_b: Any, level: float = 0.95) -> dict[str, float]:
    """同一批样本上两个模型的 ΔAUC = AUC_a − AUC_b：
    Var(Δ) = S01[a,a] + S01[b,b] − 2·S01[a,b] + 同式 S10，其中 S01 = Cov(V01)/m、S10 = Cov(V10)/n（无偏协方差）。
    给出正态近似区间与双侧 p 值；区间条件于这批样本，并假设申请之间相互独立。"""
    auc, v01, v10 = delong_components(y, np.vstack([np.asarray(score_a, float), np.asarray(score_b, float)]))
    S = np.cov(v01) / v01.shape[1] + np.cov(v10) / v10.shape[1]
    delta = float(auc[0] - auc[1])
    se = math.sqrt(max(float(S[0, 0] + S[1, 1] - 2 * S[0, 1]), 0.0))
    z = _z(level)
    if se > 0:
        p = math.erfc(abs(delta / se) / math.sqrt(2.0))
    else:
        p = 1.0 if delta == 0 else 0.0
    return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "delta": delta, "se": se,
            "ci_low": delta - z * se, "ci_high": delta + z * se, "p_value": p}


def _z(level: float) -> float:
    if abs(level - 0.95) < 1e-12:
        return Z975
    # 其他置信水平：用 erfinv 的牛顿迭代求标准正态分位数
    q, x = 0.5 + level / 2.0, 0.0
    for _ in range(100):
        f = 0.5 * math.erfc(-x / math.sqrt(2.0)) - q
        x -= f / (math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi))
        if abs(f) < 1e-15:
            break
    return x


# ---------------------------------------------------------------- 移动块自助法（以周为单位）
def block_multiplicities(n_units: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """按时间顺序排列的 n_units 个连续周，构造长度为 block 的重叠块（起点 0 … n_units − block），
    有放回抽 ceil(n_units / block) 块，按抽取顺序拼接后截取前 n_units 周。返回 (n_boot, n_units) 的抽中次数矩阵。
    同一块长下所有模型与指标共用这一矩阵（配对），随机数种子由 (seed, block) 决定。"""
    if not 1 <= block <= n_units:
        raise ValueError(f"块长 {block} 须在 1 与周数 {n_units} 之间")
    rng = np.random.default_rng([seed, block])
    k = math.ceil(n_units / block)
    starts = rng.integers(0, n_units - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_units]
    return (idx[:, :, None] == np.arange(n_units)).sum(axis=1).astype(float)


class RankStats:
    """单个模型分在“每周乘以抽中次数”加权下的 AUC 与 KS。

    预先按 (周, 唯一分数) 汇总违约 / 非违约笔数；重采样时只做矩阵乘法与累加，
    结果与把每周样本按抽中次数重复展开后调用 compute_auc / compute_ks 完全相同。"""

    def __init__(self, y: np.ndarray, score: np.ndarray, week_idx: np.ndarray, n_weeks: int):
        uniq, inv = np.unique(np.asarray(score, float), return_inverse=True)
        u = len(uniq)
        key = np.asarray(week_idx) * u + inv
        y = np.asarray(y, float)
        self.P = np.bincount(key, weights=y, minlength=n_weeks * u).reshape(n_weeks, u)
        self.N = np.bincount(key, weights=1 - y, minlength=n_weeks * u).reshape(n_weeks, u)

    def auc_ks(self, M: np.ndarray, chunk: int = 25) -> tuple[np.ndarray, np.ndarray]:
        aucs, kss = [], []
        for i in range(0, len(M), chunk):
            pos, neg = M[i:i + chunk] @ self.P, M[i:i + chunk] @ self.N
            wp, wn = pos.sum(1), neg.sum(1)
            cn, cp = np.cumsum(neg, 1), np.cumsum(pos, 1)
            ok = (wp > 0) & (wn > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                aucs.append(np.where(ok, (pos * (cn - 0.5 * neg)).sum(1) / (wp * wn), np.nan))     # AUC = P(违约分 > 非违约分) + 0.5·P(相等)
                kss.append(np.where(ok, np.abs(cp / wp[:, None] - cn / wn[:, None]).max(1), np.nan))
        return np.concatenate(aucs), np.concatenate(kss)


class QuotaStats:
    """整段固定配额：批准风险最低的 rate 比例（与 approve_top 相同的稳定排序与 round 规则）。

    重采样样本内重新截断：每笔申请按所在周的抽中次数复制，同一申请的复制品在排序中相邻，
    结果等价于对按行重复展开的数据调用 approve_top。cols 为需要在批准客群内求和的逐笔数值（如违约标记、金额）。"""

    def __init__(self, score: np.ndarray, week_idx: np.ndarray, cols: dict[str, np.ndarray]):
        o = np.argsort(np.asarray(score, float), kind="stable")
        self.week = np.asarray(week_idx)[o]
        self.cols = {k: np.asarray(v, float)[o] for k, v in cols.items()}

    def counts(self, M: np.ndarray, rate: float, chunk: int = 25) -> dict[str, np.ndarray]:
        out: dict[str, list[np.ndarray]] = {"approved": [], **{k: [] for k in self.cols}}
        for i in range(0, len(M), chunk):
            w = M[i:i + chunk][:, self.week]
            cum = np.cumsum(w, 1)
            k_ = np.round(rate * cum[:, -1])
            a = np.clip(k_[:, None] - (cum - w), 0.0, w)            # 每笔申请被批准的复制份数
            out["approved"].append(a.sum(1))
            for c, v in self.cols.items():
                out[c].append(a @ v)
        return {k: np.concatenate(v) for k, v in out.items()}


# ---------------------------------------------------------------- 区间与多重比较
def percentile_ci(draws: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """百分位区间；无法计算的重采样（如没有违约样本）记为失败并剔除，失败次数随结果输出。"""
    d = np.asarray(draws, float)
    ok = np.isfinite(d)
    if not ok.any():
        return {"ci_low": float("nan"), "ci_high": float("nan"), "n_valid": 0, "n_failed": int(len(d))}
    lo, hi = np.quantile(d[ok], [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"ci_low": float(lo), "ci_high": float(hi), "n_valid": int(ok.sum()), "n_failed": int((~ok).sum())}


def holm(pvalues: list[float]) -> list[float]:
    """Holm 逐步校正：按 p 值升序，p_(i) × (m − i + 1)，取累计最大值并截断到 1；NaN 不参与。"""
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    m = len(idx)
    if m == 0:
        return out.tolist()
    order = idx[np.argsort(p[idx], kind="stable")]
    adj = np.minimum(1.0, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    out[order] = adj
    return out.tolist()


def wilson_ci(k: float, n: float, level: float = 0.95) -> tuple[float, float]:
    """二项比例 k / n 的 Wilson 得分区间：(p̂ + z²/2n ± z·sqrt(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)。"""
    if n <= 0:
        return float("nan"), float("nan")
    z = _z(level)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)
