"""配对比较与区间（src/metrics/uncertainty.py）及校准截距/斜率的数学一致性。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics.risk_metrics import (calibration_intercept_slope, compute_auc, compute_gini_stability, compute_ks,
                                      stability_from_weekly)
from src.metrics.uncertainty import (QuotaStats, RankStats, block_multiplicities, delong_components, delong_paired, holm,
                                     percentile_ci, wilson_ci)
from src.policy.threshold_policy import approve_top


def _data(n: int = 600, seed: int = 0, ties: bool = True):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.15).astype(int)
    a = r.normal(size=n) + 1.2 * y
    b = 0.6 * a + r.normal(size=n)
    if ties:                                                     # 制造大量并列分（评分卡式取值）
        a = np.round(a, 1)
    week = np.sort(r.integers(0, 6, n))
    return y, a, b, week


def test_delong_components_match_brute_force():
    y, a, b, _ = _data(300)
    auc, v01, v10 = delong_components(y, np.vstack([a, b]))
    for r, s in enumerate((a, b)):
        sp, sn = s[y == 1], s[y == 0]
        cmp = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        assert np.allclose(v01[r], cmp.mean(1), atol=1e-12)
        assert np.allclose(v10[r], cmp.mean(0), atol=1e-12)
        assert abs(auc[r] - compute_auc(y, s)) < 1e-12


def test_delong_paired_variance_and_degenerate_cases():
    y, a, b, _ = _data(400)
    d = delong_paired(y, a, b)
    _, v01, v10 = delong_components(y, np.vstack([a, b]))
    m, n = v01.shape[1], v10.shape[1]
    va = ((v01[0] - v01[1]).var(ddof=1)) / m + ((v10[0] - v10[1]).var(ddof=1)) / n   # 差值分量的方差 = 协方差展开
    assert abs(d["se"] ** 2 - va) < 1e-12
    assert d["ci_low"] < d["delta"] < d["ci_high"]
    same = delong_paired(y, a, a)
    assert same["delta"] == 0 and same["se"] == 0 and same["p_value"] == 1.0
    flip = delong_paired(y, b, a)
    assert abs(flip["delta"] + d["delta"]) < 1e-15 and abs(flip["p_value"] - d["p_value"]) < 1e-12


def test_block_multiplicities_are_contiguous_and_complete():
    M = block_multiplicities(15, 3, 500, 42)
    assert M.shape == (500, 15) and (M.sum(1) == 15).all()
    assert np.array_equal(M, block_multiplicities(15, 3, 500, 42))            # 同种子可复现
    assert not np.array_equal(M, block_multiplicities(15, 2, 500, 42))        # 不同块长用不同随机流
    one = block_multiplicities(15, 15, 10, 1)
    assert (one == 1).all()                                                 # 块长 = 周数时只有原样本
    with pytest.raises(ValueError):
        block_multiplicities(15, 16, 10, 1)


def _expand(M_row, week, *arrs):
    rep = M_row[week].astype(int)
    return [np.repeat(x, rep) for x in arrs]


@pytest.mark.parametrize("ties", [True, False])
def test_weighted_auc_ks_equal_expanded_data(ties):
    y, a, _, week = _data(500, 3, ties)
    rs = RankStats(y, a, week, 6)
    M = block_multiplicities(6, 2, 20, 7)
    auc, ks = rs.auc_ks(M)
    for i in range(len(M)):
        ye, ae = _expand(M[i], week, y, a)
        assert abs(auc[i] - compute_auc(ye, ae)) < 1e-12
        assert abs(ks[i] - compute_ks(ye, ae)[0]) < 1e-12
    a1, k1 = rs.auc_ks(np.ones((1, 6)))
    assert abs(a1[0] - compute_auc(y, a)) < 1e-12 and abs(k1[0] - compute_ks(y, a)[0]) < 1e-12


def test_weighted_quota_equals_approve_top_on_expanded_data():
    y, a, _, week = _data(500, 5, True)
    amt = np.arange(len(y), dtype=float)
    qs = QuotaStats(a, week, {"y": y, "amt": amt})
    M = np.vstack([np.ones(6), block_multiplicities(6, 2, 15, 9)])
    c = qs.counts(M, 0.8)
    for i in range(len(M)):
        ye, ae, me = _expand(M[i], week, y, a, amt)
        ap = approve_top(ae, 0.8)
        assert c["approved"][i] == ap.sum()
        assert c["y"][i] == ye[ap].sum()
        assert abs(c["amt"][i] - me[ap].sum()) < 1e-6


def test_identical_models_give_zero_difference_in_every_resample():
    y, a, _, week = _data(400, 2)
    M = block_multiplicities(6, 2, 50, 1)
    d1 = RankStats(y, a, week, 6).auc_ks(M)[0] - RankStats(y, a.copy(), week, 6).auc_ks(M)[0]
    assert np.all(d1 == 0)


def test_percentile_ci_counts_failures():
    d = np.array([np.nan, 1.0, 2.0, 3.0, np.nan])
    r = percentile_ci(d)
    assert r["n_valid"] == 3 and r["n_failed"] == 2 and r["ci_low"] >= 1.0 and r["ci_high"] <= 3.0


def test_holm_adjustment():
    adj = holm([0.01, 0.04, 0.03, float("nan")])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and math.isnan(adj[3])
    assert holm([0.6, 0.5]) == [1.0, 1.0]                       # 0.5×2 = 1.0，累计最大值保持单调并截断到 1


def test_wilson_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.proportion")
    for k, n in ((0, 20), (3, 50), (49, 50), (120, 7000)):
        lo, hi = wilson_ci(k, n)
        rlo, rhi = sm.proportion_confint(k, n, alpha=0.05, method="wilson")
        assert abs(lo - rlo) < 1e-9 and abs(hi - rhi) < 1e-9


def test_calibration_intercept_slope():
    sk = pytest.importorskip("sklearn.linear_model")
    r = np.random.default_rng(11)
    lp = r.normal(-3, 1, 20000)
    y = (r.random(len(lp)) < 1 / (1 + np.exp(-(0.4 + 0.8 * lp)))).astype(float)
    p = 1 / (1 + np.exp(-lp))
    c = calibration_intercept_slope(y, p)
    ref = sk.LogisticRegression(C=1e12, max_iter=10000, tol=1e-12).fit(lp.reshape(-1, 1), y)
    assert abs(c["calibration_slope"] - ref.coef_[0, 0]) < 1e-4
    assert abs(c["slope_model_intercept"] - ref.intercept_[0]) < 1e-4
    q = 1 / (1 + np.exp(-(c["calibration_intercept"] + lp)))   # 整体校准截距满足得分方程：平均预测 = 实际违约率
    assert abs(q.mean() - y.mean()) < 1e-10
    hi = calibration_intercept_slope(y, np.clip(p * 2, 0, 0.99))
    assert hi["calibration_intercept"] < c["calibration_intercept"]          # 预测整体抬高 → 截距下降


def test_stability_from_weekly_matches_full_computation():
    y, a, _, week = _data(3000, 8)
    full = compute_gini_stability(y, a, week)
    part = stability_from_weekly(full["weekly_gini"])
    for k in ("stability_score", "mean_gini", "slope_a", "residual_std", "slope_se", "n_weeks"):
        assert part[k] == full[k]
