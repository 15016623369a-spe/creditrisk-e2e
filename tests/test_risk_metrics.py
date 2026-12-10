"""手写指标与 sklearn / scipy / 手工计算的数学一致性。"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.metrics.risk_metrics import (slope_standard_error, compute_auc, compute_csi, compute_gini, compute_gini_stability, compute_ks,
                                      compute_lift_table, compute_psi, compute_woe_iv, psi_by_group, psi_level)


@pytest.fixture(params=["continuous", "ties", "constant_heavy"])
def sample(request):
    r = np.random.default_rng(0)
    y = (r.random(5000) < 0.1).astype(int)
    s = r.normal(size=5000) + 0.8 * y
    if request.param == "ties":
        s = s.round(1)
    if request.param == "constant_heavy":
        s = np.where(r.random(5000) < 0.7, 0.0, s)
    return y, s


def test_auc_gini_match_sklearn(sample):
    y, s = sample
    assert abs(compute_auc(y, s) - roc_auc_score(y, s)) < 1e-6
    assert abs(compute_gini(y, s) - (2 * roc_auc_score(y, s) - 1)) < 1e-6


def test_ks_matches_scipy_and_threshold(sample):
    y, s = sample
    ks, thr = compute_ks(y, s)
    assert abs(ks - ks_2samp(s[y == 1], s[y == 0]).statistic) < 1e-6
    assert abs(abs((s[y == 1] <= thr).mean() - (s[y == 0] <= thr).mean()) - ks) < 1e-9


def test_auc_edge_cases():
    assert compute_auc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0
    assert compute_auc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0
    assert compute_auc([0, 1, 0, 1], [5, 5, 5, 5]) == 0.5
    with pytest.raises(ValueError):
        compute_auc([1, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        compute_auc([0, 1], [np.nan, 0.2])


def test_lift_table(sample):
    y, s = sample
    t = compute_lift_table(y, s)
    assert t["n"].sum() == len(y) and t["bads"].sum() == y.sum()
    assert abs(t["cum_capture_rate"].iloc[-1] - 1) < 1e-9
    assert abs(t["cum_lift"].iloc[-1] - 1) < 1e-9


def test_woe_iv_hand_computed():
    # A: 10 坏 40 好；B: 10 坏 140 好 -> Bad%=0.5/0.5, Good%=40/180,140/180
    b = np.array(["A"] * 50 + ["B"] * 150)
    y = np.array([1] * 10 + [0] * 40 + [1] * 10 + [0] * 140)
    t, iv = compute_woe_iv(b, y, eps=0.0)
    wa, wb = np.log(0.5 / (40 / 180)), np.log(0.5 / (140 / 180))
    w = t.set_index("bin")["woe"]
    assert abs(w["A"] - wa) < 1e-9 and abs(w["B"] - wb) < 1e-9
    assert abs(iv - ((0.5 - 40 / 180) * wa + (0.5 - 140 / 180) * wb)) < 1e-9


def test_woe_zero_cell_is_finite():
    t, iv = compute_woe_iv(["A", "A", "B", "B"], [0, 0, 1, 0])
    assert np.isfinite(t["woe"]).all() and np.isfinite(iv)


def test_psi_properties():
    r = np.random.default_rng(1)
    a = r.normal(size=20000)
    assert compute_psi(a, a)[0] < 1e-12
    assert compute_psi(a, r.normal(size=20000))[1] == "stable"
    v, level = compute_psi(a, r.normal(1.5, 1, 20000))
    assert v > 0.25 and level == "significant_drift"
    miss = a.copy(); miss[:10000] = np.nan
    assert compute_psi(a, miss)[0] > 0.25                # 缺失突变必须能被捕获
    assert [psi_level(x) for x in (0.05, 0.2, 0.3)] == ["stable", "watch", "significant_drift"]


def test_psi_hand_computed_categorical():
    e, a = pd.Series(["x"] * 50 + ["y"] * 50), pd.Series(["x"] * 80 + ["y"] * 20)
    want = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert abs(compute_psi(e, a)[0] - want) < 1e-9


def test_csi_sorted_by_drift():
    r = np.random.default_rng(2)
    tr = pd.DataFrame({"same": r.normal(size=5000), "drift": r.normal(size=5000)})
    te = pd.DataFrame({"same": r.normal(size=5000), "drift": r.normal(2, 1, 5000)})
    c = compute_csi(tr, te, ["same", "drift"])
    assert c["feature"].tolist() == ["drift", "same"] and c["csi"].is_monotonic_decreasing


def _official_gini_stability(y, s, week, w_fallingrate=88.0, w_resstd=-0.5):
    """Kaggle 2024 竞赛公开的参考实现（sklearn AUC + np.polyfit，x 为周次序号）。"""
    df = pd.DataFrame({"WEEK_NUM": week, "target": y, "score": s}).sort_values("WEEK_NUM")
    g = df.groupby("WEEK_NUM")[["target", "score"]].apply(lambda x: 2 * roc_auc_score(x["target"], x["score"]) - 1).tolist()
    x = np.arange(len(g))
    a, b = np.polyfit(x, g, 1)
    res = np.asarray(g) - (a * x + b)
    return np.mean(g) + w_fallingrate * min(0, a) + w_resstd * np.std(res)


@pytest.mark.parametrize("decay", [0.0, 0.02])
def test_gini_stability_matches_official(decay):
    r = np.random.default_rng(7)
    week = np.repeat(np.arange(77, 92), 2000)                         # 连续周次：x=w 与 x=序号 斜率相同
    signal = np.maximum(0.1, 1.0 - decay * (week - 77))
    y = (r.random(len(week)) < 0.05).astype(int)
    s = r.normal(size=len(week)) + signal * y
    got = compute_gini_stability(y, s, week)
    assert abs(got["stability_score"] - _official_gini_stability(y, s, week)) < 1e-6
    assert got["n_weeks"] == 15 and len(got["weekly_gini"]) == 15
    if decay > 0:
        assert got["slope_a"] < -0.005                                  # 信号逐周衰减 -> 负斜率
    assert got["falling_rate"] == min(0.0, got["slope_a"])


def test_gini_stability_skips_single_class_week():
    y = np.array([0, 1, 0, 1, 0, 0, 0, 1])
    s = np.array([.1, .9, .2, .8, .3, .4, .2, .7])
    w = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    got = compute_gini_stability(y, s, w)
    assert got["skipped_weeks"] == [3] and got["n_weeks"] == 3


def test_psi_by_group_matches_compute_psi():
    r = np.random.default_rng(8)
    e, a = r.normal(size=5000), r.normal(0.3, 1, 3000)
    g = np.repeat([1, 2, 3], 1000)
    got = psi_by_group(e, a, g)
    for k in (1, 2, 3):
        assert abs(got[k] - compute_psi(e, a[g == k])[0]) < 1e-12


def test_slope_standard_error_matches_scipy():
    from scipy.stats import linregress
    rng = np.random.default_rng(1)
    weeks = np.arange(77, 92)
    g = 0.7 - 0.002 * (weeks - 77) + rng.normal(0, 0.04, len(weeks))
    ref = linregress(weeks, g)
    assert abs(slope_standard_error(dict(zip(weeks, g))) - ref.stderr) < 1e-9
    assert np.isnan(slope_standard_error({1: 0.5, 2: 0.6}))


def test_univariate_proxy_auc():
    from src.metrics.risk_metrics import univariate_proxy_auc
    rng = np.random.default_rng(3)
    n = 20000
    z = rng.integers(0, 2, n)
    strong = pd.Series(z * 1.5 + rng.normal(size=n))                   # 与属性强相关的数值特征
    noise = pd.Series(rng.normal(size=n))                               # 无关特征
    cat = pd.Series(np.where(z == 1, "a", "b"), dtype="category")       # 完全决定属性的类别特征
    cat_na = cat.astype(object).where(rng.uniform(size=n) > 0.3)        # 30% 缺失
    tr, ev = slice(0, 15000), slice(15000, n)
    f = lambda x: univariate_proxy_auc(x[tr], z[tr], x[ev].reset_index(drop=True), z[ev])   # noqa: E731
    assert f(strong) > 0.8
    assert abs(f(noise) - 0.5) < 0.03
    assert f(cat) == pytest.approx(1.0)
    # 缺失箱不含信息（得分居中）：AUC = 0.7 + 0.3×0.7 + 0.5×0.3×0.3 = 0.955（抽样误差内）
    assert f(cat_na) == pytest.approx(0.955, abs=0.01)


def test_brier_matches_sklearn_and_ece_hand_computed():
    from sklearn.metrics import brier_score_loss

    from src.metrics.risk_metrics import brier_score, expected_calibration_error
    rng = np.random.default_rng(7)
    p = rng.uniform(0, 0.3, 5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    assert abs(brier_score(y, p) - brier_score_loss(y, p)) < 1e-12
    # 手算：两箱，箱内平均预测 0.1 / 0.6，实际 0.0 / 1.0 → ECE = 0.5×0.1 + 0.5×0.4 = 0.25
    yy, pp = np.array([0, 0, 1, 1]), np.array([0.1, 0.1, 0.6, 0.6])
    ece, t = expected_calibration_error(yy, pp, bins=2, strategy="uniform")
    assert ece == pytest.approx(0.25) and t["n"].tolist() == [2, 2]
    ece_q, _ = expected_calibration_error(y, p, bins=10, strategy="quantile")   # 完美校准的模拟数据：ECE 很小
    assert ece_q < 0.015


def test_calibrators_fix_prior_shift():
    from src.metrics.risk_metrics import expected_calibration_error
    from src.models.calibration import IsotonicCalibrator, PlattCalibrator
    rng = np.random.default_rng(11)
    true_p = rng.uniform(0.0, 0.1, 40000)
    y = (rng.uniform(size=40000) < true_p).astype(int)
    over = np.clip(true_p * 1.6, 0, 1)                                   # 模拟先验漂移：系统性高估 60%
    fit, ev = slice(0, 20000), slice(20000, 40000)
    raw_ece = expected_calibration_error(y[ev], over[ev])[0]
    for cal in (PlattCalibrator(), IsotonicCalibrator()):
        c = cal.fit(over[fit], y[fit]).predict(over[ev])
        assert expected_calibration_error(y[ev], c)[0] < raw_ece / 2
        assert abs(c.mean() - y[ev].mean()) < 0.003
