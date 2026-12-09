"""评分卡：分数与违约概率严格反相关、刻度正确、分箱单调、明细可复算。"""
import numpy as np
import pandas as pd
import pytest

from src.models.scorecard_lr import ScorecardModel, scale_params, vif_values
from src.utils.config import load_config


@pytest.fixture(scope="module")
def model():
    r = np.random.default_rng(5)
    n = 20000
    x = r.normal(size=(n, 4))
    y = pd.Series((r.random(n) < 1 / (1 + np.exp(2.5 - x[:, 0] + .6 * x[:, 1] - .4 * x[:, 2]))).astype(int))
    df = pd.DataFrame(x, columns=list("abcd"))
    df["dup"] = df["a"] + r.normal(0, .05, n)                    # 高度共线
    df.loc[r.random(n) < .2, "b"] = np.nan
    return ScorecardModel(load_config()).fit(df, y, list(df.columns)), df, y


def test_score_strictly_decreasing_in_pd(model):
    m, df, _ = model
    p, s = m.predict_proba(df), m.score(df)
    t = pd.DataFrame({"p": p.round(12), "s": s}).drop_duplicates("p").sort_values("p")
    assert (np.diff(t["s"]) < 0).all()


def test_scale():
    a, b = scale_params(600, 1 / 15, 20)
    assert abs(a - b * np.log(1 / 15) - 600) < 1e-9
    assert abs((a - b * np.log(2 / 15)) - 580) < 1e-9            # 坏好比翻倍 -> 减 20 分


def test_bins_monotone_and_min_size(model):
    m, _, _ = model
    for f in m.features:
        fb = m.binner.bins[f]
        t = fb.table[fb.table["bin"] >= 0]
        d = np.diff(t["bad_rate"])
        if fb.missing_to == -1:
            assert (d > 0).all() if fb.direction == "increasing" else (d < 0).all()
        assert fb.table["share"].min() >= 0.05 - 1e-9


def test_coef_sign_collinearity_vif(model):
    m, df, _ = model
    assert (m.coef > 0).all()
    assert not {"a", "dup"} <= set(m.features)
    assert vif_values(m.binner.transform(df, m.features)).max() < 5


def test_table_reproduces_score(model):
    """用打分明细表逐箱相加，必须复现模型分。"""
    m, df, _ = model
    t = m.scorecard_table()
    total = np.full(len(df), t.loc[t["feature"] == "BASE", "points"].iloc[0])
    w = m.binner.transform(df, m.features)
    for f in m.features:
        tf = t[t["feature"] == f]
        total += w[f].map(dict(zip(tf["woe"], tf["points"]))).to_numpy()
    assert np.abs(total - m.score(df)).max() < 1e-2


def test_swap_matrix_definition():
    """Swap-in = 基线拒绝、挑战者批准；Swap-out = 基线批准、挑战者拒绝。"""
    from src.policy.threshold_policy import swap_analysis
    y = np.array([0, 0, 1, 1])
    base = np.array([0.1, 0.9, 0.2, 0.8])          # 通过率 50%：基线批准 0、2
    chal = np.array([0.1, 0.2, 0.9, 0.8])          # 挑战者批准 0、1
    m = swap_analysis(y, base, chal, 0.5)["matrix"]
    assert (m["swap_in"]["n"], m["swap_in"]["bads"]) == (1, 0)    # 样本 1
    assert (m["swap_out"]["n"], m["swap_out"]["bads"]) == (1, 1)  # 样本 2


def test_approval_parity_and_disparate_impact():
    from src.policy.threshold_policy import approval_parity
    approved = np.array([1, 1, 1, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
    group = np.array(["F"] * 5 + ["M"] * 4 + [None], dtype=object)
    y = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 1])
    r = approval_parity(approved, group, y)
    assert r["groups"]["F"]["approval_rate"] == pytest.approx(0.8) and r["groups"]["M"]["approval_rate"] == pytest.approx(0.5)
    assert r["high_group"] == "F" and r["low_group"] == "M"
    assert r["gap_pp"] == pytest.approx(30.0) and r["disparate_impact_ratio"] == pytest.approx(0.5 / 0.8)
    assert r["groups"]["F"]["approved_bad_rate"] == pytest.approx(0.25) and r["n_group_missing"] == 1
