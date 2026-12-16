"""向前回放的折定义：窗口顺序与不重叠、标签延迟间隔、事先规定的扩窗规则、不可估计判定，以及折内初筛只看训练窗。"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.folds import build_separated, original_fold, screen_features, source_of, spec_from_record

WIN = {"select": 8, "calib": 4, "policy": 4}


def _events(per_week: float = 50, weeks: int = 92, low: dict | None = None) -> pd.Series:
    ev = pd.Series(per_week, index=range(weeks), dtype=float)
    for w, v in (low or {}).items():
        ev.loc[w] = v
    return ev


def test_default_windows_follow_plan_and_do_not_overlap():
    s = build_separated("A", (45, 52), _events(), 0, WIN, 100, 12)
    assert s.status == "ok"
    assert s.windows == {"train": (0, 28), "select": (29, 36), "calib": (37, 40), "policy": (41, 44)}
    bounds = [s.windows[k] for k in ("train", "select", "calib", "policy")]
    assert all(bounds[i][1] + 1 == bounds[i + 1][0] for i in range(3))      # 首尾相接、互不重叠
    assert s.last_fit_week == 44 < s.outer[0]


@pytest.mark.parametrize("lag", [4, 8, 12])
def test_label_lag_leaves_a_gap_before_outer_window(lag):
    s0 = build_separated("C", (61, 68), _events(), 0, WIN, 100, 12)
    s = build_separated("C", (61, 68), _events(), lag, WIN, 100, 12)
    assert s.last_fit_week == 61 - lag - 1                                  # label_available_at = 周 + lag < 外层起点
    for k in ("select", "calib", "policy"):
        assert s.windows[k] == (s0.windows[k][0] - lag, s0.windows[k][1] - lag)
    w = np.arange(92)
    fit_weeks = w[np.any([s.mask(w, k) for k in ("train", "select", "calib", "policy")], axis=0)]
    assert fit_weeks.max() + lag < s.outer[0]


def test_sparse_window_is_extended_backwards_by_prespecified_rule():
    ev = _events(low={65: 5, 66: 5, 67: 5, 68: 5})                       # 原策略窗 65–68 只有 20 笔违约
    s = build_separated("D", (69, 76), ev, 0, WIN, 100, 12)
    assert s.windows["policy"] == (63, 68) and s.extended_weeks["policy"] == 2   # 20 + 50 + 50 >= 100
    assert s.windows["calib"] == (59, 62) and s.windows["select"] == (51, 58) and s.windows["train"] == (0, 50)


def test_fold_without_enough_history_is_not_estimable():
    s = build_separated("A", (20, 27), _events(), 4, WIN, 100, 12)
    assert s.status == "not_estimable" and "训练窗" in s.reason
    s2 = build_separated("A", (45, 52), _events(per_week=1), 0, WIN, 100, 12)
    assert s2.status == "not_estimable" and "不足" in s2.reason


def test_split_labels_and_original_protocol():
    s = build_separated("B", (53, 60), _events(), 0, WIN, 100, 12)
    w = pd.Series(np.arange(92))
    lab = s.split_labels(w)
    assert set(w[lab == "train"]) == set(range(0, 37)) and set(w[lab == "valid"]) == set(range(37, 45))
    assert (lab[w >= 45] == "").all()                                       # 校准窗、策略窗、外层都不参与模型拟合
    o = original_fold(0, 63, 76, 91)
    assert o.protocol == "original" and o.windows["select"] == o.windows["calib"] == o.windows["policy"] == (64, 76)
    assert o.outer == (77, 91)


def test_record_counts_and_round_trip():
    ev = _events()
    rows = pd.Series(1000, index=range(92))
    s = build_separated("A", (45, 52), ev, 4, WIN, 100, 12)
    r = s.record(rows, ev)
    assert r["policy_rows"] == 4000 and r["policy_events"] == 200 and r["outer_events"] == 400 and r["last_fit_week"] == 40
    back = spec_from_record(r)
    assert back.windows == s.windows and back.outer == s.outer and back.lag == 4


def test_screening_is_fitted_on_training_window_only():
    rng = np.random.default_rng(0)
    n = 4000
    week = np.repeat(np.arange(40), n // 40)
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["const_in_train"] = np.where(week < 20, 1.0, rng.normal(size=n))   # 只在训练窗内是常量
    df["b_copy"] = df["b"] * 2.0 + 1e-9 * rng.normal(size=n)               # 与 b 高度相关
    y = pd.Series((rng.random(n) < 0.1).astype(int))
    cfg = {"seed": 42, "prescreen": {"max_missing": 0.95, "max_corr": 0.98, "corr_sample_rows": 100000},
           "leakage": {"iv_suspect_threshold": 0.5, "iv_review_whitelist": {}}}
    g, info = screen_features(df, {"static": list(df.columns), "depth1": [], "depth2": []}, y, week < 20, cfg)
    assert "const_in_train" not in g["static"] and ("b" in g["static"]) != ("b_copy" in g["static"])
    g2, _ = screen_features(df, {"static": list(df.columns), "depth1": [], "depth2": []}, y, week >= 20, cfg)
    assert "const_in_train" in g2["static"]


def test_source_mapping():
    assert source_of("D2CBA_pmts_dpd_303P_mean") == ("credit_bureau_a_2", "D2CBA_CNT")
    assert source_of("CBA_residualamount_856A_mean") == ("credit_bureau_a_1", "CBA_CNT")
    assert source_of("PER0_incometype_1044T") == ("person_1", "PER_CNT")
    assert source_of("pmtnum_254L") == ("static", None)
