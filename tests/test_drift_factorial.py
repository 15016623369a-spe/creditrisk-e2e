"""新版漂移消融：各组特征集合的定义、D3 / D4 同数量同来源构成、只用训练窗与选模窗判定漂移，以及覆盖 / 已观测取值拆解。"""
import numpy as np
import pandas as pd

from src.evaluation.drift import decompose, factorial_arms, identify_drift, observed_value_psi


def _table(feats, drift, jump, sys_ts):
    return pd.DataFrame({"feature": feats, "drift": [f in drift for f in feats], "coverage_jump": [f in jump for f in feats],
                         "system_timestamp": [f in sys_ts for f in feats],
                         "source": ["credit_bureau_a_1" if f.startswith("CBA_") else ("applprev_1" if f.startswith("APP_") else "static") for f in feats]})


def test_arms_definitions_and_matched_random_retention():
    feats = [f"s{i}" for i in range(20)] + [f"CBA_{i}" for i in range(8)] + [f"APP_{i}" for i in range(6)]
    drift = set(feats[20:])                                      # 14 个漂移特征
    jump = {"CBA_0", "CBA_1", "APP_0"}
    sys_ts = {"APP_5"}
    imp = pd.Series(np.linspace(1, 0, len(feats)), index=feats)  # 越靠前越重要
    imp["CBA_7"], imp["APP_4"] = 5.0, 4.0                         # 允许保留池中重要度最高的两个
    arms, info = factorial_arms(feats, _table(feats, drift, jump, sys_ts), imp, 0.60, 4, 42)
    assert arms["D0"] == feats
    assert set(arms["D1"]) == set(feats) - drift
    assert set(arms["D2"]) == set(feats) - jump
    pool = drift - jump - sys_ts
    k = info["K"]
    assert k == sum(1 for f in pool if imp.rank(ascending=False, method="first")[f] <= len(feats) * 0.4)
    back3 = set(arms["D3"]) - set(arms["D1"])
    assert len(back3) == k and back3 <= pool and {"CBA_7", "APP_4"} <= back3
    src3 = pd.Series([f[:3] for f in back3]).value_counts().to_dict()
    for i in range(4):
        back4 = set(arms[f"D4_s{i}"]) - set(arms["D1"])
        assert len(back4) == k and back4 <= pool                      # 同数量、只从允许保留池抽
        assert pd.Series([f[:3] for f in back4]).value_counts().to_dict() == src3   # 同来源表构成
        assert arms[f"D4_s{i}"] == [f for f in feats if f in set(arms[f"D4_s{i}"])]   # 保持原特征顺序
    assert len({tuple(arms[f"D4_s{i}"]) for i in range(4)}) > 1
    assert info["D4_distinct_sets"] > 1 and not info["D4_identical_to_D3"]
    assert info["retain_pool_by_source"] == {"credit_bureau_a_1": 6, "applprev_1": 4}


def test_random_retention_without_choice_is_flagged_identical():
    """每个来源表的允许保留池都只剩 D3 要放回的数量时，D4 没有随机余地，必须标记为与 D3 相同（不计入 D3 / D4 高低比较）。"""
    feats = [f"s{i}" for i in range(10)] + ["CBA_0", "CBA_1", "APP_0"]
    drift = {"CBA_0", "CBA_1", "APP_0"}
    imp = pd.Series(np.linspace(1, 0, len(feats)), index=feats)
    imp[["CBA_0", "CBA_1", "APP_0"]] = [5.0, 4.0, 3.0]             # 三个都进入前 40%，K = 池子大小
    arms, info = factorial_arms(feats, _table(feats, drift, set(), set()), imp, 0.60, 3, 42)
    assert info["K"] == 3
    assert all(arms[f"D4_s{i}"] == arms["D3"] for i in range(3))
    assert info["D4_distinct_sets"] == 1 and info["D4_identical_to_D3"]


def test_identify_drift_uses_only_training_and_selection_windows():
    rng = np.random.default_rng(1)
    n = 6000
    week = np.repeat(np.arange(30), n // 30)
    tr, va, oo = week < 15, (week >= 15) & (week < 22), week >= 22
    df = pd.DataFrame({"stable": rng.normal(size=n), "shift": rng.normal(size=n), "cover": rng.normal(size=n)})
    df.loc[va, "shift"] += 2.0
    df.loc[va & (rng.random(n) < 0.5), "cover"] = np.nan
    ab = {"weekly_psi_min_rows": 100, "csi_threshold": 0.25, "weekly_psi_threshold": 0.25, "system_timestamp_columns": []}
    t = identify_drift(df, list(df.columns), tr, va, week, ab, 0.10).set_index("feature")
    assert bool(t.loc["shift", "drift"]) and not bool(t.loc["stable", "drift"])
    assert bool(t.loc["cover", "coverage_jump"]) and not bool(t.loc["shift", "coverage_jump"])
    df2 = df.copy()
    df2.loc[oo, "stable"] += 10                                       # 外层回放的变化不得影响判定
    t2 = identify_drift(df2, list(df.columns), tr, va, week, ab, 0.10).set_index("feature")
    pd.testing.assert_frame_equal(t, t2)


def test_observed_value_psi_separates_coverage_from_value_shift():
    rng = np.random.default_rng(2)
    a = pd.Series(rng.normal(size=5000))
    b = pd.Series(rng.normal(size=5000))
    b[:4000] = np.nan                                                 # 只是覆盖下降，取值分布不变
    v, note = observed_value_psi(a, b, 200)
    assert note is None and v < 0.05
    v2, note2 = observed_value_psi(a, pd.Series([np.nan] * 4990 + list(rng.normal(size=10))), 200)
    assert np.isnan(v2) and "几乎全缺失" in note2


def test_decompose_splits_table_presence_from_field_missing():
    n = 1000
    df = pd.DataFrame({"CBA_CNT": [np.nan] * 300 + [2.0] * 700, "CBA_x": [np.nan] * 300 + [1.0] * 500 + [np.nan] * 200})
    tr = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    dec, seg = decompose(df, ["CBA_x"], {"train": tr, "valid": ~tr}, {"all": np.ones(n, bool)}, 10)
    r = dec.iloc[0]
    assert r["source"] == "credit_bureau_a_1"
    assert r["has_record_train"] == 0.4 and r["field_missing_given_record_train"] == 0.0
    assert r["has_record_valid"] == 1.0 and r["field_missing_given_record_valid"] == 0.4
    assert len(seg) == 1 and seg.iloc[0]["segment"] == "all"
