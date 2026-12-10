"""防穿越：时间/原始日期列拦截、按周严格递增切分、日期标准化 SQL、WOE / 编码只 fit Train。"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.data.leakage_guard import (ComplianceError, LeakageError, assert_model_features, assert_no_overlap, assert_time_order,
                                    audit_high_iv, audit_missing_jump, forbidden_features, protected_features)
from src.data.loader import week_stratified_sample
from src.data.splitter import ratio_week_bounds, stratified_random_split, week_split
from src.features.binning_woe import WOEBinner
from src.features.duckdb_feature_engine import audit_future_dates, connect
from src.models.gbdt_trainer import CategoryEncoder
from src.models.scorecard_lr import ScorecardModel
from src.utils.config import ROOT, load_config

CFG = load_config()


@pytest.fixture
def toy():
    r = np.random.default_rng(3)
    n = 9200
    week = np.repeat(np.arange(92), 100)
    x1, x2 = r.normal(size=n), r.normal(size=n)
    y = (r.random(n) < 1 / (1 + np.exp(3 - x1 - 0.5 * x2))).astype(int)
    df = pd.DataFrame({"case_id": r.permutation(n), "week": week, "y": y, "x1": x1, "x2": x2,
                       "cat": pd.Categorical(r.choice(list("abc"), n))})
    df.loc[::9, "x2"] = np.nan
    df["split"] = week_split(df["week"], 63, 76)
    return df


def test_week_split_boundaries_and_order(toy):
    s = toy["split"]
    assert toy.loc[s == "train", "week"].max() == 63 and toy.loc[s == "valid", "week"].agg(["min", "max"]).tolist() == [64, 76]
    assert toy.loc[s == "oot", "week"].min() == 77
    assert assert_time_order(toy["week"], s) == {"train": [0, 63], "valid": [64, 76], "oot": [77, 91]}
    assert not any(assert_no_overlap(toy["case_id"], s).values())
    with pytest.raises(ValueError):
        week_split(toy["week"], 70, 60)


def test_random_split_breaks_time_order(toy):
    with pytest.raises(LeakageError):
        assert_time_order(toy["week"], stratified_random_split(toy["y"], {"train": .7, "valid": .15}, 42))


def test_ratio_week_bounds():
    assert ratio_week_bounds(pd.Series(np.arange(20)), 0.7, 0.15) == (13, 16)


@pytest.mark.parametrize("col", ["case_id", "WEEK_NUM", "MONTH", "date_decision", "birth_259D", "dateofcredend_289D"])
def test_forbidden_columns_blocked(col):
    df = pd.DataFrame({col: [1, 2], "ok_1A": [1.0, 2.0], "birth_259_DAYS": [10, 20]})
    with pytest.raises(LeakageError):
        assert_model_features(df, [col, "ok_1A"], CFG)
    assert_model_features(df, ["ok_1A", "birth_259_DAYS"], CFG)        # 已转换为相对天数的列放行


def test_datetime_dtype_blocked():
    df = pd.DataFrame({"some_feature": pd.to_datetime(["2020-01-01", "2020-02-01"])})
    assert forbidden_features(df, ["some_feature"], [], r"_\d+D$") == ["some_feature"]


def test_date_normalization_sql(tmp_path):
    """norm()：D 日期 -> 相对审批日天数，未来日期置 NULL，掩码缺失 -> NULL，date_decision 不输出。"""
    pd.DataFrame({"case_id": [1, 2], "num_group1": [0, 0], "birth_259D": ["2019-12-01", "2020-01-01"],
                  "lastdate_640D": ["2020-02-01", None], "amt_770A": [5.0, 7.0], "cat_123M": ["x", "a55475b1"],
                  "dateofcredend_289D": ["2021-01-10", "2099-01-01"]}
                 ).to_parquet(tmp_path / "train_static_0_0.parquet")
    pd.DataFrame({"case_id": [1, 2], "q_1L": [1.0, 2.0]}).to_parquet(tmp_path / "train_static_cb_0.parquet")
    cohort = pd.DataFrame({"case_id": [1, 2], "date_decision": pd.to_datetime(["2020-01-10", "2020-03-01"])})
    con, found = connect(tmp_path, cohort, CFG, tmp_path / "tmp")
    out = con.execute((ROOT / "sql" / "01_static_and_date_norm.sql").read_text()).df().set_index("case_id")
    assert out.loc[1, "birth_259_DAYS"] == 40 and out.loc[2, "birth_259_DAYS"] == 60
    assert pd.isna(out.loc[1, "lastdate_640_DAYS"])                    # 2020-02-01 晚于审批日 -> NULL
    assert out.loc[1, "cat_123M"] == "x" and pd.isna(out.loc[2, "cat_123M"])
    assert "date_decision" not in out.columns and not any(c.endswith("D") and c[-2].isdigit() for c in out.columns)
    # 白名单计划到期日：保留为负天数；晚于审批日超过 50 年的哨兵值置 NULL
    assert out.loc[1, "dateofcredend_289_DAYS"] == -366 and pd.isna(out.loc[2, "dateofcredend_289_DAYS"])
    assert not any("WL" in c or "ZPAD" in c for c in out.columns if not c.startswith("ZPAD"))
    aud = audit_future_dates(con, found, CFG["leakage"]["sentinel_future_years"])["static_0"]
    wl, other = aud["columns_with_future"]["dateofcredend_289D"], aud["columns_with_future"]["lastdate_640D"]
    assert wl["whitelisted"] and wl["future"] == 2 and wl["sentinel"] == 1
    assert not other["whitelisted"] and other["future"] == 1
    assert aud["future_values_nulled"] == 2 and aud["whitelist_future_kept"] == 1


def test_week_stratified_sample_keeps_all_weeks(toy):
    s = week_stratified_sample(toy, "week", "y", 3000, 42)
    assert s["week"].nunique() == 92 and abs(len(s) - 3000) < 200
    assert abs(s["y"].mean() - toy["y"].mean()) < 0.01


def test_high_iv_blocked_unless_reviewed(toy):
    toy["leak"] = toy["y"] + np.random.default_rng(0).normal(0, 0.1, len(toy))
    assert audit_high_iv(toy, toy["y"], ["leak", "cat"], 0.5, {})["blocked"] == ["leak"]
    assert audit_high_iv(toy, toy["y"], ["leak"], 0.5, {"leak": "reviewed"})["blocked"] == []


def test_missing_jump_detected(toy):
    other = toy.copy()
    other["x1"] = np.nan
    assert [d["feature"] for d in audit_missing_jump(toy, other, ["x1", "x2"], 0.1)] == ["x1"]


def test_woe_transform_is_readonly_and_train_only(toy):
    tr, va = toy[toy["split"] == "train"], toy[toy["split"] == "valid"]
    b = WOEBinner().fit(tr, tr["y"], ["x1", "x2", "cat"])
    before = {k: (v.edges.copy(), dict(v.woe)) for k, v in b.bins.items()}
    out = b.transform(va.assign(x1=1e9, cat=pd.Categorical(["never_seen"] * len(va))))
    assert np.isfinite(out.to_numpy()).all()
    for k, (e, w) in before.items():
        assert np.array_equal(b.bins[k].edges, e) and b.bins[k].woe == w
    t = b.bins["x1"].table
    assert t["n"].sum() == len(tr) and t["bads"].sum() == tr["y"].sum()


def test_scorecard_invariant_to_valid_and_oot(toy):
    """毒化 Valid/OOT 的标签与取值后重训，评分卡必须逐位一致。"""
    poisoned = toy.copy()
    m = poisoned["split"] != "train"
    poisoned.loc[m, "y"] = 1
    poisoned.loc[m, "x1"] = -99.0
    ms = [ScorecardModel(CFG).fit(d[d["split"] == "train"], d.loc[d["split"] == "train", "y"], ["x1", "x2", "cat"])
          for d in (toy, poisoned)]
    pd.testing.assert_frame_equal(ms[0].scorecard_table(), ms[1].scorecard_table())


def test_category_encoder_train_only():
    tr = pd.DataFrame({"c": ["a", "b", None], "h": [f"v{i}" for i in range(3)]})
    va = pd.DataFrame({"c": ["b", "zzz", None], "h": ["v0", "new", None]})
    e = CategoryEncoder(max_levels=2).fit(tr, ["c", "h"])
    out = e.transform(va)
    assert out["c"].tolist() == [1, 2, 2]                               # 未见/缺失 -> 末位编码
    assert out["h"].tolist() == pytest.approx([1 / 3, 0.0, 0.0])       # 高基数 -> Train 频率
    assert e.cats == ["c"]


# ---------- 受保护属性合规拦截 ----------
def test_protected_features_match_stems_and_aggregates():
    raw = CFG["compliance"]["protected_attributes_dropped"]
    feats = ["PER0_sex_738L", "APP_familystate_726L_mode", "maritalst_385M", "PER0_gender_992L", "PER0_maritalst_703L",
             "unisex_738L", "sex_7380L", "credamount_770A", "APP_familystate_7260L_mode", "PER0_incometype_1044T"]
    assert protected_features(feats, raw) == ["PER0_sex_738L", "APP_familystate_726L_mode", "maritalst_385M",
                                              "PER0_gender_992L", "PER0_maritalst_703L"]


def test_protected_age_features_include_domain_derivatives():
    age = CFG["compliance"]["protected_attributes_age"]
    feats = ["PER0_birth_259_DAYS", "DOM_EMPLOYED_AGE_RATIO", "DOM_AGE_YEARS", "dateofbirth_337_DAYS", "birthdate_574_DAYS",
             "DOM_CREDIT_ANNUITY_RATIO", "DOM_STATIC_N_MISSING", "PER0_empl_employedfrom_271_DAYS"]
    assert protected_features(feats, age) == ["PER0_birth_259_DAYS", "DOM_EMPLOYED_AGE_RATIO", "DOM_AGE_YEARS",
                                              "dateofbirth_337_DAYS", "birthdate_574_DAYS"]


@pytest.mark.parametrize("col", ["PER0_sex_738L", "APP_familystate_726L_mode", "maritalst_893M"])
def test_protected_attribute_blocked_before_training(col):
    df = pd.DataFrame({col: [1.0, 2.0], "ok_1A": [1.0, 2.0]})
    with pytest.raises(ComplianceError):
        assert_model_features(df, [col, "ok_1A"], CFG)
    assert_model_features(df, ["ok_1A"], CFG)                          # 合规特征正常放行


def test_compliance_config_is_consistent():
    cp = CFG["compliance"]
    dropped, age = cp["protected_attributes_dropped"], cp["protected_attributes_age"]
    protected_features([], dropped + age)                              # 列名格式不合法会抛错
    assert not set(dropped) & set(age)
    assert cp["fairness_audit_column"] in dropped                      # 审计用的性别列本身必在拦截名单内，不可能入模
    assert not set(cp["protected_attributes_review"]) & set(dropped + age)


# ---------- 合规枚举值归并（HANDICAPPED* -> OTHER） ----------
def test_raw_view_merges_disability_enum_values(tmp_path):
    pd.DataFrame({"case_id": [1, 2, 3, 4], "num_group1": [0, 0, 0, 0],
                  "incometype_1044T": ["HANDICAPPED_2", "HANDICAPPED", "EMPLOYED", None]}).to_parquet(tmp_path / "train_person_1.parquet")
    cohort = pd.DataFrame({"case_id": [1, 2, 3, 4], "date_decision": pd.to_datetime(["2020-01-10"] * 4)})
    con, _ = connect(tmp_path, cohort, CFG, tmp_path / "tmp")
    got = dict(con.execute("SELECT case_id, incometype_1044T FROM raw_person_1 ORDER BY case_id").fetchall())
    assert got == {1: "OTHER", 2: "OTHER", 3: "EMPLOYED", 4: None}


def test_disability_enum_value_blocked_before_training():
    rule = CFG["compliance"]["enum_value_remediation"][0]
    assert rule["status"] == "applied" and rule["merge_values_prefix"] == "HANDICAPPED"
    bad = pd.DataFrame({"PER0_incometype_1044T": pd.Categorical(["EMPLOYED", "HANDICAPPED_3", "OTHER"]), "ok_1A": [1.0, 2.0, 3.0]})
    with pytest.raises(ComplianceError):
        assert_model_features(bad, ["PER0_incometype_1044T", "ok_1A"], CFG)
    good = bad.assign(PER0_incometype_1044T=pd.Categorical(["EMPLOYED", "OTHER", "OTHER"], categories=["EMPLOYED", "HANDICAPPED_3", "OTHER"]))
    assert_model_features(good, ["PER0_incometype_1044T", "ok_1A"], CFG)       # 未出现的空类别不算违规
    nuniq = pd.DataFrame({"PER_incometype_1044T_nuniq": [1.0, 2.0]})               # 数值聚合列不做取值检查
    assert_model_features(nuniq, ["PER_incometype_1044T_nuniq"], CFG)
