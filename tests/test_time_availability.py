"""审批时可用性回归测试：未来记录注入不变性、结果字段遮罩与分母、父子记录、同日策略、还款期过滤、真实历史仍生效。

所有特征都经由真实的 connect() 视图与 sql/*.sql 计算，不另写一套逻辑。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.availability import LEVELS, audit, load_rules
from src.features.duckdb_feature_engine import connect
from src.utils.config import ROOT, load_config

CFG = load_config()
DECISION = pd.Timestamp("2020-06-15")


def _write(tmp: Path, ap1: list[dict], ap2: list[dict] | None = None, a2: list[dict] | None = None) -> None:
    pd.DataFrame(ap1).to_parquet(tmp / "train_applprev_1_0.parquet")
    pd.DataFrame(ap2 or [{"case_id": 1, "num_group1": 0, "num_group2": 0, "conts_type_509L": "PHONE"}]).to_parquet(tmp / "train_applprev_2.parquet")
    pd.DataFrame(a2 or [_pay(2, 0, 0, 2019.0, 1.0, 0.0)]).to_parquet(tmp / "train_credit_bureau_a_2_0.parquet")
    pd.DataFrame({"case_id": [1], "num_group1": [0], "num_group2": [0], "addres_role_871L": ["PERMANENT"]}).to_parquet(tmp / "train_person_2.parquet")
    pd.DataFrame({"case_id": [1, 1], "num_group1": [0, 0], "num_group2": [0, 1], "pmts_date_1107D": ["2020-05-01", "2020-07-01"],
                  "pmts_dpdvalue_108P": [1.0, 60.0]}).to_parquet(tmp / "train_credit_bureau_b_2.parquet")


def _ap(case: int, g: int, created: str | None, status: str = "A", amount: float = 100.0, **kw) -> dict:
    row = {"case_id": case, "num_group1": g, "creationdate_885D": created, "status_219L": status, "credamount_590A": amount,
           "annuity_853A": 10.0, "actualdpd_943P": 0.0, "rejectreason_755M": "a55475b1", "approvaldate_319D": None,
           "dateactivated_425D": None}
    row.update(kw)
    return row


def _features(tmp: Path, level: str, sql: str = "02_applprev_features.sql") -> pd.DataFrame:
    cohort = pd.DataFrame({"case_id": [1, 2, 3], "date_decision": [DECISION] * 3})
    con, found = connect(tmp, cohort, CFG, tmp / "duck", availability_level=level)
    out = con.execute((ROOT / "sql" / sql).read_text()).df().set_index("case_id")
    con.close()
    return out.reindex([1, 2, 3])


BASE_ROWS = [_ap(1, 0, "2020-01-01", "A", 100.0), _ap(1, 1, "2019-06-01", "D", 300.0),
             _ap(2, 0, "2020-03-01", "K", 50.0)]


def test_future_record_injection_is_invisible(tmp_path):
    """追加一条审批后才创建、金额极大且状态为 D 的历史申请及其子记录：full 级别下特征完全不变，原始审计计数增加。"""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _write(a, BASE_ROWS, [{"case_id": 1, "num_group1": 0, "num_group2": 0, "conts_type_509L": "PHONE"}])
    _write(b, BASE_ROWS + [_ap(1, 2, "2020-06-20", "D", 1e9)],
           [{"case_id": 1, "num_group1": 0, "num_group2": 0, "conts_type_509L": "PHONE"},
            {"case_id": 1, "num_group1": 2, "num_group2": 0, "conts_type_509L": "EMAIL"}])
    for level in ("applprev_rows", "full", "conservative"):
        pd.testing.assert_frame_equal(_features(a, level), _features(b, level), check_like=True)
        pd.testing.assert_frame_equal(_features(a, level, "06_depth2_features.sql"), _features(b, level, "06_depth2_features.sql"),
                                      check_like=True)
    old_a, old_b = _features(a, "old"), _features(b, "old")
    assert old_b.loc[1, "APP_CNT"] == 3 and old_a.loc[1, "APP_CNT"] == 2          # 旧口径会把未来记录算进去
    assert old_b.loc[1, "APP_STATUS_D_RATE"] > old_a.loc[1, "APP_STATUS_D_RATE"]
    cohort = pd.DataFrame({"case_id": [1, 2, 3], "date_decision": [DECISION] * 3})
    con, found = connect(b, cohort, CFG, b / "duck")
    rec = {r["table"]: r for r in audit(con, found, load_rules())}
    assert rec["applprev_1"]["raw_future_rows"] == 1 and rec["applprev_1"]["rows_excluded"] == 1
    assert rec["applprev_2"]["excluded_parent_missing"] == 1                       # 子记录随父记录一起剔除


def test_late_result_masked_and_denominator_fixed(tmp_path):
    """申请创建早、审批结果晚：申请计数保留，状态与拒绝原因不提前进入比例，分子分母同步排除。"""
    rows = BASE_ROWS + [_ap(2, 1, "2020-05-01", "D", 70.0, approvaldate_319D="2020-07-01", rejectreason_755M="R1")]
    _write(tmp_path, rows)
    full, old = _features(tmp_path, "full"), _features(tmp_path, "old")
    assert full.loc[2, "APP_CNT"] == 2 and old.loc[2, "APP_CNT"] == 2
    assert full.loc[2, "APP_STATUS_D_RATE"] == 0.0                                 # 只剩已知状态 K
    assert old.loc[2, "APP_STATUS_D_RATE"] == 0.5
    assert full.loc[2, "APP_REJECT_REASON_RATE"] == 0.0 and old.loc[2, "APP_REJECT_REASON_RATE"] == 0.5


def test_all_results_unknown_gives_missing_rate(tmp_path):
    _write(tmp_path, BASE_ROWS + [_ap(3, 0, "2020-05-01", "D", 70.0, dateactivated_425D="2020-06-30")])
    f = _features(tmp_path, "full")
    assert f.loc[3, "APP_CNT"] == 1 and pd.isna(f.loc[3, "APP_STATUS_D_RATE"])     # 没有已知状态时为缺失，而不是 0


def test_same_day_policy_and_missing_time(tmp_path):
    _write(tmp_path, BASE_ROWS + [_ap(2, 1, "2020-06-15", "D", 70.0), _ap(2, 2, None, "D", 80.0)])
    assert _features(tmp_path, "full").loc[2, "APP_CNT"] == 3                     # 主流程：同日与缺失时间保留（代理条件）
    assert _features(tmp_path, "conservative").loc[2, "APP_CNT"] == 1             # 保守场景：剔除


def test_all_history_filtered_keeps_case(tmp_path):
    _write(tmp_path, BASE_ROWS + [_ap(3, 0, "2020-06-30", "D", 70.0)])
    f = _features(tmp_path, "full")
    assert 3 in f.index and pd.isna(f.loc[3, "APP_CNT"])                           # 与“无任何历史申请”的客户一致


def test_real_history_still_changes_features(tmp_path):
    """防止把全部历史过滤掉：新增一条审批前的真实记录，特征必须改变。"""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _write(a, BASE_ROWS)
    _write(b, BASE_ROWS + [_ap(2, 1, "2020-06-01", "D", 500.0)])
    fa, fb = _features(a, "full"), _features(b, "full")
    assert fb.loc[2, "APP_CNT"] == 2 and fb.loc[2, "APP_STATUS_D_RATE"] == 0.5 and fb.loc[2, "APP_LAST_CREDAMOUNT"] == 500.0
    assert fa.loc[2, "APP_LAST_CREDAMOUNT"] == 50.0


def test_latest_record_tie_break_is_stable(tmp_path):
    _write(tmp_path, BASE_ROWS + [_ap(2, 1, "2020-03-01", "A", 999.0, actualdpd_943P=7.0)])
    f = _features(tmp_path, "full")
    assert f.loc[2, "APP_LAST_CREDAMOUNT"] == 50.0 and f.loc[2, "APP_LAST_ACTUALDPD"] == 0.0   # 同日按 num_group1 取第一条，两字段同源


def _pay(case, g1, g2, ay=None, am=None, ad=None, cy=None, cm=None, cd=None) -> dict:
    return {"case_id": case, "num_group1": g1, "num_group2": g2, "pmts_year_1139T": ay, "pmts_month_706T": am, "pmts_dpd_1073P": ad,
            "pmts_overdue_1140A": None if ad is None else 0.0, "pmts_year_507T": cy, "pmts_month_158T": cm, "pmts_dpd_303P": cd,
            "pmts_overdue_1152A": None if cd is None else 0.0, "collater_valueofguarantee_1124L": 1.0}


def test_bureau_payment_periods_after_decision_month(tmp_path):
    pays = [_pay(1, 0, 0, 2020.0, 5.0, 5.0),                       # 审批月之前：保留
            _pay(1, 0, 1, 2020.0, 7.0, 99.0),                      # 审批月之后的在贷还款：整行剔除
            _pay(1, 0, 2, 2021.0, None, 50.0),                     # 只有年份且晚于审批年：整行剔除
            _pay(1, 1, 0, 2020.0, 8.0, 77.0, 2019.0, 3.0, 2.0),    # 在贷组未来、结清组过去：只遮罩在贷组
            _pay(2, 0, 0, 2020.0, 6.0, 9.0)]                       # 同月：主流程保留，保守场景剔除
    _write(tmp_path, BASE_ROWS, a2=pays)
    full = _features(tmp_path, "full", "06_depth2_features.sql")
    cons = _features(tmp_path, "conservative", "06_depth2_features.sql")
    old = _features(tmp_path, "old", "06_depth2_features.sql")
    assert full.loc[1, "D2CBA_pmts_dpd_1073P_max"] == 5.0 and old.loc[1, "D2CBA_pmts_dpd_1073P_max"] == 99.0
    assert full.loc[1, "D2CBA_pmts_dpd_303P_max"] == 2.0                           # 结清组信息仍保留
    assert full.loc[1, "D2CBA_CNT"] == 2 and old.loc[1, "D2CBA_CNT"] == 4
    assert full.loc[2, "D2CBA_pmts_dpd_1073P_max"] == 9.0 and pd.isna(cons.loc[2, "D2CBA_pmts_dpd_1073P_max"])
    # credit_bureau_b_2：审批日之后的还款日期整行剔除
    assert full.loc[1, "D2CBB_pmts_dpdvalue_108P_max"] == 1.0 and old.loc[1, "D2CBB_pmts_dpdvalue_108P_max"] == 60.0


def test_levels_are_ordered_and_default_is_full():
    r = load_rules()
    assert tuple(r["levels"]) == LEVELS and r["level"] == "full"
    assert set(r["unverified"]) >= {"credit_bureau_a_1", "tax_registry_a_1", "static_0"}


def test_registered_table_without_time_columns_passes_through(tmp_path):
    """登记了规则但缺少时间列的表（如简化或合成数据中的 credit_bureau_b_2 没有还款日期）：原样透传，不报语法错误。"""
    _write(tmp_path, BASE_ROWS)
    pd.DataFrame({"case_id": [1], "num_group1": [0], "num_group2": [0], "pmts_dpdvalue_108P": [3.0]}).to_parquet(tmp_path / "train_credit_bureau_b_2.parquet")
    assert _features(tmp_path, "full", "06_depth2_features.sql").loc[1, "D2CBB_pmts_dpdvalue_108P_max"] == 3.0
