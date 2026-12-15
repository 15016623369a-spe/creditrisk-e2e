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
    """按真实数据的共现结构写还款子记录（不照抄规则配置）：在贷组 = 年 1139T + 月 158T + 1073P / 1140A，
    结清组 = 年 507T + 月 706T + 303P / 1152A。真实数据中两组同时出现时两个月份列取值相同。"""
    return {"case_id": case, "num_group1": g1, "num_group2": g2, "pmts_year_1139T": ay, "pmts_month_158T": am, "pmts_dpd_1073P": ad,
            "pmts_overdue_1140A": None if ad is None else 0.0, "pmts_year_507T": cy, "pmts_month_706T": cm, "pmts_dpd_303P": cd,
            "pmts_overdue_1152A": None if cd is None else 0.0, "collater_valueofguarantee_1124L": 1.0}


def test_bureau_payment_periods_after_decision_month(tmp_path):
    pays = [_pay(1, 0, 0, 2020.0, 5.0, 5.0),                       # 审批月之前：保留
            _pay(1, 0, 1, 2020.0, 7.0, 99.0),                      # 审批月之后的在贷还款：整行剔除
            _pay(1, 0, 2, 2021.0, None, 50.0),                     # 只有年份且晚于审批年：整行剔除
            _pay(1, 1, 0, 2020.0, 8.0, 77.0, 2019.0, 8.0, 2.0),    # 在贷组未来、结清组过去（同月不同年）：只遮罩在贷组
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


def test_same_year_later_month_single_group_records_are_invisible(tmp_path):
    """真实数据中绝大多数还款记录只有一组有值。注入审批同年、晚一个月且只有一组有值的记录（在贷组、结清组各一条，
    逾期与金额都很大）：主流程下全部 Depth=2 征信特征不变。若年月配对错误，规则会因找不到月份退回按年比较而漏掉它们。"""
    base = [_pay(1, 0, 0, 2020.0, 5.0, 3.0), _pay(1, 0, 1, None, None, None, 2019.0, 11.0, 1.0), _pay(2, 0, 0, 2019.0, 1.0, 0.0)]
    inject = [_pay(1, 0, 2, 2020.0, 7.0, 90.0), _pay(1, 0, 3, None, None, None, 2020.0, 7.0, 80.0)]
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _write(a, BASE_ROWS, a2=base)
    _write(b, BASE_ROWS, a2=base + inject)
    fa, fb = _features(a, "full", "06_depth2_features.sql"), _features(b, "full", "06_depth2_features.sql")
    pd.testing.assert_frame_equal(fa, fb, check_like=True)
    assert fa.loc[1, "D2CBA_pmts_dpd_1073P_max"] == 3.0 and fa.loc[1, "D2CBA_pmts_dpd_303P_max"] == 1.0
    old = _features(b, "old", "06_depth2_features.sql")
    assert old.loc[1, "D2CBA_pmts_dpd_1073P_max"] == 90.0 and old.loc[1, "D2CBA_pmts_dpd_303P_max"] == 80.0   # 旧口径会用到未来记录


def test_latest_application_fields_come_from_one_record(tmp_path):
    """最近一笔金额缺失、逾期 3 天，更早一笔金额 500、逾期 0 天：最近记录应为 (缺失, 3)，金额不回退到更早的申请。"""
    rows = [_ap(1, 0, "2020-05-01", "A", None, actualdpd_943P=3.0), _ap(1, 1, "2019-01-01", "A", 500.0, actualdpd_943P=0.0),
            _ap(2, 0, "2020-03-01", "K", 50.0, actualdpd_943P=None), _ap(2, 1, "2018-03-01", "K", 70.0, actualdpd_943P=9.0),
            _ap(3, 0, None, "A", 40.0), _ap(3, 1, None, "A", 60.0)]
    _write(tmp_path, rows)
    f = _features(tmp_path, "full")
    assert pd.isna(f.loc[1, "APP_LAST_CREDAMOUNT"]) and f.loc[1, "APP_LAST_ACTUALDPD"] == 3.0
    assert f.loc[2, "APP_LAST_CREDAMOUNT"] == 50.0 and pd.isna(f.loc[2, "APP_LAST_ACTUALDPD"])   # 逾期天数也不回退
    assert pd.isna(f.loc[3, "APP_LAST_CREDAMOUNT"]) and pd.isna(f.loc[3, "APP_LAST_ACTUALDPD"])  # 创建日全部缺失：无最近记录


def test_preflight_period_cooccurrence_detects_wrong_pairing(tmp_path):
    """preflight 的共现检查：按真实结构写的数据在当前规则下为 0；把两个月份列对调后必须报出大量“年有月无”。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    rows = [_pay(1, 0, i, 2020.0, 5.0, 1.0) for i in range(3)] + [_pay(1, 1, i, None, None, None, 2019.0, 4.0, 0.0) for i in range(4)] \
        + [_pay(2, 0, 0, 2020.0, 2.0, 0.0, 2018.0, 2.0, 0.0)]
    f = tmp_path / "a2.parquet"
    pd.DataFrame(rows).to_parquet(f)
    groups = load_rules()["tables"]["credit_bureau_a_2"]["period_groups"]
    ok = pf._period_cooccurrence([f], groups)
    assert all(v["year_without_month"] == v["month_without_year"] == v["fields_outside_group"] == 0 for v in ok.values())
    swapped = [dict(g, month={"pmts_month_158T": "pmts_month_706T", "pmts_month_706T": "pmts_month_158T"}[g["month"]]) for g in groups]
    bad = pf._period_cooccurrence([f], swapped)
    assert bad["active"]["year_without_month"] == 3 and bad["closed"]["year_without_month"] == 4


def test_levels_are_ordered_and_default_is_full():
    r = load_rules()
    assert tuple(r["levels"]) == LEVELS and r["level"] == "full"
    assert set(r["unverified"]) >= {"credit_bureau_a_1", "tax_registry_a_1", "static_0"}


def test_registered_table_without_time_columns_passes_through(tmp_path):
    """登记了规则但缺少时间列的表（如简化或合成数据中的 credit_bureau_b_2 没有还款日期）：原样透传，不报语法错误。"""
    _write(tmp_path, BASE_ROWS)
    pd.DataFrame({"case_id": [1], "num_group1": [0], "num_group2": [0], "pmts_dpdvalue_108P": [3.0]}).to_parquet(tmp_path / "train_credit_bureau_b_2.parquet")
    assert _features(tmp_path, "full", "06_depth2_features.sql").loc[1, "D2CBB_pmts_dpdvalue_108P_max"] == 3.0
