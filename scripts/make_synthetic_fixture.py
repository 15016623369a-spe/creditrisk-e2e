"""合成多周 Parquet 夹具：表名、列名后缀与 2024 Kaggle 数据同构，数值随机生成，仅供烟测与单测。

植入的结构（用于验证管道各环节确实生效）：
- 风险信号随周次缓慢减弱（概念漂移），OOT Gini 呈下降斜率；
- eir_270L 在第 60 周后分布平移且与风险脱钩（Train->Valid 即可识别的漂移特征）；
- 少量日期晚于 date_decision（未来日期，应被审计拦截）；
- M 列含掩码缺失值 a55475b1。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MASK = "a55475b1"


def _dates(base: np.ndarray, back_days: np.ndarray) -> np.ndarray:
    """返回 base - back_days 的 YYYY-MM-DD 字符串（back_days<0 即未来日期）。"""
    d = pd.to_datetime(base) - pd.to_timedelta(back_days, unit="D")
    return np.asarray(d.strftime("%Y-%m-%d"), dtype=object)


def _hash_cat(r: np.random.Generator, n: int, k: int, p_mask: float, prefix: str) -> np.ndarray:
    vals = np.array([f"{prefix}{i:04x}" for i in range(k)], dtype=object)
    out = vals[r.integers(0, k, n)]
    out[r.random(n) < p_mask] = MASK
    return out


def _child(r: np.random.Generator, ids: np.ndarray, lam: float, p_none: float) -> np.ndarray:
    """为每个父记录生成 0..N 个子记录的父下标。"""
    k = np.where(r.random(len(ids)) < p_none, 0, 1 + r.poisson(lam, len(ids)))
    return np.repeat(np.arange(len(ids)), k)


def _write(df: pd.DataFrame, out: Path, name: str, parts: int = 1) -> None:
    for i, chunk in enumerate(np.array_split(np.arange(len(df)), parts)):
        fn = f"{name}_{i}.parquet" if parts > 1 else f"{name}.parquet"
        df.iloc[chunk].to_parquet(out / fn, index=False)


def _group1(ix: np.ndarray) -> np.ndarray:
    return pd.Series(ix).groupby(ix).cumcount().to_numpy()


def _home_credit_2024(out: Path, n: int, seed: int) -> None:
    r = np.random.default_rng(seed)
    week = np.sort(r.integers(0, 92, n))
    dec = pd.Timestamp("2019-01-01") + pd.to_timedelta(week * 7 + r.integers(0, 7, n), unit="D")
    dec_s = np.asarray(dec.strftime("%Y-%m-%d"), dtype=object)
    risk = r.normal(size=n)
    strength = 1.0 - 0.004 * week                                     # 概念漂移：信号逐周减弱
    y = (r.random(n) < 1 / (1 + np.exp(-(-3.75 + strength * risk)))).astype(int)
    ids = np.arange(n) + 1000
    base = pd.DataFrame({"case_id": ids, "date_decision": dec_s, "MONTH": dec.year * 100 + dec.month,
                         "WEEK_NUM": week, "target": y})
    base.to_parquet(out / "train_base.parquet", index=False)

    def noisy(w: float, m: np.ndarray | None = None) -> np.ndarray:
        rr = risk if m is None else risk[m]
        return w * rr + np.sqrt(1 - w * w) * r.normal(size=len(rr))

    cred = np.exp(r.normal(10.8, 0.7, n)).round(0)
    late = week >= 60
    eir = np.where(late, 0.30 + 0.03 * r.normal(size=n), 0.20 + 0.03 * noisy(0.5))  # 后期平移且与风险脱钩
    future = r.random(n) < 0.03
    static = pd.DataFrame({
        "case_id": ids, "credamount_770A": cred, "annuity_780A": (cred * r.uniform(.03, .1, n)).round(0),
        "maxdpdlast24m_143P": np.where(r.random(n) < .7, 0, np.round(np.exp(1 + .8 * noisy(.5)))),
        "pmtssum_45A": np.where(r.random(n) < .4, np.nan, np.exp(r.normal(9, 1, n))),
        "price_1097A": cred * r.uniform(.8, 1.1, n), "eir_270L": eir,
        "applicationscnt_867L": r.poisson(np.exp(.3 * noisy(.4))).astype(float),
        "credtype_322L": r.choice(["CAL", "COL", "REL"], n, p=[.6, .3, .1]),
        "lastrejectreasonclient_4145040M": _hash_cat(r, n, 12, .6, "c"),
        "lastapprdate_640D": np.where(r.random(n) < .3, None, _dates(dec, r.integers(30, 2000, n))),
        "datefirstoffer_1144D": _dates(dec, np.where(future, -r.integers(1, 200, n), r.integers(1, 3000, n))),
    })
    _write(static, out, "train_static_0", parts=2)
    cbm = r.random(n) < .9
    m = int(cbm.sum())
    q30 = r.poisson(np.exp(-.5 + .5 * noisy(.5, cbm)))
    pd.DataFrame({
        "case_id": ids[cbm], "dateofbirth_337D": _dates(dec[cbm], r.integers(21 * 365, 65 * 365, m)),
        "days30_165L": q30.astype(float), "days90_310L": (q30 + r.poisson(1, m)).astype(float),
        "days180_256L": (q30 + r.poisson(2, m)).astype(float), "days360_512L": (q30 + r.poisson(4, m)).astype(float),
        "numberofqueries_373L": (q30 + r.poisson(5, m)).astype(float), "education_1103M": _hash_cat(r, m, 5, .2, "e"),
        "assignmentdate_238D": _dates(dec[cbm], np.where(r.random(m) < .03, -r.integers(1, 90, m), r.integers(0, 900, m))),
    }).to_parquet(out / "train_static_cb_0.parquet", index=False)

    ix = _child(r, ids, 1, 0.0)                                       # person_1：0 号为申请人本人
    g = _group1(ix)
    me = g == 0
    k = len(ix)
    pd.DataFrame({
        "case_id": ids[ix], "num_group1": g,
        "birth_259D": np.where(me, _dates(dec[ix], r.integers(21 * 365, 65 * 365, k)), None),
        "empl_employedfrom_271D": np.where(me & (r.random(k) < .8), _dates(dec[ix], np.round(np.exp(6.5 - .3 * risk[ix] + r.normal(0, .8, k)))), None),
        "mainoccupationinc_384A": np.where(me, np.exp(r.normal(10.6, .5, k) - .1 * risk[ix]), np.nan),
        "incometype_1044T": np.where(me, r.choice(["EMPLOYED", "RETIRED_PENSIONER", "SELFEMPLOYED"], k, p=[.8, .15, .05]), None),
        "education_927M": np.where(me, _hash_cat(r, k, 5, .1, "d"), None),
        "familystate_447L": np.where(me, r.choice(["MARRIED", "SINGLE", "DIVORCED"], k), None),
        "sex_738L": np.where(me, r.choice(["F", "M"], k), None),
    }).to_parquet(out / "train_person_1.parquet", index=False)
    ix2 = _child(r, ids, .5, .7)
    pd.DataFrame({"case_id": ids[ix2], "num_group1": _group1(ix2), "num_group2": 0,
                  "addres_district_368M": _hash_cat(r, len(ix2), 40, .3, "p"),
                  "conts_role_79M": _hash_cat(r, len(ix2), 4, .2, "r"),
                  "empls_employedfrom_796D": _dates(dec[ix2], r.integers(100, 4000, len(ix2)))}
                 ).to_parquet(out / "train_person_2.parquet", index=False)

    ix = _child(r, ids, 3, .1)                                        # applprev_1：历史申请
    k, rk = len(ix), risk[ix]
    refused = r.random(k) < np.clip(.15 + .08 * rk, .01, .9)
    amt = np.exp(r.normal(10.3, .8, k))
    ap = pd.DataFrame({
        "case_id": ids[ix], "num_group1": _group1(ix),
        # 约 2% 的历史申请创建于审批日之后（审批时不可见，可用性规则应剔除）
        "creationdate_885D": _dates(dec[ix], np.where(r.random(k) < .02, -r.integers(1, 15, k), r.integers(1, 2500, k))),
        "dateactivated_425D": np.where(refused, None, _dates(dec[ix], np.where(r.random(k) < .03, -r.integers(1, 30, k), r.integers(1, 2300, k)))),
        "approvaldate_319D": np.where(refused, None, _dates(dec[ix], np.where(r.random(k) < .02, -r.integers(1, 60, k), r.integers(1, 2400, k)))),
        "credamount_590A": np.where(r.random(k) < .05, np.nan, amt), "annuity_853A": amt * r.uniform(.03, .1, k),   # 少量金额缺失（含最近一笔）
        "actualdpd_943P": np.where(r.random(k) < np.clip(.1 + .05 * rk, 0, 1), r.integers(1, 60, k), 0).astype(float),
        "maxdpdtolerance_577P": np.where(r.random(k) < .5, np.nan, r.integers(0, 30, k)),
        "outstandingdebt_522A": np.where(r.random(k) < .5, np.nan, amt * r.uniform(0, .8, k)),
        "status_219L": np.where(refused, "D", r.choice(["A", "K", "T"], k, p=[.5, .3, .2])),
        "rejectreason_755M": np.where(refused, _hash_cat(r, k, 6, 0, "j"), MASK),
        "cancelreason_3545846M": _hash_cat(r, k, 8, .7, "n"), "isbidproduct_1095L": r.random(k) < .2,
        # 客户拒绝原因：拒绝记录有值，另有少量非拒绝记录有值（其中包括审批日晚于本次审批的“结果晚到”记录，可用性规则应遮罩）
        "rejectreasonclient_4145042M": np.where(refused | (r.random(k) < .1), _hash_cat(r, k, 5, 0, "rc"), MASK),
    })
    _write(ap, out, "train_applprev_1", parts=2)
    ix2 = _child(r, np.arange(k), .6, .5)
    pd.DataFrame({"case_id": ap["case_id"].to_numpy()[ix2], "num_group1": ap["num_group1"].to_numpy()[ix2],
                  "num_group2": _group1(ix2), "cacccardblochreas_147M": _hash_cat(r, len(ix2), 5, .8, "b"),
                  "conts_type_509L": r.choice(["PHONE", "EMAIL", "HOME"], len(ix2)),
                  "credacc_cards_status_52L": r.choice(["ACTIVE", "BLOCKED", None], len(ix2))}
                 ).to_parquet(out / "train_applprev_2.parquet", index=False)

    ix = _child(r, ids, 4, .12)                                       # credit_bureau_a_1
    k, rk = len(ix), risk[ix]
    act = r.random(k) < .45
    start = r.integers(30, 3000, k)
    lim = np.exp(r.normal(11, 1, k))
    cba = pd.DataFrame({
        "case_id": ids[ix], "num_group1": _group1(ix),
        "dpdmax_139P": np.where(act, np.where(r.random(k) < np.clip(.08 + .06 * rk, 0, 1), r.integers(1, 90, k), 0), np.nan),
        "dpdmax_757P": np.where(~act, np.where(r.random(k) < np.clip(.1 + .05 * rk, 0, 1), r.integers(1, 60, k), 0), np.nan),
        "credlmt_935A": np.where(act, lim, np.nan), "credlmt_230A": np.where(~act, lim, np.nan),
        "outstandingamount_362A": np.where(act, lim * np.clip(.4 + .15 * rk + r.normal(0, .2, k), 0, 1.2), np.nan),
        "overdueamount_31A": np.where(act & (r.random(k) < .05), lim * .05, np.where(act, 0., np.nan)),
        "dateofcredstart_739D": np.where(act, _dates(dec[ix], start), None),
        "dateofcredend_289D": np.where(act, _dates(dec[ix], start - r.integers(200, 2500, k)), None),   # 合同计划到期，可能晚于审批日
        "dateofcredstart_181D": np.where(~act, _dates(dec[ix], start + 400), None),
        "contractst_964M": _hash_cat(r, k, 6, .1, "s"),
        "numberofoverdueinstls_725L": np.where(act, r.poisson(np.exp(-1 + .5 * rk)), np.nan),
    })
    _write(cba, out, "train_credit_bureau_a_1", parts=2)
    ix2 = _child(r, np.arange(k), 4, .3)                             # credit_bureau_a_2：还款子记录（在贷 / 结清两组，年 + 月）
    k2 = len(ix2)
    dyear = pd.DatetimeIndex(pd.to_datetime(dec[ix[ix2]])).year.to_numpy()
    is_act = act[ix2]
    pyear = (dyear - r.integers(0, 4, k2) + (r.random(k2) < .05)).astype(float)   # 约 5% 记录的还款年份晚于审批年
    pmon = r.integers(1, 13, k2).astype(float)
    # 与真实数据相同的共现结构：在贷组 = 年 1139T + 月 158T + 1073P / 1140A；结清组 = 年 507T + 月 706T + 303P / 1152A；
    # 约 20% 的行两组同时出现，两个月份列取值相同、年份不同
    both = r.random(k2) < .2
    act_row, cls_row = is_act | both, ~is_act | both
    cyear = np.where(both, pyear - r.integers(1, 5, k2), pyear)
    dpd = np.where(r.random(k2) < np.clip(.05 + .04 * rk[ix2], 0, 1), r.integers(1, 60, k2), 0).astype(float)
    pd.DataFrame({"case_id": cba["case_id"].to_numpy()[ix2], "num_group1": cba["num_group1"].to_numpy()[ix2],
                  "num_group2": _group1(ix2),
                  "pmts_year_1139T": np.where(act_row, pyear, np.nan), "pmts_month_158T": np.where(act_row, pmon, np.nan),
                  "pmts_dpd_1073P": np.where(act_row, dpd, np.nan),
                  "pmts_overdue_1140A": np.where(act_row & (r.random(k2) < .05), r.exponential(500, k2), np.where(act_row, 0., np.nan)),
                  "pmts_year_507T": np.where(cls_row, cyear, np.nan), "pmts_month_706T": np.where(cls_row, pmon, np.nan),
                  "pmts_dpd_303P": np.where(cls_row, dpd, np.nan),
                  "pmts_overdue_1152A": np.where(cls_row & (r.random(k2) < .05), r.exponential(500, k2), np.where(cls_row, 0., np.nan)),
                  "collater_typofvalofguarant_298M": _hash_cat(r, k2, 4, .9, "g")}
                 ).to_parquet(out / "train_credit_bureau_a_2_0.parquet", index=False)

    ix = _child(r, ids, 1, .85)                                       # credit_bureau_b_1 / b_2
    k = len(ix)
    cbb = pd.DataFrame({"case_id": ids[ix], "num_group1": _group1(ix),
                        "dpdmax_851P": np.where(r.random(k) < np.clip(.1 + .05 * risk[ix], 0, 1), r.integers(1, 60, k), 0).astype(float),
                        "amount_1115A": np.exp(r.normal(10, 1, k)), "credlmt_1052A": np.exp(r.normal(10.5, 1, k)),
                        "contractdate_551D": _dates(dec[ix], r.integers(30, 2000, k))})
    cbb.to_parquet(out / "train_credit_bureau_b_1.parquet", index=False)
    ix2 = _child(r, np.arange(k), 3, .2)
    pd.DataFrame({"case_id": cbb["case_id"].to_numpy()[ix2], "num_group1": cbb["num_group1"].to_numpy()[ix2],
                  "num_group2": _group1(ix2), "pmts_dpdvalue_108P": r.poisson(.3, len(ix2)).astype(float),
                  "pmts_pmtsoverdue_635A": r.exponential(100, len(ix2)),
                  "pmts_date_1107D": _dates(dec[ix[ix2]], np.where(r.random(len(ix2)) < .02, -r.integers(1, 14, len(ix2)), r.integers(1, 800, len(ix2))))}
                 ).to_parquet(out / "train_credit_bureau_b_2.parquet", index=False)

    for name, amt_col, date_col, cat_col, p_none in (("train_tax_registry_a_1", "amount_4527230A", "recorddate_4527225D", "name_4527232M", .7),
                                                    ("train_tax_registry_b_1", "amount_4917619A", "deductiondate_4917603D", None, .8),
                                                    ("train_tax_registry_c_1", "pmtamount_36A", "processingdate_168D", "employername_160M", .6)):
        ix = _child(r, ids, 6, p_none)
        k = len(ix)
        t = pd.DataFrame({"case_id": ids[ix], "num_group1": _group1(ix),
                          amt_col: np.exp(r.normal(8.5, .6, k) - .1 * risk[ix]), date_col: _dates(dec[ix], r.integers(1, 365, k))})
        if cat_col:
            t[cat_col] = _hash_cat(r, k, 30, .1, "t")
        t.to_parquet(out / f"{name}.parquet", index=False)

    for name, cols in (("train_debitcard_1", {"last180dayaveragebalance_704A": 8.5, "openingdate_857D": None}),
                       ("train_deposit_1", {"amount_416A": 9.0, "openingdate_313D": None}),
                       ("train_other_1", {"amtdebitincoming_4809443A": 9.5, "amtdepositbalance_4809441A": 8.0})):
        ix = _child(r, ids, .3, .9)
        k = len(ix)
        t = pd.DataFrame({"case_id": ids[ix], "num_group1": _group1(ix)})
        for c, mu in cols.items():
            t[c] = _dates(dec[ix], r.integers(30, 3000, k)) if mu is None else np.exp(r.normal(mu, 1, k))
        t.to_parquet(out / f"{name}.parquet", index=False)


def _ieee(out: Path, n: int, seed: int) -> None:
    r = np.random.default_rng(seed)
    risk = r.normal(size=n)
    tx = pd.DataFrame({
        "TransactionID": np.arange(2987000, 2987000 + n),
        "isFraud": (r.random(n) < 1 / (1 + np.exp(3.2 - risk))).astype(int),
        "TransactionDT": np.sort(r.integers(86400, 15811131, n)),
        "TransactionAmt": np.exp(r.normal(4.2, 1, n)).round(2), "ProductCD": r.choice(list("WCRHS"), n),
        "card4": r.choice(["visa", "mastercard"], n), "C1": r.poisson(np.exp(.3 * risk)), "D1": r.exponential(90, n)})
    tx.to_csv(out / "train_transaction.csv", index=False)
    s = r.random(n) < .25
    pd.DataFrame({"TransactionID": tx["TransactionID"][s], "id_01": (-5 * np.exp(.3 * risk[s])).round(1),
                  "DeviceType": r.choice(["mobile", "desktop"], s.sum())}).to_csv(out / "train_identity.csv", index=False)


def generate(dataset: str, out: Path, n: int = 40000, seed: int = 42) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (_home_credit_2024 if dataset == "home_credit_2024" else _ieee)(out, n, seed)
    (out / "SYNTHETIC_DO_NOT_REPORT.txt").write_text("合成夹具：随机生成，禁止写入正式报告。\n", encoding="utf-8")


if __name__ == "__main__":
    import sys
    generate(sys.argv[1], Path(sys.argv[2]))
