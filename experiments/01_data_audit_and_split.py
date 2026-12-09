"""阶段1：跨周违约率审计、多层表覆盖率、异常未来日期统计、按 WEEK_NUM 切分落盘。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.leakage_guard import assert_no_overlap, assert_time_order
from src.data.loader import load_base
from src.data.splitter import ratio_week_bounds, week_split
from src.features.duckdb_feature_engine import audit_future_dates, connect, table_coverage
from src.utils.config import context_from_cli
from src.utils.plotting import plot_weekly_bad_rate
from src.utils.reproducibility import track_stage


def main() -> None:
    ctx = context_from_cli("01 data audit & split")
    sc, sp = ctx.schema, ctx.cfg["split"]
    with track_stage("01_data_audit_and_split", ctx.run_meta) as info:
        base = load_base(ctx)
        if ctx.dataset == "home_credit_2024":
            tmax, vmax = sp["train_max_week"], sp["valid_max_week"]
        else:
            tmax, vmax = ratio_week_bounds(base[sc["week"]], sp["ieee_ratio"]["train"], sp["ieee_ratio"]["valid"])
        split = week_split(base[sc["week"]], tmax, vmax)
        overlap = assert_no_overlap(base[sc["id"]], split)
        ranges = assert_time_order(base[sc["week"]], split)

        future, coverage = {}, {}
        if ctx.dataset == "home_credit_2024":
            con, found = connect(ctx.raw_dir, base, ctx.cfg, ctx.processed / "duckdb_tmp")
            future, coverage = audit_future_dates(con, found, ctx.cfg["leakage"]["sentinel_future_years"]), table_coverage(con, found)
            con.close()
        weekly = base.groupby(sc["week"]).agg(n=(sc["target"], "size"), bad_rate=(sc["target"], "mean")).reset_index()
        weekly["split"] = week_split(weekly[sc["week"]], tmax, vmax)
        weekly.to_csv(ctx.artifacts / "weekly_bad_rate.csv", index=False)
        plot_weekly_bad_rate(weekly, sc["week"], ctx.artifacts / "weekly_bad_rate.png")

        keep = [c for c in (sc["id"], sc["week"], sc["target"], sc.get("date")) if c]
        pd.concat([base[keep], split], axis=1).to_parquet(ctx.processed / "split.parquet", index=False)
        info.update(n_rows=len(base), n_weeks=int(base[sc["week"]].nunique()))
        y = base[sc["target"]]
        ctx.save({
            "split_protocol": {"type": "WEEK_NUM 严格升序（真时间 OOT）", "train_max_week": tmax, "valid_max_week": vmax,
                               "week_ranges": ranges, "index_overlap": overlap},
            "sample": {"mode": ctx.mode, "rows": len(base), "weeks": int(base[sc["week"]].nunique()),
                       "sampling": "按 (WEEK_NUM, target) 联合分层等比例抽样" if ctx.mcfg["n_rows"] else "全量"},
            "base": {"bad_rate": y.mean(), "duplicate_ids": int(base[sc["id"]].duplicated().sum()),
                     "weekly_bad_rate_min": weekly["bad_rate"].min(), "weekly_bad_rate_max": weekly["bad_rate"].max()},
            "splits": {s: {"n": int((split == s).sum()), "bad_rate": y[split == s].mean(), "weeks": ranges[s]}
                       for s in ("train", "valid", "oot")},
            "table_coverage": coverage,
            "future_date_audit": future,
            "future_date_total_nulled": sum(v["future_values_nulled"] for v in future.values()),
            "future_date_whitelist": {
                "policy": "非白名单 D 列晚于 date_decision 一律置空；白名单列为审批时已知的合同计划到期日，保留为带符号天数"
                          f"（负值 = 距计划到期剩余天数），晚于 date_decision 超过 {ctx.cfg['leakage']['sentinel_future_years']} 年的哨兵占位值置空",
                "approved_by": "用户确认（对 AGENTS.md 2.2 未来日期拦截规则的显式例外）",
                "sentinel_future_years": ctx.cfg["leakage"]["sentinel_future_years"],
                "columns": ctx.cfg["leakage"].get("future_date_whitelist") or {},
                "future_values_kept": sum(v["whitelist_future_kept"] for v in future.values()),
            },
            "sentinel_values_total": sum(v["sentinel_values"] for v in future.values()),
        }, "data_audit.json")
    print(split.value_counts().to_dict(), {k: v["future_values_nulled"] for k, v in future.items() if v["future_values_nulled"]})


if __name__ == "__main__":
    main()
