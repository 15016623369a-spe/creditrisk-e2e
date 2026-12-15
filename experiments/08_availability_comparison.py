"""阶段8：审批时可用性规则对照（old / applprev_rows / full / conservative 四个级别）。

固定算法参数、随机种子与 Depth=2 取舍，只改变数据可用性规则：每个级别重新构建特征表（同一 engineer()），
训练 V1 评分卡、V2（LightGBM 默认参数）与 V3（LightGBM，冻结 04 的调参结果，按同一 gain 规则筛特征，不重跑 Optuna）。
产物：availability_audit.csv（逐表逐级别的行/字段处理计数）、feature_delta_by_split.csv（相对 old 级别的特征变化）、
retrain_comparison.csv（各级别 × 模型的 Valid/OOT 指标与 80% 固定配额违约数）、availability_comparison.json（汇总与诊断）。
修正后指标下降也如实保留。
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import numpy as np
import pandas as pd

from src.data.availability import load_rules
from src.data.dataset import assert_fresh, model_data_from
from src.features.duckdb_feature_engine import PAD, ROOT, TABLES, _requires, connect
from src.features.pipeline import engineer
from src.metrics.risk_metrics import evaluate_splits
from src.models.gbdt_trainer import fit_lgb_on, select_by_gain
from src.models.scorecard_lr import ScorecardModel
from src.policy.threshold_policy import approve_top
from src.utils.config import RunContext, context_from_cli
from src.utils.reproducibility import load_json, track_stage


def post_decision_payment_diagnostic(ctx: RunContext, sp: pd.DataFrame) -> dict:
    """诊断：征信 A 在贷合同还款记录中，还款年月晚于审批所在月的记录（规则 full 会剔除/遮罩它们）——
    各切分中含此类记录的申请占比，以及其中逾期天数 > 0 的申请的违约率。只读原始数据，不参与建模。"""
    files = sorted(ctx.raw_dir.glob(TABLES["credit_bureau_a_2"][0]))
    if not files:
        return {"skipped": "无 credit_bureau_a_2"}
    sc = ctx.schema
    con = duckdb.connect()
    con.execute(f"SET threads={int(ctx.cfg['runtime']['sql_threads'])}")
    con.execute(f"SET memory_limit='{ctx.cfg['runtime']['sql_memory_limit']}'")
    con.execute(f"SET temp_directory='{ctx.processed / 'duckdb_tmp'}'")
    con.register("k_df", sp[[sc["id"], sc["date"], sc["target"], "split"]].rename(columns={sc["id"]: "case_id", sc["date"]: "d", sc["target"]: "y"}))
    con.execute("CREATE TABLE k AS SELECT case_id, CAST(d AS DATE) AS d, y, split FROM k_df")
    lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
    g = next(x for x in load_rules()["tables"]["credit_bureau_a_2"]["period_groups"] if x["name"] == "active")   # 与模型同一份规则
    yc, mc, dc = g["year"], g["month"], next(f for f in g["fields"] if f.endswith("P"))
    need = {yc, mc, dc}
    have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({lst}, union_by_name = true)").fetchall()}
    if need - have:
        con.close()
        return {"skipped": f"credit_bureau_a_2 缺少字段 {sorted(need - have)}"}
    con.execute(f"""CREATE TABLE f AS SELECT case_id, count(*) AS n_future, count(dpd) AS n_future_dpd, max(dpd) AS max_future_dpd
        FROM (SELECT a.case_id, a.{dc} AS dpd,
                     TRY_CAST(a.{yc} AS INTEGER) * 12 + TRY_CAST(a.{mc} AS INTEGER) AS p,
                     year(k.d) * 12 + month(k.d) AS dm
              FROM read_parquet({lst}, union_by_name = true) a JOIN k USING (case_id)
              WHERE a.{yc} IS NOT NULL AND a.{mc} IS NOT NULL) WHERE p > dm GROUP BY case_id""")
    by_split = con.execute("""SELECT split, count(*) AS n, avg(CAST(coalesce(n_future_dpd, 0) > 0 AS DOUBLE)) AS share_with_future_dpd_obs,
        avg(CAST(coalesce(max_future_dpd, 0) > 0 AS DOUBLE)) AS share_with_future_dpd_positive FROM k LEFT JOIN f USING (case_id)
        GROUP BY split""").df().set_index("split").to_dict("index")
    rate = con.execute("""SELECT avg(y) AS all_cases, avg(y) FILTER (WHERE max_future_dpd > 0) AS future_dpd_positive,
        avg(y) FILTER (WHERE coalesce(max_future_dpd, 0) = 0) AS others, count(*) FILTER (WHERE max_future_dpd > 0) AS n_future_dpd_positive
        FROM k LEFT JOIN f USING (case_id)""").df().iloc[0].to_dict()
    con.close()
    return {"table": "credit_bureau_a_2（在贷合同还款期）", "columns": {"year": yc, "month": mc, "dpd": dc}, "by_split": by_split, "default_rate": rate,
            "note": "还款年月晚于审批所在月；原因可能是征信快照晚于审批或字段含义不同，现有证据无法确定，按审批时不可见处理"}


def invariant_columns(ctx: RunContext, sp: pd.DataFrame, rules: dict) -> set[str]:
    """只读取未登记任何可用性规则的表的 SQL 文件所产出的列。各级别只差可用性规则，这些列必须与 old 级别逐值相同；
    不同则说明这次构建结果不可信（例如数据库引擎的偶发错误），应中止而不是写出产物。只绑定查询、不执行。"""
    touched = set(rules.get("tables") or {})
    con, found = connect(ctx.raw_dir, sp[[ctx.schema["id"], "date_decision"]].rename(columns={ctx.schema["id"]: "case_id"}).head(1000),
                         ctx.cfg, ctx.processed / "duckdb_tmp", availability_level="old")
    cols: set[str] = set()
    for f in sorted((ROOT / "sql").glob("0[1-9]_*.sql")):
        sql = f.read_text(encoding="utf-8")
        req = _requires(sql)
        if not req or set(req) & touched or any(t not in found for t in req):
            continue
        cols |= {r[0] for r in con.execute("DESCRIBE " + sql.strip().rstrip(";")).fetchall() if PAD not in r[0]} - {"case_id"}
    con.close()
    return cols


def main() -> None:
    ctx = context_from_cli("08 availability comparison")
    if ctx.dataset != "home_credit_2024":
        print("08 只适用于 home_credit_2024，跳过")
        return
    rules = load_rules()
    with track_stage("08_availability_comparison", ctx.run_meta):
        assert_fresh(ctx.artifacts / "gbdt_metrics.json", ctx.processed / "features.parquet")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        depth2, best = bool(s4["depth2_decision"]["used"]), s4["tuning"]["best_params"]
        sp = pd.read_parquet(ctx.processed / "split.parquet")
        rounds, stab, sid = ctx.mcfg["num_boost_round"], ctx.cfg["stability"], ctx.schema["id"]
        work = ctx.processed / "availability"
        work.mkdir(parents=True, exist_ok=True)
        audit_rows, result_rows, delta_rows, n_feat = [], [], [], {}
        inv = invariant_columns(ctx, sp, rules)
        for level in rules["levels"]:
            t0 = time.perf_counter()
            out, groups, info = engineer(ctx, sp, ctx.cfg, level)
            audit_rows += info["availability"]["tables"]
            n_feat[level] = {k: len(v) for k, v in groups.items()}
            if level == "old":
                out.to_parquet(work / "features_old.parquet", index=False)
                old_cols = set(out.columns)
            else:                                                          # 与 old 级别逐列比较（按 ID 对齐，缺失视为相等）
                ref_ids = pd.read_parquet(work / "features_old.parquet", columns=[sid])[sid]
                broken: list[str] = []
                if not (ref_ids.to_numpy() == out[sid].to_numpy()).all():
                    raise ValueError("各级别特征表行次序不一致")
                for c in (c for c in out.columns if c in old_cols and c != sid):
                    a, b = pd.read_parquet(work / "features_old.parquet", columns=[c])[c], out[c]
                    same = (a.astype(object) == b.astype(object)) | (a.isna() & b.isna())
                    if c in inv and not bool(same.all()):
                        broken.append(c)
                    for s in ("train", "valid", "oot"):
                        m = (sp["split"] == s).to_numpy()
                        ch = float((~same[m]).mean())
                        if ch > 0:
                            delta_rows.append({"level": level, "feature": c, "split": s, "share_changed": ch,
                                               "missing_old": float(a[m].isna().mean()), "missing_new": float(b[m].isna().mean())})
                if broken:
                    raise RuntimeError(f"{level} 级别中不受可用性规则影响的特征与 old 不一致：{broken[:5]}（共 {len(broken)} 个）；"
                                       "本次特征构建结果不可信，未写出任何产物，请重跑 08")
            d = model_data_from(out, groups, sp, ctx)
            del out
            gb = d.full + (d.groups["depth2"] if depth2 else [])
            m1 = ScorecardModel(ctx.cfg, ctx.cfg["seed"]).fit(d.part("train"), d.part("train")["y"], d.full)
            p = {"V1": m1.predict_proba(d.df)}
            p["V2"], f2 = fit_lgb_on(d.df, gb, d.df["split"], ctx.cfg, rounds)
            kept = select_by_gain(f2, ctx.cfg["gbdt"]["gain_keep"])
            p["V3"], _ = fit_lgb_on(d.df, kept, d.df["split"], ctx.cfg, rounds, best)
            nf = {"V1": len(m1.features), "V2": len(gb), "V3": len(kept)}
            o = d.mask("oot")
            yo = d.df["y"].to_numpy()[o]
            # 各级别 OOT 预测只存本地（data/processed，不入库），供 09 做同一批申请上的配对区间
            pd.DataFrame({"id": d.df[sid].to_numpy()[o], "week": d.df["week"].to_numpy()[o], "y": yo,
                          **{k: np.asarray(pr)[o] for k, pr in p.items()}}).to_parquet(work / f"preds_oot_{level}.parquet", index=False)
            for k, pr in p.items():
                ev = evaluate_splits(d.df["y"], pr, d.df["split"], d.df["week"], stab)
                a80 = approve_top(np.asarray(pr)[o], 0.80)
                result_rows.append({"level": level, "model": k, "n_features": nf[k], "valid_auc": ev["valid"]["auc"],
                                    "oot_auc": ev["oot"]["auc"], "oot_ks": ev["oot"]["ks"], "oot_stability": ev["oot"]["stability"]["stability_score"],
                                    "oot_slope_a": ev["oot"]["stability"]["slope_a"], "oot_psi_vs_train": ev["oot"]["psi_vs_train"],
                                    "oot_quota80_approved": int(a80.sum()), "oot_quota80_bads": int(yo[a80].sum())})
            print(level, {k: round(r["oot_auc"], 4) for k, r in ((r["model"], r) for r in result_rows if r["level"] == level)},
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            del d, p
            gc.collect()
        pd.DataFrame(audit_rows).to_csv(ctx.artifacts / "availability_audit.csv", index=False)
        pd.DataFrame(delta_rows).to_csv(ctx.artifacts / "feature_delta_by_split.csv", index=False)
        res = pd.DataFrame(result_rows)
        res.to_csv(ctx.artifacts / "retrain_comparison.csv", index=False)
        dl = pd.DataFrame(delta_rows)
        top = (dl[dl["split"] == "oot"].sort_values("share_changed", ascending=False).groupby("level").head(10).to_dict("records")
               if len(dl) else [])
        ctx.save({"levels": rules["levels"], "main_level": rules["level"], "frozen": {"depth2_used": depth2, "v3_params": best,
                  "seed": ctx.cfg["seed"], "note": "算法参数、种子与 Depth=2 取舍固定，各级别只差数据可用性规则；V3 按同一 gain 规则重选特征"},
                  "n_features": n_feat, "results": result_rows, "audit": audit_rows,
                  "n_features_changed_vs_old": {lv: int(dl.loc[dl["level"] == lv, "feature"].nunique()) if len(dl) else 0 for lv in rules["levels"][1:]},
                  "top_changed_oot": top, "unverified": rules.get("unverified") or {},
                  "post_decision_payments": post_decision_payment_diagnostic(ctx, sp),
                  "old_level_note": "old 级别使用与其他级别相同的聚合实现（状态比例的分母修正与“最近一次”稳定排序），只差时间可用性规则；"
                                    "因此与历史提交 ba6b117 的数字不完全相同，历史数字见 reports/history/"}, "availability_comparison.json")
    print(res.pivot(index="level", columns="model", values="oot_auc").round(4).to_string())


if __name__ == "__main__":
    main()
