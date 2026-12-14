"""阶段5：消融对照（A 日期/WOE 穿越危害、B 随机 vs 真时间 OOT、C V0→V4 阶梯、D 漂移治理：一刀切 / D1 CSI×SHAP 分级 / D2 时间衰减、
E 受保护属性合规与公平性治理）与跨周期数据形态审计。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.dataset import ModelData, assert_fresh, load_model_data
from src.data import references as refs
from src.data.leakage_guard import derived_features
from src.data.loader import load_audit_group
from src.data.splitter import stratified_random_split
from src.features.binning_woe import WOEBinner
from src.features.duckdb_feature_engine import TABLES
from src.metrics.risk_metrics import compute_csi, compute_psi, evaluate_splits, psi_by_group, univariate_proxy_auc
from src.models.explain import tree_contributions
from src.models.gbdt_trainer import CategoryEncoder, Fitted, fit_lgb_on
from src.policy.threshold_policy import approval_parity, approve_top
from src.utils.config import RunContext, context_from_cli
from src.utils.plotting import C1, C2, C3, plot_hbar, save
from src.utils.reproducibility import load_json, track_stage

KEYS = ("auc", "ks")


def summarize(ev: dict[str, Any]) -> dict[str, Any]:
    """抽取对照所需的统一指标：OOT AUC / KS / Gini Stability / slope / 模型分 PSI。"""
    out = {}
    for s in ("valid", "oot"):
        st = ev[s]["stability"]
        out[s] = {"auc": ev[s]["auc"], "ks": ev[s]["ks"], "stability": st["stability_score"], "slope_a": st["slope_a"],
                  "mean_gini": st["mean_gini"], "residual_std": st["residual_std"], "psi_vs_train": ev[s]["psi_vs_train"]}
    return out


def delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {s: {k: b[s][k] - a[s][k] for k in a[s]} for s in ("valid", "oot")}


# ---------- 对照 A：日期 / WOE 穿越危害（独立沙盒，不写入主流程产物） ----------
def ablation_a(ctx: RunContext, d: ModelData, feats: list[str], right: dict[str, Any], rounds: int) -> dict[str, Any]:
    stab, df = ctx.cfg["stability"], d.df
    leak = df[feats + ["y", "week", "split"]].copy()
    raw_cols = ["RAW_WEEK_NUM"]
    leak["RAW_WEEK_NUM"] = df["week"].astype("float32")
    date_col = ctx.schema.get("date")
    if date_col and date_col in df.columns:
        epoch = (pd.to_datetime(df[date_col]) - pd.Timestamp("1970-01-01")).dt.days.astype("float32")
        leak["RAW_date_decision"] = epoch
        raw_cols.append("RAW_date_decision")
        for c in [c for c in d.static if c.endswith("_DAYS")]:
            leak[f"RAW_{c}"] = epoch - df[c].astype("float32")            # 还原为绝对日历日（epoch 天数）
            raw_cols.append(f"RAW_{c}")
    p_raw, _ = fit_lgb_on(leak, feats + raw_cols, leak["split"], ctx.cfg, rounds)
    raw = summarize(evaluate_splits(df["y"], p_raw, df["split"], df["week"], stab))

    n = min(len(df), ctx.mcfg["leakage_rows"])
    sub = df.sample(n, random_state=ctx.cfg["seed"]) if n < len(df) else df
    woe = {}
    for arm, fit_rows in (("woe_fit_all_rows", np.ones(len(sub), dtype=bool)), ("woe_fit_train_only", (sub["split"] == "train").to_numpy())):
        b = WOEBinner(**ctx.cfg["binning"], seed=ctx.cfg["seed"], n_jobs=ctx.cfg["runtime"]["model_threads"])
        b.fit(sub[fit_rows], sub.loc[fit_rows, "y"], d.full)
        iv = b.iv_table()
        sel = iv.loc[iv["iv"] >= ctx.cfg["scorecard"]["iv_min"], "feature"].head(60).tolist()
        w = b.transform(sub, sel)
        tr = (sub["split"] == "train").to_numpy()
        p = LogisticRegression(C=0.1, max_iter=2000).fit(w[tr], sub.loc[tr, "y"]).predict_proba(w)[:, 1]
        woe[arm] = summarize(evaluate_splits(sub["y"], p, sub["split"], sub["week"], stab)) | {"n_selected": len(sel)}
    print("A raw-date OOT", round(raw["oot"]["auc"], 4), "vs", round(right["oot"]["auc"], 4), flush=True)
    return {"raw_calendar_dates": {"wrong": raw, "right": right, "inflation": delta(right, raw), "raw_columns_added": raw_cols,
                                   "note": "错误做法：额外加入 WEEK_NUM、审批日与静态表日期的绝对日历值（epoch 天数）"},
            "woe_fit_on_all_rows": {"wrong": woe["woe_fit_all_rows"], "right": woe["woe_fit_train_only"],
                                    "inflation": delta(woe["woe_fit_train_only"], woe["woe_fit_all_rows"]), "rows": n,
                                    "note": "错误做法：分箱/WOE/IV 筛选在 Train+Valid+OOT 全部行上拟合；LR 均只在 Train 上训练"}}


# ---------- 对照 B：随机分层切分 vs 真时间 OOT ----------
def ablation_b(ctx: RunContext, d: ModelData, feats: list[str], right_ev: dict[str, Any], rounds: int) -> dict[str, Any]:
    df, stab = d.df, ctx.cfg["stability"]
    rs = stratified_random_split(df["y"], {"train": 0.70, "valid": 0.15}, ctx.cfg["seed"])
    p, _ = fit_lgb_on(df, feats, rs, ctx.cfg, rounds)
    rnd = summarize(evaluate_splits(df["y"], p, rs, df["week"], stab))
    tim = summarize(right_ev)
    print("B random holdout AUC", round(rnd["oot"]["auc"], 4), "time OOT AUC", round(tim["oot"]["auc"], 4), flush=True)
    return {"stratified_random": rnd, "week_num_oot": tim, "random_minus_time": delta(tim, rnd),
            "note": "随机切分的“OOT”为随机 15% 留出集（横跨全部周次）；差值为正即随机切分高估了上线表现"}


# ---------- 对照 C：V0–V4 演进阶梯（汇总 03/04 落盘指标） ----------
def ablation_c(ctx: RunContext) -> dict[str, Any]:
    s3, s4 = (load_json(ctx.artifacts / f) for f in ("scorecard_metrics.json", "gbdt_metrics.json"))
    rows = []
    for v, m in {**{k: s3[k] for k in ("V0", "V1")}, **s4["models"]}.items():
        r = {"version": v, "model": m["model"], "n_input_features": m["n_input_features"], "train_seconds": m["train_seconds"]}
        for s in ("train", "valid", "oot"):
            r |= {f"{s}_{k}": m[s][k] for k in ("auc", "ks", "lift_top10")}
        for s in ("valid", "oot"):
            st = m[s]["stability"]
            r |= {f"{s}_stability": st["stability_score"], f"{s}_slope_a": st["slope_a"], f"{s}_psi_vs_train": m[s]["psi_vs_train"]}
        rows.append(r)
    pd.DataFrame(rows).to_csv(ctx.artifacts / "model_ladder.csv", index=False)
    return {"rows": rows, "champion": s4["champion"], "depth2_decision": s4["depth2_decision"], "rank_avg_gain": s4["rank_avg_gain"]}


# ---------- 对照 D：Train→Valid 漂移特征识别与剔除 ----------
def _pareto(rows: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """OOT 上（仅事后评估，不参与任何选择）：AUC 越高、Gini Stability 越高、模型分 PSI 越低越好；未被任何方案全面占优即为帕累托前沿。"""
    key = {k: (v["oot"]["auc"], v["oot"]["stability"], -v["oot"]["psi_vs_train"]) for k, v in rows.items()}
    return {k: not any(all(b >= a for a, b in zip(key[k], key[j])) and key[j] != key[k] for j in key if j != k) for k in key}


def ablation_d(ctx: RunContext, d: ModelData, feats: list[str], p0: np.ndarray, f0: Fitted, right: dict[str, Any],
               rounds: int) -> dict[str, Any]:
    ab, df, stab = ctx.cfg["ablation"], d.df, ctx.cfg["stability"]
    tr, va, oo = d.mask("train"), d.mask("valid"), d.mask("oot")
    csi = compute_csi(df[tr], df[va], feats)                                       # 只看 Train -> Valid
    vw = df.loc[va, "week"]
    big = [w for w, n in vw.value_counts().items() if n >= ab["weekly_psi_min_rows"]]     # 样本足够的 Valid 周
    vb = va & df["week"].isin(big).to_numpy()
    wk_psi = {}
    for c in feats:
        if not big:
            wk_psi[c] = np.nan
        elif pd.api.types.is_numeric_dtype(df[c]):
            wk_psi[c] = max(psi_by_group(df.loc[tr, c], df.loc[vb, c], df.loc[vb, "week"]).values())
        else:
            wk_psi[c] = max(compute_psi(df.loc[tr, c], df.loc[vb & (df["week"] == w).to_numpy(), c])[0] for w in big)
    csi["max_weekly_psi_valid"] = csi["feature"].map(wk_psi)
    csi["dropped"] = (csi["csi"] > ab["csi_threshold"]) | (csi["max_weekly_psi_valid"].fillna(0) > ab["weekly_psi_threshold"])
    csi.to_csv(ctx.artifacts / "drift_train_vs_valid.csv", index=False)
    drop = csi.loc[csi["dropped"], "feature"].tolist()
    mon = compute_csi(df[tr], df[oo], feats)                                       # 仅监控：Train -> OOT
    mon.to_csv(ctx.artifacts / "csi_train_vs_oot_monitor.csv", index=False)
    out = {"csi_threshold": ab["csi_threshold"], "weekly_psi_threshold": ab["weekly_psi_threshold"],
           "weekly_psi_weeks_used": len(big), "weekly_psi_min_rows": ab["weekly_psi_min_rows"], "n_dropped": len(drop),
           "dropped": drop, "top_drift_valid": csi.head(15).to_dict("records"),
           "oot_monitor": {"max_csi": mon["csi"].max(), "n_gt_threshold": int((mon["csi"] > ab["csi_threshold"]).sum()),
                           "top10": mon.head(10).to_dict("records"), "note": "仅监控，不参与任何特征决策"},
           "before": right, "after": None, "delta": None}
    p1 = p0
    if drop:
        p1, _ = fit_lgb_on(df, [c for c in feats if c not in drop], df["split"], ctx.cfg, rounds)
        out["after"] = summarize(evaluate_splits(df["y"], p1, df["split"], df["week"], stab))
        out["delta"] = delta(right, out["after"])
    top = csi.head(15)
    plot_hbar([f"{f}{' *' if x else ''}" for f, x in zip(top["feature"], top["dropped"])], top["csi"].tolist(),
              ctx.artifacts / "drift_csi_train_valid_top15.png", "Top 15 CSI, Train -> Valid (* = dropped)", "CSI", (0.1, 0.25))

    # ---- D1：CSI × SHAP 四象限分级治理（漂移只看 Train -> Valid，重要度只看 Valid，不看 OOT） ----
    rng = np.random.default_rng(ctx.cfg["seed"])
    vix = rng.choice(np.flatnonzero(va), min(ctx.mcfg["shap_rows"], int(va.sum())), replace=False)
    enc = CategoryEncoder(ctx.cfg["gbdt"]["max_cat_levels"]).fit(df[tr], feats)
    sv, _ = tree_contributions(f0, enc.transform(df.iloc[vix], feats))
    imp = pd.Series(np.abs(sv).mean(axis=0), index=f0.features).reindex(feats).fillna(0.0)
    rank = imp.rank(ascending=False, method="first")
    low = rank > len(feats) * (1 - ab["d1_low_importance_share"])
    drift = csi.set_index("feature")["dropped"].reindex(feats).fillna(False).astype(bool)
    sys_ts = set(derived_features(feats, ab["system_timestamp_columns"]))
    jump = {c: abs(float(df.loc[va, c].isna().mean()) - float(df.loc[tr, c].isna().mean())) > ctx.cfg["leakage"]["missing_rate_jump"]
            for c in feats}
    quad: dict[str, str] = {}
    for c in feats:
        if c in sys_ts:
            quad[c] = "system_timestamp"
        elif drift[c] and jump[c]:
            quad[c] = "drift_coverage_switch"
        elif drift[c] and low[c]:
            quad[c] = "drift_low_importance"
        elif drift[c]:
            quad[c] = "drift_high_importance_kept"
    drop1 = [c for c, q in quad.items() if q != "drift_high_importance_kept"]
    p_d1, _ = fit_lgb_on(df, [c for c in feats if c not in drop1], df["split"], ctx.cfg, rounds)
    pd.DataFrame([{"feature": c, "category": q, "valid_shap": float(imp[c]), "valid_shap_rank": int(rank[c]),
                   "csi_train_valid": float(csi.set_index("feature").loc[c, "csi"]), "dropped_in_d1": q != "drift_high_importance_kept"}
                  for c, q in quad.items()]).sort_values("valid_shap_rank").to_csv(ctx.artifacts / "drift_d1_quadrant.csv", index=False)

    # ---- D2：时间衰减样本加权（gamma 只按 Valid Gini Stability 择优） ----
    tmax, wk = ctx.cfg["split"]["train_max_week"], df["week"].to_numpy()
    cand, preds_d2 = {}, {}
    for g in ab["time_decay_gammas"]:
        w = np.exp(-g * (tmax - wk[tr]))
        preds_d2[g], _ = fit_lgb_on(df, feats, df["split"], ctx.cfg, rounds, weight=w)
        cand[g] = summarize(evaluate_splits(df["y"], preds_d2[g], df["split"], df["week"], stab))
    g_best = max(cand, key=lambda g: cand[g]["valid"]["stability"])

    schemes = {"baseline": {"label": "基准（全特征）", "n_features": len(feats), **right},
               "one_cut": {"label": "一刀切剔除", "n_features": len(feats) - len(drop), **(out["after"] or right)},
               "d1_tiered": {"label": "D1 分级治理（CSI × SHAP）", "n_features": len(feats) - len(drop1),
                             **summarize(evaluate_splits(df["y"], p_d1, df["split"], df["week"], stab))},
               "d2_time_decay": {"label": f"D2 时间衰减加权（gamma = {g_best}）", "n_features": len(feats), **cand[g_best]}}
    par = _pareto(schemes)
    for k in schemes:
        schemes[k]["pareto_oot"] = par[k]
    out["schemes"] = schemes
    out["d1"] = {"low_importance_share": ab["d1_low_importance_share"], "n_dropped": len(drop1),
                 "counts": {q: sum(1 for v in quad.values() if v == q) for q in
                            ("system_timestamp", "drift_coverage_switch", "drift_low_importance", "drift_high_importance_kept")},
                 "kept_high_importance": sorted((c for c, q in quad.items() if q == "drift_high_importance_kept"), key=lambda c: rank[c]),
                 "importance": f"基准模型在 Valid 随机 {len(vix):,} 行上的平均绝对 SHAP",
                 "rule": "剔除 = 系统时间戳字段 ∪（漂移 且 Train→Valid 缺失率突变）∪（漂移 且 低重要度）；漂移但高重要度的保留"}
    out["d2"] = {"gammas": ab["time_decay_gammas"], "selected_gamma": g_best, "selection": "Valid Gini Stability 最高",
                 "candidates": {str(g): {"valid_auc": v["valid"]["auc"], "valid_stability": v["valid"]["stability"]} for g, v in cand.items()},
                 "weight_formula": f"w = exp(-gamma × ({tmax} - WEEK_NUM))，只作用于 Train"}
    pd.DataFrame([{"scheme": k, "label": v["label"], "n_features": v["n_features"], "valid_auc": v["valid"]["auc"],
                   "valid_stability": v["valid"]["stability"], **{f"oot_{m}": v["oot"][m] for m in ("auc", "ks", "stability", "slope_a", "psi_vs_train")},
                   "pareto_oot": v["pareto_oot"]} for k, v in schemes.items()]).to_csv(ctx.artifacts / "drift_governance_comparison.csv", index=False)

    wo = df.loc[oo, "week"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    series = ((p0, C1, "baseline"), (p1, C2, f"one-cut removal ({len(drop)})"), (p_d1, C3, f"D1 tiered ({len(drop1)} removed)"),
              (preds_d2[g_best], "#8e6bd6", f"D2 time decay (gamma {g_best})"))
    for p, c, name in series:
        ps = psi_by_group(p[tr], p[oo], wo)
        axes[0].plot(list(ps), list(ps.values()), color=c, marker="o", markersize=3, label=name)
        st = evaluate_splits(df["y"], p, df["split"], df["week"], stab)["oot"]["stability"]
        axes[1].plot(list(st["weekly_gini"]), list(st["weekly_gini"].values()), color=c, marker="o", markersize=3,
                     label=f"{name}, stability {st['stability_score']:.4f}")
    axes[0].set(title="OOT weekly score PSI vs Train", xlabel="WEEK_NUM", ylabel="PSI")
    axes[1].set(title="OOT weekly Gini", xlabel="WEEK_NUM", ylabel="Gini")
    for a in axes:
        a.legend(loc="best", fontsize=7)
    save(fig, ctx.artifacts / "drift_removal_before_after.png")
    print("D dropped", len(drop), "delta OOT", None if out["delta"] is None else {k: round(v, 4) for k, v in out["delta"]["oot"].items()}, flush=True)
    print("D schemes", {k: (round(v["oot"]["auc"], 4), round(v["oot"]["stability"], 4), round(v["oot"]["psi_vs_train"], 4), v["pareto_oot"])
                        for k, v in schemes.items()}, "D1 dropped", len(drop1), "D2 gamma", g_best, flush=True)
    return out


# ---------- 对照 E：受保护属性合规与公平性治理（三档） ----------
E_MODELS = {"V1": "LR 评分卡 V1", "V4_xgb": "XGBoost，与 04 的 V4_xgb 同配置固定参数"}


def _tier_metrics(ev: dict[str, Any], n_features: int) -> dict[str, Any]:
    o = ev["oot"]
    return {"n_features": n_features, "oot_auc": o["auc"], "oot_ks": o["ks"], "oot_stability": o["stability"]["stability_score"],
            "oot_slope_a": o["stability"]["slope_a"], "oot_psi_vs_train": o["psi_vs_train"], "valid_auc": ev["valid"]["auc"]}


def ablation_e(ctx: RunContext, d: ModelData, s3: dict[str, Any], s4: dict[str, Any], rounds: int) -> dict[str, Any]:
    """合规四组对照（R0/R1/R2/R3，定义见 experiments/build_references.py）：R2 为主流程（03/04 结果），
    R0/R1/R3 由 build_references 在同一切分、可用性规则与训练函数下重建，经 load_reference 校验后读取——缺失或过期直接报错，
    不会沿用旧数字。公平性：OOT 固定通过率下按性别比较通过率与 Disparate Impact Ratio；性别列只在此处事后读取。"""
    cp, stab, sc = ctx.cfg["compliance"], ctx.cfg["stability"], ctx.schema
    if ctx.dataset != "home_credit_2024":
        return {"skipped": "仅适用于 home_credit_2024"}
    sp = pd.read_parquet(ctx.processed / "split.parquet")
    depth2 = bool(s4["depth2_decision"]["used"])
    ids = d.df[sc["id"]]
    for f in ("preds_scorecard.parquet", "preds_gbdt.parquet"):
        assert_fresh(ctx.processed / f, ctx.processed / "features.parquet")
    main = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")[["id", "V1"]].merge(
        pd.read_parquet(ctx.processed / "preds_gbdt.parquet")[["id", "V4_xgb"]], on="id", validate="one_to_one").set_index("id").reindex(ids)
    preds = {refs.MAIN: {k: main[k].to_numpy() for k in E_MODELS}}
    nf = {refs.MAIN: {"V1": s3["V1"]["selection_log"]["n_final"], "V4_xgb": s4["models"]["V4_xgb"]["n_input_features"]}}
    desc = {refs.MAIN: refs.MAIN_LABEL}
    stored, manifests = {}, {}
    for v in refs.VARIANTS:
        r = refs.load_reference(ctx, v, sp, refs.expected_inputs(ctx, v, sp, depth2)).set_index("id").reindex(ids)
        preds[v] = {k: r[k].to_numpy() for k in E_MODELS}
        stored[v] = load_json(ctx.artifacts / "references" / v / "metrics.json")
        man = load_json(ctx.artifacts / "references" / v / "manifest.json")
        manifests[v] = {k: man[k] for k in ("git_sha", "prediction_hash", "n_rows", "status_before_build", "stale_inputs") if k in man} | {
            "inputs": {k: man["inputs"][k] for k in ("raw_manifest_hash", "split_hash", "feature_rules_hash", "code_hash", "model_params_hash",
                                                     "environment_hash", "mode", "seed", "depth2_used")}}
        nf[v] = {k: stored[v]["models"][k]["n_features"] for k in E_MODELS}
        desc[v] = stored[v]["label"]
    order = ["R0", "R1", refs.MAIN, "R3"]
    y = d.df["y"]
    ev = lambda p: evaluate_splits(y, p, d.df["split"], d.df["week"], stab)            # noqa: E731
    tiers = {t: {"description": desc[t], "models": {k: _tier_metrics(ev(preds[t][k]), nf[t][k]) for k in E_MODELS}} for t in order}
    # 读取的预测必须与各自产物的指标一致（防止错配）
    checks = {refs.MAIN: {"V1": s3["V1"]["oot"]["auc"], "V4_xgb": s4["models"]["V4_xgb"]["oot"]["auc"]}}
    checks |= {v: {k: stored[v]["models"][k]["oot"]["auc"] for k in E_MODELS} for v in refs.VARIANTS}
    for t, c in checks.items():
        for k, ref_auc in c.items():
            if abs(tiers[t]["models"][k]["oot_auc"] - ref_auc) > 1e-9:
                raise ValueError(f"{t} {k} OOT AUC 与产物不一致")

    o = d.mask("oot")
    grp = load_audit_group(ctx, ids[o])
    yo, rate = y.to_numpy()[o], cp["fairness_approval_rate"]
    fair, rows = {}, []
    for t in order:
        for k in E_MODELS:
            r = approval_parity(approve_top(preds[t][k][o], rate), grp, yo)
            fair[f"{t}/{k}"] = r
            rows.append({"tier": t, "model": k, **{f"approval_{g}": v["approval_rate"] for g, v in r["groups"].items()},
                         **{f"approved_bad_rate_{g}": v["approved_bad_rate"] for g, v in r["groups"].items()},
                         "gap_pp": r["gap_pp"], "disparate_impact_ratio": r["disparate_impact_ratio"], "low_group": r["low_group"]})
    pd.DataFrame(rows).to_csv(ctx.artifacts / "fairness_by_sex.csv", index=False)
    pd.DataFrame([{"tier": t, "model": k, **v} for t, b in tiers.items() for k, v in b["models"].items()]).to_csv(
        ctx.artifacts / "compliance_tiers.csv", index=False)
    base = {g: {"n": int((grp == g).sum()), "bad_rate": float(yo[grp == g].mean())} for g in sorted({v for v in grp if isinstance(v, str)})}
    return {"tiers": tiers, "order": order, "models": E_MODELS, "main": refs.MAIN, "main_champion": s4["champion"],
            "main_features_dropped": load_json(ctx.artifacts / "feature_audit.json")["protected_attribute_audit"]["features_dropped"],
            "r3_age_features_dropped": stored["R3"]["age_features_dropped"],
            "r0_protected_features_present": stored["R0"].get("protected_features_present", []),
            "references": manifests,
            "fairness": {"audit_column": cp["fairness_audit_column"], "source": "person_1 申请人行（num_group1 = 0），仅事后审计，未入模",
                         "split": "oot", "approval_rate": rate, "di_reference": cp["disparate_impact_reference"],
                         "oot_base_by_group": base, "results": fair},
            "note": "R0/R1/R3 由 build_references 在同一切分、可用性规则与训练函数下重建，每组重新做特征构建、IV 与初筛（整条流程的净变化）；"
                    "只训练 V1 与 XGBoost（与 03/04 同函数同固定参数），CatBoost 与 Optuna 未重跑。"}


# ---------- 跨周期数据形态审计（解释 OOT 可分性变化的客观证据） ----------
PROFILE_TABLES = ("applprev_1", "credit_bureau_a_1", "credit_bureau_a_2", "tax_registry_a_1", "tax_registry_b_1", "tax_registry_c_1")


def _raw_ids(ctx: RunContext, table: str) -> pd.Index | None:
    files = sorted(ctx.raw_dir.glob(TABLES[table][0]))
    if not files:
        return None
    lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
    return pd.Index(duckdb.sql(f"SELECT DISTINCT case_id FROM read_parquet({lst}, union_by_name = true)").df()["case_id"])


def split_profile(ctx: RunContext, d: ModelData, s4: dict[str, Any]) -> dict[str, Any]:
    """Train / Valid / OOT 三段的客观数据形态：核心副表客户覆盖率、冠军 Top 5 特征缺失率与单变量 AUC、客群基础结构。
    单变量 AUC 的分箱只在 Train 上拟合（Train 列为样本内），只做描述，不参与任何建模决策。"""
    df, sc, splits = d.df, ctx.schema, ("train", "valid", "oot")
    ids, m = df[sc["id"]], {s: d.mask(s) for s in splits}
    cov = {}
    if ctx.dataset == "home_credit_2024":
        for t in PROFILE_TABLES:
            have = _raw_ids(ctx, t)
            if have is not None:
                h = ids.isin(have).to_numpy()
                cov[t] = {s: float(h[m[s]].mean()) for s in splits}
    top = pd.read_csv(ctx.artifacts / "shap_importance.csv")["feature"].head(5).tolist()
    tr, y = m["train"], df["y"]
    feats = [{"feature": c, "missing_rate": {s: float(df.loc[m[s], c].isna().mean()) for s in splits},
              "univariate_auc": {s: univariate_proxy_auc(df.loc[tr, c], y[tr], df.loc[m[s], c].reset_index(drop=True), y[m[s]].to_numpy(),
                                                         rare=ctx.cfg["binning"]["rare_level"]) for s in splits}} for c in top]
    amt = sc.get("amount")
    a = df[amt].astype(float) if amt in df.columns else None
    base = {s: {"n": int(m[s].sum()), "weeks": [int(df.loc[m[s], "week"].min()), int(df.loc[m[s], "week"].max())],
                "bad_rate": float(y[m[s]].mean()),
                "repeat_borrower_share": cov.get("applprev_1", {}).get(s),
                "credamount_mean": float(a[m[s]].mean()) if a is not None else None,
                "credamount_median": float(a[m[s]].median()) if a is not None else None,
                "credamount_missing_rate": float(a[m[s]].isna().mean()) if a is not None else None} for s in splits}
    ch = s4["champion"]
    return {"splits": base, "table_coverage": cov, "champion": ch,
            "champion_auc": {s: s4["models"][ch][s]["auc"] for s in splits},
            "champion_top5": feats, "amount_column": amt,
            "notes": {"repeat_borrower_share": "有历史申请记录（applprev_1 非空）的客户占比",
                      "table_coverage": "该段客户中在副表有至少一条记录的占比",
                      "univariate_auc": "Train 上定箱、以箱内违约率为分，逐段评估；Train 为样本内"}}


def main() -> None:
    ctx = context_from_cli("05 stability & ablation")
    rounds = ctx.mcfg["num_boost_round"]
    with track_stage("05_stability_and_ablation", ctx.run_meta):
        d = load_model_data(ctx)
        assert_fresh(ctx.artifacts / "gbdt_metrics.json", ctx.processed / "features.parquet")
        assert_fresh(ctx.artifacts / "scorecard_metrics.json", ctx.processed / "features.parquet")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        feats = d.full + (d.groups["depth2"] if s4["depth2_decision"]["used"] else [])
        p0, f0 = fit_lgb_on(d.df, feats, d.df["split"], ctx.cfg, rounds)                 # 基准：V2 同配置
        right_ev = evaluate_splits(d.df["y"], p0, d.df["split"], d.df["week"], ctx.cfg["stability"])
        right = summarize(right_ev)
        res = {"reference_model": "LightGBM 默认参数（同 V2 特征集）", "A_leakage": ablation_a(ctx, d, feats, right, rounds),
               "B_random_vs_oot": ablation_b(ctx, d, feats, right_ev, rounds), "C_ladder": ablation_c(ctx),
               "D_drift_governance": ablation_d(ctx, d, feats, p0, f0, right, rounds),
               "E_compliance_fairness": ablation_e(ctx, d, load_json(ctx.artifacts / "scorecard_metrics.json"), s4, rounds)}
        ctx.save(res, "ablation_summary.json")
        ctx.save(split_profile(ctx, d, s4), "split_profile_audit.json")
        rows = res["C_ladder"]["rows"]
        plot_hbar([r["version"] for r in rows], [r["oot_psi_vs_train"] for r in rows], ctx.artifacts / "score_psi.png",
                  "Score PSI - OOT vs Train", "PSI", (0.1, 0.25))


if __name__ == "__main__":
    main()
