"""从本次运行已落盘的产物派生报告补充统计，写入 artifacts/report_supplement.json。

不训练、不重训任何模型。输入只有本次运行的输出（data/processed 下的预测、切分、特征分组）与原始 Parquet；
每项输入都先与已有 artifacts 交叉校验，防止把不同批次的产物拼进同一份报告：
1. 评分卡 V0/V1 的 OOT 分数分布（P5/P25/P50/P75/P95、min/max）；先用预测文件重算 OOT AUC，必须与 scorecard_metrics.json 一致；
2. 评分卡入模特征与 SHAP 头部特征的所属分组（static / depth1 / depth2）；
4. 生产冠军模型的性别公平性（Tier 0 冠军 vs Tier 1 冠军，直接用已落盘预测，不重训）：对照 E 统一比较 V1 与 XGBoost，
   冠军变化时（如 Tier 1 冠军为 LightGBM）其 DIR 在此补算；先用预测重算 OOT AUC，必须与各自 gbdt_metrics.json 一致；
3. 高 IV 拦截特征的复核：Train 唯一取值基数、长尾占比，以及在与 02 阶段同规模的 Train 抽样上的
   真实标签 IV、打乱标签 IV（衡量有限样本下高基数类别的“纯噪声 IV”）、长尾合并后 IV。

用法：python scripts/derive_report_supplement.py [--smoke | --dev | --full]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import assert_fresh
from src.data.leakage_guard import protected_features, quick_iv
from src.data.loader import load_audit_group
from src.policy.threshold_policy import approval_parity, approve_top
from src.features.duckdb_feature_engine import TABLES
from src.metrics.risk_metrics import compute_auc
from src.utils.config import context_from_cli
from src.utils.reproducibility import load_json

QUANTILES = {"p5": 0.05, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p95": 0.95}
N_PERMUTATIONS = 5


def score_distribution(preds: pd.DataFrame, sc: dict[str, Any]) -> dict[str, Any]:
    out = {}
    oot = preds["split"] == "oot"
    for v in ("V0", "V1"):
        auc = compute_auc(preds.loc[oot, "y"], preds.loc[oot, v])
        if abs(auc - sc[v]["oot"]["auc"]) > 1e-9:
            raise SystemExit(f"preds_scorecard.parquet 与 scorecard_metrics.json 不一致：{v} OOT AUC {auc} vs {sc[v]['oot']['auc']}")
        s = preds.loc[oot, f"{v}_score"].astype(float)
        out[v] = {"n": int(oot.sum()), "min": float(s.min()), "max": float(s.max()),
                  **{k: float(s.quantile(q)) for k, q in QUANTILES.items()},
                  "oot_auc_recomputed": auc,
                  "score_pd_rank_corr": float(pd.Series(s.to_numpy()).corr(pd.Series(preds.loc[oot, v].to_numpy()), method="spearman"))}
    return out


def blocked_feature_review(ctx: Any, split: pd.DataFrame, fa: dict[str, Any]) -> dict[str, Any]:
    """重建被高 IV 拦截的 PER0_* 特征（申请人本人 num_group1=0 行，掩码缺失置空），在 Train 上复核。"""
    cfg, iv_audit = ctx.cfg, fa["high_iv_audit"]
    tr = split[split["split"] == "train"].reset_index(drop=True)
    y_col = ctx.schema["target"]
    n_sample = int(iv_audit["rows_used"])
    rng = np.random.default_rng(cfg["seed"])
    files = sorted(ctx.raw_dir.glob(TABLES["person_1"][0]))
    masked = cfg["dataset"]["masked_null_token"]
    out: dict[str, Any] = {}
    for item in iv_audit["flagged"]:
        feat = item["feature"]
        if not feat.startswith("PER0_"):
            out[feat] = {"note": "非 PER0_ 特征，本脚本未复核"}
            continue
        col = feat[len("PER0_"):]
        lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
        raw = duckdb.sql(f"SELECT case_id, NULLIF(CAST({col} AS VARCHAR), '{masked}') AS v "
                         f"FROM read_parquet({lst}, union_by_name = true) WHERE num_group1 = 0").df()
        x = tr[["case_id", y_col]].merge(raw, on="case_id", how="left")
        if len(x) != len(tr):
            raise SystemExit(f"{feat}：申请人行不唯一，合并后行数变化")
        v, y = x["v"], x[y_col]
        share = v.value_counts(normalize=True, dropna=True)
        rare = share[share < cfg["binning"]["rare_level"]]
        idx = rng.choice(len(x), min(n_sample, len(x)), replace=False)
        vs, ys = v.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
        iv_true = quick_iv(vs, ys)
        iv_perm = [quick_iv(vs, pd.Series(rng.permutation(ys.to_numpy()))) for _ in range(N_PERMUTATIONS)]
        merged = vs.where(~vs.isin(rare.index), "__RARE__")
        out[feat] = {
            "source": f"person_1.{col}（num_group1 = 0，掩码缺失置空）",
            "train_rows": int(len(x)), "train_nunique": int(v.nunique(dropna=True)),
            "train_missing_rate": float(v.isna().mean()),
            "rare_level_threshold": cfg["binning"]["rare_level"],
            "n_rare_levels": int(len(rare)), "rare_levels_row_share": float(rare.sum() * (1 - v.isna().mean())),
            "sample_rows": int(len(vs)), "sample_bads": int(ys.sum()), "sample_nunique": int(vs.nunique(dropna=True)),
            "audit_iv": item["iv"], "iv_recomputed": iv_true,
            "iv_shuffled_labels_mean": float(np.mean(iv_perm)), "iv_shuffled_labels_max": float(np.max(iv_perm)),
            "n_permutations": N_PERMUTATIONS, "iv_rare_merged": quick_iv(merged, ys),
        }
    return out


def champion_fairness(ctx: Any, split: pd.DataFrame) -> dict[str, Any]:
    t0a, t0p = ctx.artifacts / "tier0", ctx.processed / "tier0"
    if ctx.dataset != "home_credit_2024" or not (t0a / "gbdt_metrics.json").exists():
        return {"skipped": "无 Tier 0 备份或非 home_credit_2024"}
    cp, out = ctx.cfg["compliance"], {}
    sc = ctx.schema
    oot = split[split["split"] == "oot"]
    grp = load_audit_group(ctx, oot[sc["id"]])
    y = oot[sc["target"]].to_numpy()
    dirs = {"tier0": (t0a, t0p), "tier1": (ctx.artifacts, ctx.processed)}
    pre_a, pre_p = ctx.artifacts / "tier1_pre_merge", ctx.processed / "tier1_pre_merge"
    if (pre_a / "gbdt_metrics.json").exists() and (pre_p / "preds_gbdt.parquet").exists():
        dirs["tier1_pre_merge"] = (pre_a, pre_p)                                   # 残障枚举值归并前的 Tier 1 基准
    for tier, (art, proc) in dirs.items():
        g4 = load_json(art / "gbdt_metrics.json")
        champ = g4["champion"]
        pr = pd.read_parquet(proc / "preds_gbdt.parquet")[["id", champ]].set_index("id").reindex(oot[sc["id"]])[champ].to_numpy()
        auc = compute_auc(y, pr)
        if abs(auc - g4["models"][champ]["oot"]["auc"]) > 1e-9:
            raise SystemExit(f"{tier} 冠军 {champ} 的预测与 gbdt_metrics.json 不一致")
        out[tier] = {"champion": champ, "model": g4["models"][champ]["model"], "oot_auc": auc,
                     **approval_parity(approve_top(pr, cp["fairness_approval_rate"]), grp, y)}
    return {"approval_rate": cp["fairness_approval_rate"], "audit_column": cp["fairness_audit_column"], **out}


def remediation_effect(ctx: Any, cf_after: dict[str, Any]) -> dict[str, Any]:
    """残障枚举值归并前后对比：归并前基准来自 artifacts/tier1_pre_merge（归并前的 Tier 1 全量结果备份），归并后来自本次运行。"""
    pre = ctx.artifacts / "tier1_pre_merge"
    if not (pre / "gbdt_metrics.json").exists() or "tier1_pre_merge" not in cf_after:
        return {"skipped": "缺少归并前基准 artifacts/tier1_pre_merge"}
    out: dict[str, Any] = {}
    for tag, a in (("before", pre), ("after", ctx.artifacts)):
        g4 = load_json(a / "gbdt_metrics.json")
        if g4["_meta"]["mode"] != ctx.mode or g4["_meta"]["data_source"] != ctx.data_source:
            raise SystemExit(f"{a} 与本次运行模式/数据源不一致")
        ch = g4["champion"]
        m = g4["models"][ch]["oot"]
        E = load_json(a / "ablation_summary.json")["E_compliance_fairness"]
        cf = cf_after["tier1_pre_merge"] if tag == "before" else cf_after["tier1"]
        x, fx = E["tiers"]["tier1"]["models"]["V4_xgb"], E["fairness"]["results"]["tier1/V4_xgb"]
        out[tag] = {"champion": ch, "champion_oot_auc": m["auc"], "champion_oot_stability": m["stability"]["stability_score"],
                    "champion_dir": cf["disparate_impact_ratio"], "champion_gap_pp": cf["gap_pp"],
                    "xgb_oot_auc": x["oot_auc"], "xgb_oot_stability": x["oot_stability"],
                    "xgb_dir": fx["disparate_impact_ratio"], "xgb_gap_pp": fx["gap_pp"]}
    return out


def scorecard_protected_check(sc: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """核对评分卡最终入模变量中是否含受保护属性或年龄类特征（解释对照 E 中 V1 三档为何一致）。"""
    cp = cfg["compliance"]
    return {v: {"n_final": len(sc[v]["features"]),
                "protected_in_features": protected_features(sc[v]["features"], cp["protected_attributes_dropped"]),
                "age_in_features": protected_features(sc[v]["features"], cp["protected_attributes_age"])} for v in ("V0", "V1")}


def main() -> None:
    ctx = context_from_cli("report supplement")
    art, proc = ctx.artifacts, ctx.processed
    assert_fresh(proc / "preds_scorecard.parquet", proc / "features.parquet", proc / "split.parquet")
    sc, fa, da = (load_json(art / f"{f}.json") for f in ("scorecard_metrics", "feature_audit", "data_audit"))
    split = pd.read_parquet(proc / "split.parquet")
    counts = split["split"].value_counts().to_dict()
    if any(counts.get(s, 0) != da["splits"][s]["n"] for s in ("train", "valid", "oot")):
        raise SystemExit(f"split.parquet 与 data_audit.json 行数不一致：{counts}")
    groups = load_json(proc / "feature_groups.json")
    gmap = {f: g for g, fs in groups.items() if isinstance(fs, list) for f in fs}
    shap = pd.read_csv(art / "shap_importance.csv")
    need = list(dict.fromkeys(sc["V1"]["features"] + shap["feature"].head(20).tolist()))
    ctx.save({
        "note": "由本次运行已落盘产物派生，未训练任何模型",
        "scorecard_oot_score_distribution": score_distribution(pd.read_parquet(proc / "preds_scorecard.parquet"), sc),
        "feature_group": {f: gmap.get(f, "unknown") for f in need},
        "high_iv_blocked_review": blocked_feature_review(ctx, split, fa),
        "champion_fairness": (cf := champion_fairness(ctx, split)),
        "remediation_effect": remediation_effect(ctx, cf),
        "scorecard_protected_check": scorecard_protected_check(sc, ctx.cfg),
    }, "report_supplement.json")
    print("written", art / "report_supplement.json")


if __name__ == "__main__":
    main()
