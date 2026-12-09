"""阶段2：DuckDB 多层 Parquet 特征构建 + 业务特征 + 防穿越拦截 + Train 上的缺失/相关性初筛与高 IV 审计。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any

import numpy as np
import pandas as pd

from src.data.leakage_guard import assert_model_features, audit_high_iv, audit_missing_jump, protected_features
from src.features.domain_features import home_credit_domain, ieee_domain
from src.features.duckdb_feature_engine import build_features, connect
from src.utils.config import RunContext, context_from_cli
from src.utils.reproducibility import save_json, track_stage


def prescreen(tr: pd.DataFrame, feats: list[str], cfg: dict[str, Any], seed: int) -> tuple[list[str], dict[str, Any]]:
    """仅用 Train：剔除常量、高缺失、数值高度相关（|r|>阈值时保留缺失更少者）。不使用标签。"""
    p = cfg["prescreen"]
    const = [c for c in feats if tr[c].nunique(dropna=True) <= 1]
    miss = tr[feats].isna().mean()
    high_miss = [c for c in feats if c not in const and miss[c] > p["max_missing"]]
    keep = [c for c in feats if c not in set(const) | set(high_miss)]
    num = [c for c in keep if pd.api.types.is_numeric_dtype(tr[c])]
    s = tr[num].sample(min(len(tr), p["corr_sample_rows"]), random_state=seed).astype("float64")
    s = s.fillna(s.median())
    sd = s.std().replace(0, np.nan)
    z = ((s - s.mean()) / sd).fillna(0).to_numpy()
    corr = np.abs(z.T @ z / max(1, len(z) - 1))
    order = sorted(range(len(num)), key=lambda i: (miss[num[i]], i))           # 缺失更少者优先保留
    kept: list[int] = []
    dropped_corr = []
    for i in order:
        hit = next((j for j in kept if corr[i, j] > p["max_corr"]), None)
        if hit is None:
            kept.append(i)
        else:
            dropped_corr.append({"feature": num[i], "kept": num[hit], "abs_r": float(corr[i, hit])})
    drop = {d["feature"] for d in dropped_corr}
    final = [c for c in keep if c not in drop]
    return final, {"n_in": len(feats), "constant": const, "high_missing": high_miss, "high_corr": dropped_corr, "n_out": len(final)}


def build(ctx: RunContext, base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, Any]]:
    sc = ctx.schema
    if ctx.dataset == "home_credit_2024":
        con, found = connect(ctx.raw_dir, base.rename(columns={sc["id"]: "case_id"}), ctx.cfg, ctx.processed / "duckdb_tmp")
        df, groups, log = build_features(con, base.rename(columns={sc["id"]: "case_id"}), found)
        con.close()
        # 合规：受保护属性（性别/婚姻/家庭状况）及其聚合列在构建业务特征与初筛之前剔除，
        # 保证缺失计数类衍生特征不含它们、相关性初筛也不会因它们而误删其他特征
        prot = protected_features([c for v in groups.values() for c in v], ctx.cfg["compliance"]["protected_attributes_dropped"])
        df = df.drop(columns=prot)
        groups = {k: [c for c in v if c not in prot] for k, v in groups.items()}
        st, cr, dlog = home_credit_domain(df, groups["static"], groups["depth1"])
        df = pd.concat([df, st, cr], axis=1)
        groups["static"] += list(st.columns)
        groups["depth1"] += list(cr.columns)
        return df, groups, {"sql_log": log, "domain_log": dlog, "protected_dropped": prot}
    tx = pd.read_csv(ctx.raw_dir / "train_transaction.csv")
    tx = base[[sc["id"]]].merge(tx, on=sc["id"], how="left", validate="one_to_one")
    idt = base[[sc["id"]]].merge(pd.read_csv(ctx.raw_dir / "train_identity.csv"), on=sc["id"], how="left", validate="one_to_one")
    dom = ieee_domain(tx)
    skip = {sc["id"], sc["target"], "TransactionDT"}
    df = pd.concat([tx, dom, idt.drop(columns=sc["id"])], axis=1)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("category")
    groups = {"static": [c for c in tx.columns if c not in skip] + list(dom.columns),
              "depth1": [c for c in idt.columns if c != sc["id"]], "depth2": []}
    return df, groups, {"sql_log": [], "domain_log": {}, "protected_dropped": []}


def main() -> None:
    ctx = context_from_cli("02 duckdb feature engineering")
    sc, lk = ctx.schema, ctx.cfg["leakage"]
    with track_stage("02_duckdb_feature_eng", ctx.run_meta) as info:
        sp = pd.read_parquet(ctx.processed / "split.parquet")
        df, groups, logs = build(ctx, sp)
        if len(df) != len(sp) or not (df[sc["id"] if sc["id"] in df else "case_id"].to_numpy() == sp[sc["id"]].to_numpy()).all():
            raise ValueError("特征表与切分表行次序不一致")
        df = df.rename(columns={"case_id": sc["id"]})
        cand = groups["static"] + groups["depth1"] + groups["depth2"]
        assert_model_features(df, cand, ctx.cfg)                              # 时间列 / 原始日期列硬拦截
        tr_mask = (sp["split"] == "train").to_numpy()
        tr = df[tr_mask]
        kept, pre = prescreen(tr, cand, ctx.cfg, ctx.cfg["seed"])
        n_iv = min(len(tr), ctx.cfg["prescreen"]["corr_sample_rows"])
        ivs = tr.sample(n_iv, random_state=ctx.cfg["seed"])
        iv = audit_high_iv(ivs, sp.loc[tr_mask, sc["target"]].loc[ivs.index], kept, lk["iv_suspect_threshold"],
                           lk["iv_review_whitelist"] or {})
        final = set(kept) - set(iv["blocked"])
        groups = {k: [c for c in v if c in final] for k, v in groups.items()}
        cp = ctx.cfg["compliance"]
        prot_audit = {"raw_columns_dropped": cp["protected_attributes_dropped"], "features_dropped": logs.pop("protected_dropped"),
                      "age_raw_columns": cp["protected_attributes_age"],
                      "age_features_in_model": protected_features(sorted(final), cp["protected_attributes_age"]),
                      "review_not_dropped": cp["protected_attributes_review"],
                      "note": "Tier 1 主流程：性别/婚姻/家庭状况在 02 阶段剔除；年龄类特征保留，仅在 05 对照 E 的 Tier 2 中剔除"}
        jumps = audit_missing_jump(tr, df[(sp["split"] == "valid").to_numpy()], sorted(final), lk["missing_rate_jump"])
        df[[sc["id"]] + groups["static"] + groups["depth1"] + groups["depth2"]].to_parquet(ctx.processed / "features.parquet", index=False)
        save_json(groups, ctx.processed / "feature_groups.json")
        info.update(n_features={k: len(v) for k, v in groups.items()})
        ctx.save({"n_features": {k: len(v) for k, v in groups.items()}, **logs, "prescreen": pre,
                  "high_iv_audit": {**iv, "rows_used": n_iv}, "protected_attribute_audit": prot_audit,
                  "missing_rate_jump_valid": jumps, "missing_jump_note": "Train vs Valid，仅告警，不参与特征决策",
                  "mean_missing_rate_train": {k: float(tr[v].isna().mean().mean()) if v else None for k, v in groups.items()}},
                 "feature_audit.json")
    print({k: len(v) for k, v in groups.items()}, "blocked:", iv["blocked"], "prescreen dropped:", pre["n_in"] - pre["n_out"])


if __name__ == "__main__":
    main()
