"""研究基准构建（在 04 之后、05 之前运行）：在与主流程相同的切分、可用性规则与训练函数下重建合规对照组。

| 组别 | 性别/婚姻/家庭状况 | 残障枚举归并 | 年龄类字段 |
| R0   | 保留（仅隔离审计） | 关闭         | 保留       |
| R1   | 剔除               | 关闭         | 保留       |
| R2   | 剔除               | 开启         | 保留       |  ← 主流程（03/04 的结果，不在此重建）
| R3   | 剔除               | 开启         | 剔除       |

每组只训练 V1 评分卡与 XGBoost（与 03/04 相同的函数与固定参数），每组重新执行特征构建、IV 与初筛，
因此组间差异是“整条流程的净变化”。预测只写到本地 data/processed/<mode>/references/（不入库），
模型对象不落盘，主流程评分器、模型导出与默认特征配置都不会加载这些组。输入清单一致时直接复用缓存。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import references as refs
from src.data.dataset import assert_fresh, load_model_data, model_data_from
from src.data.leakage_guard import protected_features
from src.features.pipeline import engineer, variant_cfg
from src.metrics.risk_metrics import evaluate_splits
from src.models.gbdt_trainer import CategoryEncoder, train_xgb
from src.models.scorecard_lr import ScorecardModel
from src.utils.config import context_from_cli
from src.utils.reproducibility import load_json, track_stage


def main() -> None:
    ctx = context_from_cli("references")
    if ctx.dataset != "home_credit_2024":
        print("研究基准只适用于 home_credit_2024，跳过")
        return
    with track_stage("build_references", ctx.run_meta) as info:
        assert_fresh(ctx.artifacts / "gbdt_metrics.json", ctx.processed / "features.parquet")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        depth2 = bool(s4["depth2_decision"]["used"])
        sp = pd.read_parquet(ctx.processed / "split.parquet")
        rounds = ctx.mcfg["num_boost_round"]
        done = {}
        for v, rule in refs.VARIANTS.items():
            inputs = refs.expected_inputs(ctx, v, sp, depth2)
            st, diff = refs.status(ctx, v, inputs)
            if st == "reuse":
                done[v] = "reused"
                print(v, "inputs unchanged, reuse cache", flush=True)
                continue
            t0 = time.perf_counter()
            cfg = variant_cfg(ctx.cfg, drop_protected=rule["drop_protected"], merge_enums=rule["merge_enums"])
            if v == "R3":                                                  # 主流程特征表再剔除年龄类特征
                d = load_model_data(ctx)
                feat_info = {"source": "主流程 features.parquet"}
            else:
                out, groups, audit_info = engineer(ctx, sp, cfg)
                d = model_data_from(out, groups, sp, ctx, cfg)
                feat_info = {"n_features": audit_info["n_features"], "protected_features_present":
                             protected_features(list(out.columns), ctx.cfg["compliance"]["protected_attributes_dropped"])}
            gb = d.full + (d.groups["depth2"] if depth2 else [])
            age = protected_features(gb, ctx.cfg["compliance"]["protected_attributes_age"]) if rule["drop_age"] else []
            sc_feats, xg_feats = [f for f in d.full if f not in age], [f for f in gb if f not in age]
            tr, va = d.mask("train"), d.mask("valid")
            m = ScorecardModel(cfg, cfg["seed"]).fit(d.part("train"), d.part("train")["y"], sc_feats)
            enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(d.part("train"), xg_feats)
            x, y = enc.transform(d.df, xg_feats), d.df["y"]
            f = train_xgb(x[tr], y[tr], x[va], y[va], cfg, rounds)
            p = {"V1": m.predict_proba(d.df), "V4_xgb": f.predict(x)}
            preds = pd.DataFrame({"id": d.df[ctx.schema["id"]].to_numpy(), "split": d.df["split"].to_numpy(),
                                  "week": d.df["week"].to_numpy(), "y": y.to_numpy(), **{k: np.asarray(a) for k, a in p.items()}})
            metrics = {"label": rule["label"], "models": {
                "V1": {"n_features": len(m.features), "features": m.features,
                       **evaluate_splits(y, p["V1"], d.df["split"], d.df["week"], ctx.cfg["stability"])},
                "V4_xgb": {"n_features": len(xg_feats), "best_iter": f.best_iter,
                           **evaluate_splits(y, p["V4_xgb"], d.df["split"], d.df["week"], ctx.cfg["stability"])}},
                "age_features_dropped": age, **feat_info}
            refs.save(ctx, v, preds, metrics, inputs, {"status_before_build": st, "stale_inputs": diff,
                                                      "seconds": time.perf_counter() - t0})
            done[v] = f"built ({st}{': ' + ', '.join(diff) if diff else ''})"
            print(v, done[v], {k: round(metrics["models"][k]["oot"]["auc"], 4) for k in p}, f"{time.perf_counter() - t0:.0f}s", flush=True)
        info.update(references=done)


if __name__ == "__main__":
    main()
