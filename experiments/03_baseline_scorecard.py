"""阶段3：WOE/IV + LR 评分卡基线（V0 仅 Depth=0 静态表，V1 静态 + DuckDB 多表 Depth=1）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time

from src.data.dataset import load_model_data, save_preds
from src.metrics.risk_metrics import compute_lift_table, evaluate_splits
from src.models.scorecard_lr import ScorecardModel
from src.utils.config import context_from_cli
from src.utils.plotting import C1, C3, plot_discrimination, plot_hbar
from src.utils.reproducibility import track_stage


def main() -> None:
    ctx = context_from_cli("03 baseline scorecard")
    with track_stage("03_baseline_scorecard", ctx.run_meta):
        d = load_model_data(ctx)
        tr = d.part("train")
        res, preds = {}, {}
        for v, name, feats in (("V0", "Depth=0 static", d.static), ("V1", "Depth=0 + Depth=1 SQL", d.full)):
            t0 = time.perf_counter()
            m = ScorecardModel(ctx.cfg, ctx.cfg["seed"]).fit(tr, tr["y"], feats)
            sec = time.perf_counter() - t0
            p = m.predict_proba(d.df)
            preds[v], preds[f"{v}_score"] = p, m.score(d.df)
            res[v] = {"model": "LR scorecard", "feature_set": name, "n_input_features": len(feats), "train_seconds": sec,
                      "selection_log": m.log, "features": m.features, "coef": dict(zip(m.features, m.coef)),
                      "intercept": m.intercept, **evaluate_splits(d.df["y"], p, d.df["split"], d.df["week"], ctx.cfg["stability"])}
            m.scorecard_table().to_csv(ctx.artifacts / ("scorecard_table.csv" if v == "V1" else "scorecard_table_v0.csv"), index=False)
            m.binner.iv_table().to_csv(ctx.artifacts / f"iv_table_{v.lower()}.csv", index=False)
            if v == "V1":
                iv = m.binner.iv_table().head(20)
                plot_hbar(iv["feature"].tolist(), iv["iv"].tolist(), ctx.artifacts / "iv_top20.png", "Top 20 features by IV (Train)", "Information value")
            print(v, {s: round(res[v][s]["auc"], 4) for s in ("train", "valid", "oot")},
                  "OOT stability", round(res[v]["oot"]["stability"]["stability_score"], 4), f"{len(m.features)} feats {sec:.1f}s", flush=True)
        o = d.mask("oot")
        y = d.df["y"].to_numpy()[o]
        plot_discrimination(y, {"V0 static": preds["V0"][o], "V1 static + SQL": preds["V1"][o]},
                            ctx.artifacts / "scorecard_roc_ks.png", "scorecards, OOT", (C3, C1))
        compute_lift_table(y, preds["V1"][o]).to_csv(ctx.artifacts / "lift_scorecard_v1_oot.csv", index=False)
        save_preds(ctx, d, preds, "preds_scorecard")
        ctx.save(res, "scorecard_metrics.json")


if __name__ == "__main__":
    main()
