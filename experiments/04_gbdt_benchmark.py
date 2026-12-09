"""阶段4：Depth=2 取舍 + LightGBM 默认/调参、XGBoost、CatBoost 对比与冠军模型 SHAP；模型落盘。所有决策只看 Valid。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh, load_model_data, save_preds
from src.metrics.risk_metrics import compute_auc, compute_gini_stability, compute_lift_table, evaluate_splits
from src.models.explain import shap_report
from src.models.gbdt_trainer import (CategoryEncoder, Fitted, rank_average, save_fitted, select_by_gain, train_cat,
                                     train_lgb, train_xgb, tune_lgb)
from src.utils.config import ROOT, context_from_cli
from src.utils.plotting import plot_discrimination, plot_lift, plot_weekly_gini
from src.utils.reproducibility import track_stage


def main() -> None:
    ctx = context_from_cli("04 gbdt benchmark")
    cfg, mc, stab = ctx.cfg, ctx.mcfg, ctx.cfg["stability"]
    rounds = mc["num_boost_round"]
    with track_stage("04_gbdt_benchmark", ctx.run_meta):
        d = load_model_data(ctx)
        tr, va = d.mask("train"), d.mask("valid")
        d2 = d.groups["depth2"]
        enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(d.part("train"), d.full + d2)
        x, y, wk = enc.transform(d.df, d.full + d2), d.df["y"], d.df["week"].to_numpy()

        def vstab(f: Fitted) -> float:
            return compute_gini_stability(y[va], f.predict(x[va]), wk[va], **stab)["stability_score"]

        depth2 = {"n_features": len(d2), "used": False}
        feats = list(d.full)
        if d2:                                                  # Depth=2 取舍：只比较 Valid
            fa = train_lgb(x.loc[tr, feats], y[tr], x.loc[va, feats], y[va], enc.cats, cfg, rounds)
            fb = train_lgb(x.loc[tr, feats + d2], y[tr], x.loc[va, feats + d2], y[va], enc.cats, cfg, rounds)
            sa, sb = vstab(fa), vstab(fb)
            depth2 |= {"valid_stability_without": sa, "valid_stability_with": sb,
                       "valid_auc_without": compute_auc(y[va], fa.predict(x[va])), "valid_auc_with": compute_auc(y[va], fb.predict(x[va])),
                       "used": bool(sb > sa), "rule": "Valid Gini Stability 提升才采用"}
            if depth2["used"]:
                feats += d2
        a = (x.loc[tr, feats], y[tr], x.loc[va, feats], y[va])
        fits: dict[str, Fitted] = {"V2": train_lgb(*a, enc.cats, cfg, rounds, name="lgb_default")}
        kept = select_by_gain(fits["V2"], cfg["gbdt"]["gain_keep"])
        b = (x.loc[tr, kept], y[tr], x.loc[va, kept], y[va])
        best, hist = tune_lgb(*b, enc.cats, cfg, rounds, mc["optuna_trials"])
        pd.DataFrame(hist).to_csv(ctx.artifacts / "optuna_history.csv", index=False)
        fits["V3"] = train_lgb(*b, enc.cats, cfg, rounds, best, name="lgb_tuned")
        fits["V4_xgb"] = train_xgb(*a, cfg, rounds)
        fits["V4_cat"] = train_cat(*a, enc.cats, cfg, rounds)

        preds = {k: f.predict(x) for k, f in fits.items()}
        preds["V4_rank_avg"] = np.empty(len(x))
        for s in ("train", "valid", "oot"):
            m = d.mask(s)
            preds["V4_rank_avg"][m] = rank_average([preds[k][m] for k in ("V3", "V4_xgb", "V4_cat")])
        res = {}
        for k, p in preds.items():
            f = fits.get(k)
            res[k] = {"model": f.name if f else "rank average (V3 + XGB + CatBoost)",
                      "n_input_features": len(f.features) if f else None, "best_iter": f.best_iter if f else None,
                      "train_seconds": f.seconds if f else sum(fits[j].seconds for j in ("V3", "V4_xgb", "V4_cat")),
                      **evaluate_splits(y, p, d.df["split"], wk, stab)}
            print(k, {s: round(res[k][s]["auc"], 4) for s in ("train", "valid", "oot")},
                  "OOT stab", round(res[k]["oot"]["stability"]["stability_score"], 4), f"{res[k]['train_seconds']:.1f}s", flush=True)
        singles = {k: res[k]["valid"]["stability"]["stability_score"] for k in fits}
        champ = max(singles, key=singles.get)

        # 冠军模型 SHAP（Valid 随机抽样；OOT 不参与），并落盘全部单模型与编码字典，事后解释免重训
        rng = np.random.default_rng(cfg["seed"])
        ix = rng.choice(np.flatnonzero(va), min(mc["shap_rows"], int(va.sum())), replace=False)
        shap_imp, shap_info = shap_report(fits[champ], x.iloc[ix], ctx.artifacts)
        shap_imp.to_csv(ctx.artifacts / "shap_importance.csv", index=False)
        model_dir = ctx.processed / "models"
        for k, f in fits.items():
            save_fitted(f, model_dir, k)
        enc.to_json(model_dir / "category_encoder.json")
        ctx.save({"models": res, "champion": champ, "champion_rule": "单模型中 Valid Gini Stability 最高（OOT 不参与选择）",
                  "depth2_decision": depth2, "feature_set": {"n": len(feats), "n_full": len(d.full)},
                  "tuning": {"n_trials": mc["optuna_trials"], "objective": "Valid AUC", "best_params": best,
                             "total_seconds": sum(h["seconds"] for h in hist), "n_features_kept": len(kept), "n_features_in": len(feats)},
                  "rank_avg_gain": {s: {"auc": res["V4_rank_avg"][s]["auc"] - res[champ][s]["auc"],
                                        "stability": res["V4_rank_avg"][s]["stability"]["stability_score"] - res[champ][s]["stability"]["stability_score"]}
                                    for s in ("valid", "oot")},
                  "shap": {"model": champ, "sample": "Valid 随机抽样", **shap_info},
                  "saved_models": {"dir": str(model_dir.relative_to(ROOT)),
                                   "keys": list(fits)}}, "gbdt_metrics.json")
        save_preds(ctx, d, preds, "preds_gbdt")


        o = d.mask("oot")
        yo = y.to_numpy()[o]
        assert_fresh(ctx.processed / "preds_scorecard.parquet", ctx.processed / "features.parquet")
        sc = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")
        lr_oot = sc["V1"].to_numpy()[o]
        pair = {"V1 scorecard": lr_oot, f"{champ} GBDT": preds[champ][o]}
        plot_discrimination(yo, pair, ctx.artifacts / "champion_roc_ks.png", "OOT")
        lifts = {k: compute_lift_table(yo, p) for k, p in pair.items()}
        plot_lift(lifts, ctx.artifacts / "champion_lift.png", "OOT")
        lifts[f"{champ} GBDT"].to_csv(ctx.artifacts / "lift_champion_oot.csv", index=False)
        lr_st = compute_gini_stability(yo, lr_oot, wk[o], **stab)
        series = {f"V1 scorecard (slope {lr_st['slope_a']:+.4f})": lr_st["weekly_gini"]}
        for k in dict.fromkeys(["V2", "V3", champ]):
            st = res[k]["oot"]["stability"]
            series[f"{k} (slope {st['slope_a']:+.4f})"] = {float(w): g for w, g in st["weekly_gini"].items()}
        plot_weekly_gini(series, ctx.artifacts / "oot_weekly_gini.png", "OOT weekly Gini by model")
    print("champion:", champ, "depth2:", depth2["used"])


if __name__ == "__main__":
    main()
