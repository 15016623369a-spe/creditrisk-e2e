"""11 多时间窗口向前回放（P1-1）：分开模型训练、选模、校准、策略拟合与外层评估，并做假设性标签延迟敏感性。

每折（configs/config.yaml 的 rolling）在折内独立完成：特征初筛与高 IV 拦截（只用训练窗）、评分卡 V1、
LightGBM 默认参数 V2（Depth=2 取舍与早停只看选模窗）、按 gain 筛特征 + Optuna 调参的 V3（lag = 0 时）；
冠军 = 选模窗 Gini Stability 最高的 GBDT；Platt 校准只在校准窗拟合；冻结阈值只在策略窗拟合；外层回放只做事后评估。

原三段切分（折 O：0–63 / 64–76 / 77–91）用同一套代码重跑 V1、V2，必须与主流程预测逐值一致；
其冠军、校准与阈值直接取主流程预测重算，用于对照“Valid 一段承担全部选择任务”与分开窗口（复查折 R）在同一 77–91 上的差别。
77–91 已在此前分析中被多次查看，折 R / O 是历史复查，不是新的盲测；结论只看开发折 A–D。

产物：rolling_folds.csv（每折数据清单）、rolling_metrics.csv、rolling_policy.csv、rolling_weekly.csv、
rolling_summary.json、rolling_backtest.png；折内特征清单存 data/processed/rolling/（供 12 使用，不入库）。
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh
from src.evaluation.folds import LAG_PROTOCOL, FoldSpec, base_table, build_separated, original_fold, screen_features
from src.metrics.risk_metrics import (brier_score, calibration_intercept_slope, compute_auc, compute_gini_stability, compute_ks,
                                      compute_psi, expected_calibration_error)
from src.metrics.uncertainty import delong_paired
from src.models.calibration import PlattCalibrator
from src.models.gbdt_trainer import CategoryEncoder, Fitted, select_by_gain, train_lgb, tune_lgb
from src.models.scorecard_lr import ScorecardModel
from src.policy.threshold_policy import apply_cut, approve_top, fit_frozen_pair
from src.utils.config import RunContext, context_from_cli
from src.utils.plotting import C1, C2, MUTED, save
from src.utils.reproducibility import load_json, save_json, track_stage


def fit_fold(ctx: RunContext, df: pd.DataFrame, groups: dict[str, list[str]], y: pd.Series, week: np.ndarray,
             spec: FoldSpec, with_v3: bool) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """折内全部拟合：初筛 → V1 → V2（含 Depth=2 取舍）→ V3（可选）。返回全部行的预测与拟合记录。"""
    cfg, rounds, stab = ctx.cfg, ctx.mcfg["num_boost_round"], ctx.cfg["stability"]
    tr, va = spec.mask(week, "train"), spec.mask(week, "select")
    t0 = time.perf_counter()
    g, scr = screen_features(df, groups, y, tr, cfg)
    full, d2 = g["static"] + g["depth1"], g["depth2"]
    info: dict[str, Any] = {"screening": scr, "groups": g, "seconds": {}}
    info["seconds"]["screening"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    m1 = ScorecardModel(cfg, cfg["seed"]).fit(df.loc[tr, full], y[tr], full)
    preds = {"V1": m1.predict_proba(df)}
    info["seconds"]["V1"] = time.perf_counter() - t0
    info["V1_features"] = len(m1.features)
    enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(df.loc[tr, full + d2], full + d2)
    x = enc.transform(df, full + d2)
    yv = y[va]

    def fit(feats: list[str], extra: dict | None = None, name: str = "lgb") -> Fitted:
        return train_lgb(x.loc[tr, feats], y[tr], x.loc[va, feats], yv, enc.cats, cfg, rounds, extra, name=name)

    def vstab(f: Fitted) -> float:
        return compute_gini_stability(yv, f.predict(x[va]), week[va], **stab)["stability_score"]

    t0 = time.perf_counter()
    fa = fit(full, name="lgb_default")
    v2, d2_used = fa, False
    dec: dict[str, Any] = {"n_features": len(d2), "used": False}
    if d2:                                                     # Depth=2 取舍：只比较选模窗（同 04）
        fb = fit(full + d2, name="lgb_default")
        sa, sb = vstab(fa), vstab(fb)
        d2_used = bool(sb > sa)
        dec |= {"select_stability_without": sa, "select_stability_with": sb, "used": d2_used}
        v2 = fb if d2_used else fa
    feats = full + (d2 if d2_used else [])
    preds["V2"] = v2.predict(x)
    info["seconds"]["V2"] = time.perf_counter() - t0
    info |= {"depth2_decision": dec, "gbdt_features": feats, "V2_best_iter": v2.best_iter}
    fits = {"V2": v2}
    if with_v3:
        t0 = time.perf_counter()
        kept = select_by_gain(v2, cfg["gbdt"]["gain_keep"])
        best, hist = tune_lgb(x.loc[tr, kept], y[tr], x.loc[va, kept], yv, enc.cats, cfg, rounds, ctx.mcfg["optuna_trials"])
        fits["V3"] = fit(kept, best, name="lgb_tuned")
        preds["V3"] = fits["V3"].predict(x)
        info["seconds"]["V3"] = time.perf_counter() - t0
        info |= {"V3_features": len(kept), "V3_best_params": best, "V3_best_iter": fits["V3"].best_iter, "optuna_trials": len(hist)}
    sel = {k: vstab(f) for k, f in fits.items()}
    info["select_stability"] = sel
    info["champion"] = max(sel, key=sel.get)
    del x
    gc.collect()
    return preds, info


def evaluate_fold(spec: FoldSpec, preds: dict[str, np.ndarray], champ: str, y: np.ndarray, week: np.ndarray,
                  cfg: dict[str, Any]) -> tuple[list[dict], dict[str, Any], list[dict]]:
    """外层回放的事后评估：排序、模型分漂移、固定配额、校准窗 Platt 后的校准、策略窗冻结阈值。"""
    stab, pc, uc = cfg["stability"], cfg["policy"], cfg["uncertainty"]
    m = {k: spec.mask(week, k) for k in ("train", "select", "calib", "policy", "outer")}
    o, yo, wo = m["outer"], y[m["outer"]], week[m["outer"]]
    rows, weekly = [], []
    for k, p in preds.items():
        so = compute_gini_stability(yo, p[o], wo, **stab)
        ss = compute_gini_stability(y[m["select"]], p[m["select"]], week[m["select"]], **stab)
        cal = PlattCalibrator().fit(p[m["calib"]], y[m["calib"]])
        pco = cal.predict(p[o])
        ci = calibration_intercept_slope(yo, pco)
        a = approve_top(p[o], uc["quota_rate"])
        rows.append({"fold": spec.name, "lag_weeks": spec.lag, "protocol": spec.protocol, "model": k, "is_champion": k == champ,
                     "select_auc": compute_auc(y[m["select"]], p[m["select"]]), "select_stability": ss["stability_score"],
                     "outer_auc": compute_auc(yo, p[o]), "outer_ks": compute_ks(yo, p[o])[0],
                     "outer_stability": so["stability_score"], "outer_mean_gini": so["mean_gini"], "outer_slope_a": so["slope_a"],
                     "outer_psi_vs_train": compute_psi(p[m["train"]], p[o])[0], "outer_rows": int(o.sum()), "outer_events": int(yo.sum()),
                     "outer_actual": float(yo.mean()), "outer_raw_mean_pred": float(p[o].mean()),
                     "quota_bad_rate": float(yo[a].mean()), "quota_bads": int(yo[a].sum()),
                     "platt_calib_rows": int(m["calib"].sum()), "outer_platt_mean_pred": float(pco.mean()),
                     "outer_platt_brier": brier_score(yo, pco), "outer_platt_ece": expected_calibration_error(yo, pco)[0],
                     "outer_platt_citl": ci["calibration_intercept"], "outer_platt_slope": ci["calibration_slope"]})
        for w, gni in so["weekly_gini"].items():
            mw = wo == w
            weekly.append({"fold": spec.name, "lag_weeks": spec.lag, "model": k, "week": int(w), "n": int(mw.sum()),
                           "events": int(yo[mw].sum()), "gini": gni})
    pol, n_min = m["policy"], max(1, int(pc["frozen_min_approved_share"] * m["policy"].sum()))
    fr = fit_frozen_pair(y[pol], preds["V1"][pol], preds[champ][pol], pc["frozen_rate"], n_min)
    out: dict[str, Any] = {"fold": spec.name, "lag_weeks": spec.lag, "protocol": spec.protocol, "champion": champ,
                           "target_rate": pc["frozen_rate"], "policy_rows": int(pol.sum()), **fr}
    d = delong_paired(yo, preds[champ][o], preds["V1"][o], uc["ci_level"])
    out |= {"delong_delta_auc": d["delta"], "delong_ci_low": d["ci_low"], "delong_ci_high": d["ci_high"]}
    wins = sum(1 for r in weekly if r["model"] == champ and r["gini"] > next(x["gini"] for x in weekly if x["model"] == "V1" and x["week"] == r["week"]))
    out["weeks_champion_higher_gini"] = wins
    out["n_weeks"] = len({r["week"] for r in weekly})
    if fr["status"] == "ok":
        for k, cut in (("V1", fr["base_cut"]), ("champion", fr["challenger_cut"])):
            a = apply_cut(preds["V1" if k == "V1" else champ][o], cut)
            out |= {f"{k}_approval_rate": float(a.mean()), f"{k}_approved": int(a.sum()), f"{k}_bads": int(yo[a].sum()),
                    f"{k}_bad_rate": float(yo[a].mean()) if a.any() else None}
            wk = pd.DataFrame({"w": wo, "a": a, "y": yo}).groupby("w").apply(lambda t: t.loc[t["a"], "y"].mean() if t["a"].any() else np.nan,
                                                                              include_groups=False)
            out[f"{k}_weeks_over_policy_limit"] = int((wk > fr["target_bad_rate"]).sum())
        out["approval_gap_vs_target_V1_pp"] = (out["V1_approval_rate"] - pc["frozen_rate"]) * 100
        out["approval_delta_pp"] = (out["champion_approval_rate"] - out["V1_approval_rate"]) * 100       # 冠军 − V1
        out["bads_delta"] = out["champion_bads"] - out["V1_bads"]
        out["bad_rate_delta_pp"] = (out["champion_bad_rate"] - out["V1_bad_rate"]) * 100
    return rows, out, weekly


# 折是时间窗口而非模型：用墨色到浅灰的中性色加不同标记区分，R（历史复查）用虚线
FOLD_STYLE = (("#191919", "o"), ("#4d4d4d", "s"), ("#808080", "^"), ("#a6a6a6", "D"), ("#c8c8c8", "v"), ("#dddddd", "P"))


def _plot(met: pd.DataFrame, pol: pd.DataFrame, lags: list[int], dev: list[str], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    z = pol[pol["lag_weeks"] == 0].set_index("fold")
    folds = [f for f in z.index if f != "O"] + (["O"] if "O" in z.index else [])
    m0 = met[met["lag_weeks"] == 0]
    x = np.arange(len(folds))
    for i, (k, c, lab) in enumerate((("V1", C1, "scorecard V1"), ("champ", C2, "fold champion (GBDT)"))):
        v = [float(m0[(m0["fold"] == f) & ((m0["model"] == "V1") if k == "V1" else m0["is_champion"])]["outer_auc"].iloc[0]) for f in folds]
        axes[0].bar(x + (i - 0.5) * 0.38, v, 0.38, color=c, label=lab)
    axes[0].set_xticks(x, folds)
    lo = float(m0["outer_auc"].min())
    axes[0].set_ylim(max(0.5, lo - 0.05), 1.0)
    axes[0].set(title="Outer-window AUC by fold (lag 0)", ylabel="AUC")
    axes[0].legend(loc="upper left", fontsize=8)
    for ax, (col, title, ylab) in zip(axes[1:], (("approval_gap_vs_target_V1_pp", "Frozen V1 threshold: outer approval − target", "pp"),
                                                 ("calib_gap_pp", "Platt (calib window) mean pred − actual, V2", "pp"))):
        for f, (c, mk) in zip(dev + ["R"], FOLD_STYLE):
            if col == "calib_gap_pp":
                t = met[(met["fold"] == f) & (met["model"] == "V2")].sort_values("lag_weeks")
                vals = (t["outer_platt_mean_pred"] - t["outer_actual"]) * 100
            else:
                t = pol[pol["fold"] == f].sort_values("lag_weeks")
                vals = t[col]
            if len(t):
                ax.plot(t["lag_weeks"], vals, marker=mk, ms=4, lw=1.3, color=c, ls="--" if f == "R" else "-", label=f"fold {f}")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(lags)
        ax.set(title=title, xlabel="assumed label lag (weeks)", ylabel=ylab)
        ax.legend(loc="best", fontsize=7)
    save(fig, out)


def main() -> None:
    ctx = context_from_cli("11 rolling backtest")
    rc, cfg = ctx.cfg["rolling"], ctx.cfg
    with track_stage("11_rolling_backtest", ctx.run_meta):
        for f in ("preds_scorecard.parquet", "preds_gbdt.parquet"):
            assert_fresh(ctx.processed / f, ctx.processed / "features.parquet")
        df, groups, y, week, sp = base_table(ctx)
        yn = y.to_numpy(dtype=float)
        rows_w = pd.Series(1, index=week).groupby(level=0).sum()
        ev_w = pd.Series(yn, index=week).groupby(level=0).sum()
        min_ev, first, last = int(rc["min_window_events"][ctx.mode]), int(week.min()), int(week.max())
        specs = [build_separated(f, tuple(w), ev_w, lag, rc["window_weeks"], min_ev, rc["min_train_weeks"])
                 for lag in rc["label_lags"] for f, w in rc["outer_windows"].items()]
        specs.append(original_fold(first, cfg["split"]["train_max_week"], cfg["split"]["valid_max_week"], last))
        manifest = [s.record(rows_w, ev_w) for s in specs]
        work = ctx.processed / "rolling"
        work.mkdir(parents=True, exist_ok=True)
        metrics, policy, weekly, fold_info, checks = [], [], [], {}, {}

        # ---- 折 O：同一套折内代码在原三段切分上重跑 V1 / V2，必须与主流程逐值一致 ----
        o_spec = specs[-1]
        lr = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")
        gb = pd.read_parquet(ctx.processed / "preds_gbdt.parquet")
        if not (lr["id"].to_numpy() == df[ctx.schema["id"]].to_numpy()).all() or not lr["id"].equals(gb["id"]):
            raise ValueError("主流程预测与特征表行次序不一致")
        t0 = time.perf_counter()
        p_o, info_o = fit_fold(ctx, df, groups, y, week, o_spec, with_v3=False)
        main_groups = load_json(ctx.processed / "feature_groups.json")
        checks["O_screening_equals_main"] = all(info_o["groups"][k] == main_groups[k] for k in ("static", "depth1", "depth2"))
        checks["O_V1_max_abs_diff"] = float(np.max(np.abs(p_o["V1"] - lr["V1"].to_numpy())))
        checks["O_V2_max_abs_diff"] = float(np.max(np.abs(p_o["V2"] - gb["V2"].to_numpy())))
        checks["O_seconds"] = time.perf_counter() - t0
        if not checks["O_screening_equals_main"] or checks["O_V1_max_abs_diff"] > 1e-12 or checks["O_V2_max_abs_diff"] > 1e-12:
            raise ValueError(f"折内代码在原三段切分上没有复现主流程：{checks}")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        champ_o = s4["champion"]
        preds_o = {"V1": lr["V1"].to_numpy(), "V2": gb["V2"].to_numpy(), champ_o: gb[champ_o].to_numpy()}
        r, pol_o, wk = evaluate_fold(o_spec, preds_o, champ_o, yn, week, cfg)
        thr = load_json(ctx.artifacts / "policy_thresholds.json")
        checks["O_frozen_cuts_equal_main"] = bool(pol_o["base_cut"] == thr["base_cut"] and pol_o["challenger_cut"] == thr["challenger_cut"])
        checks["O_champion_auc_equals_main"] = abs(next(x["outer_auc"] for x in r if x["model"] == champ_o) - s4["models"][champ_o]["oot"]["auc"]) < 1e-12
        if not checks["O_frozen_cuts_equal_main"] or not checks["O_champion_auc_equals_main"]:
            raise ValueError(f"折 O 的冻结阈值或冠军 AUC 与主流程不一致：{checks}")
        metrics += r
        policy.append(pol_o)
        weekly += wk
        fold_info["O_lag0"] = {k: v for k, v in info_o.items() if k != "groups"} | {"champion": champ_o, "champion_source": "主流程 04"}
        del p_o, preds_o, lr, gb
        gc.collect()

        # ---- 分开窗口的各折（lag = 0 含 V3；lag > 0 只有 V1 / V2） ----
        for s in specs[:-1]:
            if s.status != "ok":
                print(f"{s.name} lag {s.lag}: 不可估计（{s.reason}）", flush=True)
                continue
            t0 = time.perf_counter()
            p, info = fit_fold(ctx, df, groups, y, week, s, with_v3=s.lag == 0)
            champ = info["champion"]
            r, pol, wk = evaluate_fold(s, p, champ, yn, week, cfg)
            metrics += r
            policy.append(pol)
            weekly += wk
            key = f"{s.name}_lag{s.lag}"
            fold_info[key] = {k: v for k, v in info.items() if k != "groups"}
            save_json({"spec": s.record(rows_w, ev_w), "groups": info["groups"], "gbdt_features": info["gbdt_features"],
                       "depth2_used": info["depth2_decision"]["used"], "champion": champ,
                       "V2_outer_auc": next(x["outer_auc"] for x in r if x["model"] == "V2")}, work / f"{key}.json")
            print(key, "champion", champ, {x["model"]: round(x["outer_auc"], 4) for x in r}, "frozen", pol["status"],
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            del p
            gc.collect()

        met, pdf = pd.DataFrame(metrics), pd.DataFrame(policy)
        pd.DataFrame(manifest).to_csv(ctx.artifacts / "rolling_folds.csv", index=False)
        met.to_csv(ctx.artifacts / "rolling_metrics.csv", index=False)
        pdf.to_csv(ctx.artifacts / "rolling_policy.csv", index=False)
        pd.DataFrame(weekly).to_csv(ctx.artifacts / "rolling_weekly.csv", index=False)
        _plot(met, pdf, rc["label_lags"], rc["development_folds"], ctx.artifacts / "rolling_backtest.png")

        dev = [f for f in rc["development_folds"] if ((pdf["fold"] == f) & (pdf["lag_weeks"] == 0)).any()]
        p0 = pdf[(pdf["lag_weeks"] == 0) & pdf["fold"].isin(dev)]
        lag_tab = []
        for lag in rc["label_lags"]:
            t = met[(met["lag_weeks"] == lag) & met["fold"].isin(dev)]
            q = pdf[(pdf["lag_weeks"] == lag) & pdf["fold"].isin(dev)]
            row = {"lag_weeks": lag, "folds": sorted(t["fold"].unique().tolist())}
            for mdl in rc["lag_models"]:
                u = t[t["model"] == mdl]
                row[mdl] = {"mean_outer_auc": float(u["outer_auc"].mean()) if len(u) else None,
                            "mean_platt_gap_pp": float(((u["outer_platt_mean_pred"] - u["outer_actual"]) * 100).mean()) if len(u) else None}
            row["V1_frozen_mean_approval_gap_pp"] = float(q["approval_gap_vs_target_V1_pp"].mean()) if len(q) else None
            lag_tab.append(row)
        for row in lag_tab:                                               # 相对 lag = 0 的变化（同一批开发折）
            b = lag_tab[0]
            row["change_vs_lag0"] = {f"{mdl}_mean_outer_auc": (row[mdl]["mean_outer_auc"] or np.nan) - (b[mdl]["mean_outer_auc"] or np.nan)
                                     for mdl in rc["lag_models"]} | {
                "V2_mean_platt_gap_pp": (row["V2"]["mean_platt_gap_pp"] or np.nan) - (b["V2"]["mean_platt_gap_pp"] or np.nan),
                "V1_frozen_mean_approval_gap_pp": (row["V1_frozen_mean_approval_gap_pp"] or np.nan) - (b["V1_frozen_mean_approval_gap_pp"] or np.nan)}
        rvo: dict[str, Any] = {}
        if {"R", "O"} <= set(pdf.loc[pdf["lag_weeks"] == 0, "fold"]):     # 同一 77–91：分开窗口（R）vs 原三段切分（O）
            pr, po_ = (pdf[(pdf["fold"] == f) & (pdf["lag_weeks"] == 0)].iloc[0] for f in ("R", "O"))
            mr, mo = (met[(met["fold"] == f) & (met["lag_weeks"] == 0) & met["is_champion"]].iloc[0] for f in ("R", "O"))
            vals = {"champion_outer_auc": (mr["outer_auc"], mo["outer_auc"]),
                    "champion_platt_gap_pp": ((mr["outer_platt_mean_pred"] - mr["outer_actual"]) * 100, (mo["outer_platt_mean_pred"] - mo["outer_actual"]) * 100),
                    "V1_frozen_approval_rate": (pr.get("V1_approval_rate"), po_.get("V1_approval_rate")),
                    "champion_frozen_approval_rate": (pr.get("champion_approval_rate"), po_.get("champion_approval_rate")),
                    "champion_frozen_bad_rate": (pr.get("champion_bad_rate"), po_.get("champion_bad_rate")),
                    "frozen_bads_delta": (pr.get("bads_delta"), po_.get("bads_delta"))}
            rvo = {k: {"R": float(a), "O": float(b), "R_minus_O": float(a - b)} for k, (a, b) in vals.items() if a == a and b == b}
            rvo["champions"] = {"R": str(pr["champion"]), "O": str(po_["champion"])}
        summ = {"config": {k: rc[k] for k in ("outer_windows", "development_folds", "window_weeks", "min_train_weeks", "label_lags", "lag_models", "primary")}
                | {"min_window_events": min_ev, "optuna_trials": ctx.mcfg["optuna_trials"], "frozen_rate": cfg["policy"]["frozen_rate"],
                   "lag_protocol": LAG_PROTOCOL},
                "folds": manifest, "fold_info": fold_info, "checks": checks,
                "primary_lag0": {"folds": dev, "champion_by_fold": dict(zip(p0["fold"], p0["champion"])),
                                 "delta_auc": dict(zip(p0["fold"], p0["delong_delta_auc"])),
                                 "folds_ci_excludes_zero_positive": int((p0["delong_ci_low"] > 0).sum()),
                                 "mean_delta_auc": float(p0["delong_delta_auc"].mean()) if len(p0) else None},
                "lag_sensitivity": lag_tab, "review_vs_original": rvo,
                "notes": ["lag 为假设性总标签延迟，用于敏感性分析，不代表数据集真实的违约观察期与回传延迟",
                          "时间口径为外层截点统一拟合：各内部窗口在外层起点回顾性拟合，lag 只改变历史数据的可用截点，不模拟逐阶段按真实日期部署",
                          "折 R / O 的外层 77–91 已在此前分析中被多次查看，是历史复查，不是新的盲测；结论只看开发折",
                          "折内冠军只在 V2 / V3 中按选模窗 Gini Stability 选择；主流程冠军还比较了 XGBoost 与 CatBoost",
                          "冻结阈值用原始分数（未校准）在策略窗拟合；Platt 校准只在校准窗拟合，二者都不使用外层标签"]}
        ctx.save(summ, "rolling_summary.json")
        print("checks", checks, flush=True)
        print("primary lag0", {f: round(v, 4) for f, v in summ["primary_lag0"]["delta_auc"].items()}, flush=True)


if __name__ == "__main__":
    main()
