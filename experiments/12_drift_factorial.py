"""12 新版漂移治理消融矩阵 D0–D5（P1-3）与“覆盖变化 / 已观测取值变化”拆解。

每折沿用 11 阶段的折定义与折内特征（同一时间与属性规则），全部组使用 LightGBM 默认参数（同 V2），只改变入模特征或样本权重：
  D0 全特征；D1 删除全部漂移特征；D2 只删除缺失率突变（覆盖变化）的漂移特征；
  D3 删除漂移特征后，从允许保留池（非覆盖变化、非系统时间戳）按 D0 的选模窗平均 |SHAP| 放回 K 个；
  D4 与 D3 同样数量、同样来源表构成，随机放回，重复多个种子；D5 全特征 + 时间衰减加权（gamma 只按选模窗 Gini Stability 选择）。
K = 旧 D1 规则（05 对照 D）在该折保留的漂移特征数，用来区分“保留多少”与“怎样选”。漂移判定只看 训练窗 → 选模窗。
编号与 05 的 D1 / D2 无关；原三段切分（折 O）上，D0、D1、D3、D5 必须复现 05 对照 D 的对应方案（本阶段会核对）。

结论只看开发折 A–D 的平均变化，并按 configs 中事先规定的可接受范围判断；R / O 的 77–91 是历史复查。
拆解只在折 O 上做（Train 0–63 → Valid 64–76 / OOT 77–91），描述覆盖、已观测取值与客群内漂移，不据此推断原因。

产物：drift_factorial_v2.csv、drift_factorial_summary.json、drift_decomposition.csv、drift_segments.csv、
drift_segment_outcomes.csv、drift_factorial_v2.png。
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
from src.evaluation.drift import decompose, factorial_arms, identify_drift
from src.evaluation.folds import FoldSpec, base_table, spec_from_record
from src.metrics.risk_metrics import (brier_score, compute_auc, compute_gini_stability, compute_ks, compute_psi,
                                      expected_calibration_error)
from src.models.calibration import PlattCalibrator
from src.models.explain import tree_contributions
from src.models.gbdt_trainer import CategoryEncoder, Fitted, train_lgb
from src.utils.config import RunContext, context_from_cli
from src.utils.plotting import INK, MUTED, save
from src.utils.reproducibility import load_json, track_stage

ARM_LABEL = {"D0": "全特征基准", "D1": "删除全部漂移特征", "D2": "只删除缺失率突变的漂移特征",
             "D3": "删除后按重要度放回 K 个", "D4": "删除后随机放回 K 个（同来源分层）", "D5": "全特征 + 时间衰减加权"}
METRICS = ("outer_auc", "outer_ks", "outer_stability", "outer_slope_a", "outer_psi_vs_train", "outer_platt_brier",
           "outer_platt_ece", "fixed_cut_bad_rate", "fixed_cut_approval_gap_pp")


def evaluate_arm(spec: FoldSpec, arm: str, f: Fitted, p: np.ndarray, y: np.ndarray, week: np.ndarray, cfg: dict[str, Any],
                 extra: dict[str, Any]) -> dict[str, Any]:
    stab, rate = cfg["stability"], cfg["policy"]["frozen_rate"]
    m = {k: spec.mask(week, k) for k in ("train", "select", "calib", "policy", "outer")}
    o, yo = m["outer"], y[m["outer"]]
    so = compute_gini_stability(yo, p[o], week[o], **stab)
    ss = compute_gini_stability(y[m["select"]], p[m["select"]], week[m["select"]], **stab)
    pco = PlattCalibrator().fit(p[m["calib"]], y[m["calib"]]).predict(p[o])
    pp = p[m["policy"]]
    k = max(1, int(round(rate * len(pp))))
    cut = float(np.partition(pp, k - 1)[k - 1])                    # 策略窗上达到目标通过率的阈值，冻结后用于外层
    a = p[o] <= cut
    return {"fold": spec.name, "arm": arm, "family": arm.split("_")[0], "label": ARM_LABEL[arm.split("_")[0]],
            "n_features": len(f.features), "best_iter": f.best_iter, "fit_seconds": f.seconds,
            "select_auc": compute_auc(y[m["select"]], p[m["select"]]), "select_stability": ss["stability_score"],
            "outer_auc": compute_auc(yo, p[o]), "outer_ks": compute_ks(yo, p[o])[0], "outer_stability": so["stability_score"],
            "outer_mean_gini": so["mean_gini"], "outer_slope_a": so["slope_a"], "outer_psi_vs_train": compute_psi(p[m["train"]], p[o])[0],
            "outer_platt_brier": brier_score(yo, pco), "outer_platt_ece": expected_calibration_error(yo, pco)[0],
            "outer_platt_gap_pp": (float(pco.mean()) - float(yo.mean())) * 100,
            "fixed_cut_approval_rate": float(a.mean()), "fixed_cut_approval_gap_pp": (float(a.mean()) - rate) * 100,
            "fixed_cut_bad_rate": float(yo[a].mean()) if a.any() else np.nan, "fixed_cut_bads": int(yo[a].sum()), **extra}


def run_fold(ctx: RunContext, df: pd.DataFrame, y: pd.Series, week: np.ndarray, spec: FoldSpec, feats: list[str],
             n_seeds: int) -> tuple[list[dict], dict[str, Any], pd.DataFrame, np.ndarray]:
    cfg, rounds, ab = ctx.cfg, ctx.mcfg["num_boost_round"], ctx.cfg["ablation"]
    tr, va = spec.mask(week, "train"), spec.mask(week, "select")
    yn = y.to_numpy(dtype=float)
    enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(df.loc[tr, feats], feats)
    x = enc.transform(df, feats)

    def fit(fs: list[str], weight: np.ndarray | None = None) -> Fitted:
        return train_lgb(x.loc[tr, fs], y[tr], x.loc[va, fs], y[va], enc.cats, cfg, rounds, weight=weight, name="lgb_default")

    f0 = fit(feats)
    drift = identify_drift(df, feats, tr, va, week, ab, cfg["leakage"]["missing_rate_jump"])
    rng = np.random.default_rng(cfg["seed"])                       # 同 05：选模窗随机抽样上的平均 |SHAP|
    vix = rng.choice(np.flatnonzero(va), min(ctx.mcfg["shap_rows"], int(va.sum())), replace=False)
    sv, _ = tree_contributions(f0, x.iloc[vix])
    imp = pd.Series(np.abs(sv).mean(axis=0), index=f0.features).reindex(feats).fillna(0.0)
    drift["select_shap"] = drift["feature"].map(imp)
    arms, info = factorial_arms(feats, drift, imp, ab["d1_low_importance_share"], n_seeds, cfg["seed"])
    rows, p0 = [], f0.predict(x)
    rows.append(evaluate_arm(spec, "D0", f0, p0, yn, week, cfg, {}))
    for k, fs in arms.items():
        if k == "D0":
            continue
        f = fit(fs)
        rows.append(evaluate_arm(spec, k, f, f.predict(x), yn, week, cfg, {}))
    tmax, cand = spec.windows["train"][1], {}
    for g in ab["time_decay_gammas"]:
        f = fit(feats, np.exp(-g * (tmax - week[tr])))
        p = f.predict(x)
        cand[g] = (compute_gini_stability(yn[va], p[va], week[va], **cfg["stability"])["stability_score"], f, p)
    g_best = max(cand, key=lambda g: cand[g][0])
    rows.append(evaluate_arm(spec, "D5", cand[g_best][1], cand[g_best][2], yn, week, cfg, {"gamma": g_best}))
    info |= {"gamma_candidates": {str(g): v[0] for g, v in cand.items()}, "gamma_selected": g_best, "drift_features": drift.loc[drift["drift"], "feature"].tolist()}
    del x
    gc.collect()
    return rows, info, drift, p0


def check_against_05(ctx: RunContext, rows: list[dict], info: dict[str, Any]) -> dict[str, Any]:
    """折 O 与 05 对照 D 在同一数据、同一参数下必须给出相同的漂移集合与方案结果。"""
    D = load_json(ctx.artifacts / "ablation_summary.json")["D_drift_governance"]
    sch, r = D["schemes"], {x["arm"]: x for x in rows}
    c = {"drift_set_equal": set(info["drift_features"]) == set(D["dropped"]),
         "D3_equals_old_d1_kept": info["D3_retained"] == D["d1"]["kept_high_importance"],
         "D0_auc_diff": r["D0"]["outer_auc"] - sch["baseline"]["oot"]["auc"],
         "D1_auc_diff": r["D1"]["outer_auc"] - sch["one_cut"]["oot"]["auc"],
         "gamma_equal": r["D5"]["gamma"] == D["d2"]["selected_gamma"]}
    if D["d1"]["n_dropped"] == len(D["dropped"]) - len(D["d1"]["kept_high_importance"]):   # 旧 D1 未额外剔除非漂移的系统时间戳
        c["D3_auc_diff"] = r["D3"]["outer_auc"] - sch["d1_tiered"]["oot"]["auc"]
    if c["gamma_equal"]:
        c["D5_auc_diff"] = r["D5"]["outer_auc"] - sch["d2_time_decay"]["oot"]["auc"]
    bad = [k for k, v in c.items() if (isinstance(v, bool) and not v) or (isinstance(v, float) and abs(v) > 1e-12)]
    if bad:
        raise ValueError(f"折 O 没有复现 05 对照 D：{bad}；{c}")
    return c


def decomposition(ctx: RunContext, df: pd.DataFrame, y: pd.Series, week: np.ndarray, spec: FoldSpec, drift_feats: list[str],
                  p0: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """只在折 O 上：覆盖差异、已观测取值漂移、客群内漂移，以及各客群的样本数、违约数、AUC 与校准误差。"""
    dc, cfg = ctx.cfg["drift_factorial"], ctx.cfg
    periods = {"train": spec.mask(week, "train"), "valid": spec.mask(week, "select"), "oot": spec.mask(week, "outer")}
    amt = ctx.schema.get("amount")
    seg: dict[str, np.ndarray] = {}
    for cnt, name in (("APP_CNT", "applprev"), ("CBA_CNT", "bureau_a")):
        if cnt in df.columns:
            has = df[cnt].notna().to_numpy()
            seg[f"{name}=yes"], seg[f"{name}=no"] = has, ~has
    if amt in df.columns:
        a = df[amt].to_numpy(dtype=float)
        q = np.nanquantile(a[periods["train"]], [0.25, 0.5, 0.75])          # 切点只来自 Train
        b = np.where(np.isnan(a), -1, np.searchsorted(q, a, side="right"))
        for i in range(4):
            seg[f"amount_q{i + 1}"] = b == i
    dec, segs = decompose(df, drift_feats, periods, seg, dc["decomposition_min_rows"])
    lo, hi = dc["csi_levels"]
    jump = ctx.cfg["leakage"]["missing_rate_jump"]

    def level(v: float) -> str:
        return "not_estimable" if v != v else ("lt_0.10" if v < lo else ("0.10_0.25" if v <= hi else "gt_0.25"))

    for p in ("valid", "oot"):
        dec[f"coverage_shift_{p}"] = dec[f"coverage_delta_{p}"].abs() > jump
        dec[f"observed_level_{p}"] = dec[f"csi_observed_{p}"].map(level)
    out_rows = []
    yn = y.to_numpy(dtype=float)
    for g, gm in {"all": np.ones(len(df), bool), **seg}.items():
        for p in ("train", "valid", "oot"):
            mm = periods[p] & gm
            if mm.sum() == 0:
                continue
            yy, pp = yn[mm], p0[mm]
            ev = p != "train"                                              # Train 是拟合数据，只列样本构成，不评估模型
            out_rows.append({"segment": g, "period": p, "rows": int(mm.sum()), "events": int(yy.sum()),
                             "share_of_period": float(mm.sum() / periods[p].sum()), "actual": float(yy.mean()),
                             "D0_mean_pred": float(pp.mean()) if ev else np.nan,
                             "D0_gap_pp": (float(pp.mean()) - float(yy.mean())) * 100 if ev else np.nan,
                             "D0_auc": compute_auc(yy, pp) if ev and 0 < yy.sum() < len(yy) else np.nan})
    so = pd.DataFrame(out_rows)
    ct = {p: pd.crosstab(dec[f"coverage_shift_{p}"], dec[f"observed_level_{p}"]).to_dict() for p in ("valid", "oot")}
    sv = segs[(segs["period"] == "valid")].groupby("feature")["csi_observed"].max()
    overall = dec.set_index("feature")["csi_observed_valid"]
    explained = [f for f in overall.index if overall[f] == overall[f] and overall[f] > hi and sv.get(f, np.nan) == sv.get(f, np.nan) and sv[f] < lo]
    summ = {"n_features": len(dec), "segments": list(seg), "coverage_jump_threshold": jump, "csi_levels": [lo, hi],
            "crosstab_coverage_shift_x_observed_level": {p: {str(k): {str(i): int(n) for i, n in v.items()} for k, v in t.items()} for p, t in ct.items()},
            "n_observed_gt_hi_valid": int((dec["csi_observed_valid"] > hi).sum()),
            "n_not_estimable_valid": int(dec["csi_observed_valid"].isna().sum()),
            "n_coverage_shift_valid": int(dec["coverage_shift_valid"].sum()),
            "features_drift_gone_within_every_segment_valid": explained,
            "by_source": dec.groupby("source").size().astype(int).to_dict()}
    return dec, segs, so, summ


def _plot(fac: pd.DataFrame, dev: list[str], out: Path) -> None:
    fam = ["D1", "D2", "D3", "D4", "D5"]
    base = fac[fac["arm"] == "D0"].set_index("fold")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title) in zip(axes, (("outer_auc", "Δ outer AUC vs D0"), ("outer_stability", "Δ outer Gini Stability vs D0"),
                                       ("outer_psi_vs_train", "Δ score PSI (train → outer) vs D0"))):
        for i, a in enumerate(fam):
            t = fac[(fac["family"] == a) & fac["fold"].isin(dev)]
            d = t[col].to_numpy() - base.loc[t["fold"], col].to_numpy()
            ax.scatter(np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)) if len(d) > 1 else [i], d, s=12, color=MUTED, zorder=2)
            means = t.assign(d=d).groupby("fold")["d"].mean()
            ax.plot([i - 0.25, i + 0.25], [means.mean()] * 2, color=INK, lw=2.2, zorder=3)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(len(fam)), fam)
        ax.set(title=title, xlabel="arm (dots = folds / seeds, bar = mean over development folds)")
    save(fig, out)


def main() -> None:
    ctx = context_from_cli("12 drift factorial")
    rc, dc = ctx.cfg["rolling"], ctx.cfg["drift_factorial"]
    with track_stage("12_drift_factorial", ctx.run_meta):
        assert_fresh(ctx.artifacts / "rolling_folds.csv", ctx.processed / "features.parquet")
        assert_fresh(ctx.artifacts / "ablation_summary.json", ctx.processed / "features.parquet")
        df, groups, y, week, sp = base_table(ctx)
        man = pd.read_csv(ctx.artifacts / "rolling_folds.csv")
        man = man[(man["lag_weeks"] == 0) & (man["status"] == "ok")]
        n_seeds = int(dc["d4_seeds"][ctx.mode])
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        rows, infos, checks = [], {}, {}
        for r in man.to_dict("records"):
            spec = spec_from_record(r)
            if spec.protocol == "original":
                g = load_json(ctx.processed / "feature_groups.json")
                feats = g["static"] + g["depth1"] + (g["depth2"] if s4["depth2_decision"]["used"] else [])
            else:
                fj = ctx.processed / "rolling" / f"{spec.name}_lag0.json"
                assert_fresh(fj, ctx.processed / "features.parquet")
                fi = load_json(fj)
                feats = fi["gbdt_features"]
            t0 = time.perf_counter()
            rr, info, drift, p0 = run_fold(ctx, df, y, week, spec, feats, n_seeds)
            d0 = next(x for x in rr if x["arm"] == "D0")
            if spec.protocol == "original":
                checks["O"] = check_against_05(ctx, rr, info)
                dec, segs, so, dsum = decomposition(ctx, df, y, week, spec, info["drift_features"], p0)
                dec.to_csv(ctx.artifacts / "drift_decomposition.csv", index=False)
                segs.to_csv(ctx.artifacts / "drift_segments.csv", index=False)
                so.to_csv(ctx.artifacts / "drift_segment_outcomes.csv", index=False)
            else:
                checks[spec.name] = {"D0_equals_rolling_V2_auc": d0["outer_auc"] == fi["V2_outer_auc"]}
                if not checks[spec.name]["D0_equals_rolling_V2_auc"]:
                    raise ValueError(f"{spec.name}：D0 与 11 阶段同折 V2 的外层 AUC 不一致")
            rows += rr
            infos[spec.name] = {k: v for k, v in info.items() if k != "drift_features"} | {"n_drift": len(info["drift_features"])}
            print(spec.name, {x["arm"]: round(x["outer_auc"], 4) for x in rr}, "K", info["K"], "drift", info["n_drift"],
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            del p0
            gc.collect()
        fac = pd.DataFrame(rows)
        fac.to_csv(ctx.artifacts / "drift_factorial_v2.csv", index=False)
        dev = [f for f in rc["development_folds"] if f in set(fac["fold"])]
        base = fac[fac["arm"] == "D0"].set_index("fold")
        acc, decisions = dc["acceptable"], {}
        for a in ("D1", "D2", "D3", "D4", "D5"):
            t = fac[(fac["family"] == a) & fac["fold"].isin(dev)]
            per = t.groupby("fold")[list(METRICS)].mean()                 # D4 先在种子内平均
            dl = per - base.loc[per.index, list(METRICS)]
            mean = dl.mean()
            ok = bool(mean["outer_psi_vs_train"] < 0 and mean["outer_auc"] >= -acc["max_auc_loss"]
                      and mean["outer_stability"] >= -acc["max_stability_loss"])
            decisions[a] = {"folds": dev, "mean_delta": {k: float(v) for k, v in mean.items()},
                            "per_fold_delta": {f: {k: float(v) for k, v in dl.loc[f].items()} for f in dl.index},
                            "folds_psi_down": int((dl["outer_psi_vs_train"] < 0).sum()),
                            "folds_auc_within_loss": int((dl["outer_auc"] >= -acc["max_auc_loss"]).sum()),
                            "folds_stability_within_loss": int((dl["outer_stability"] >= -acc["max_stability_loss"]).sum()),
                            "acceptable_stability_improvement": ok}
            if a == "D4":
                for k, name in (("outer_auc", "auc"), ("outer_stability", "stability"), ("outer_psi_vs_train", "psi")):
                    sd = t[k].to_numpy() - base.loc[t["fold"], k].to_numpy()        # 各开发折、各种子相对 D0
                    decisions[a][f"seed_delta_{name}_range"] = [float(sd.min()), float(sd.max())]
                d3 = fac[(fac["family"] == "D3") & fac["fold"].isin(dev)].set_index("fold")
                d4m = t.groupby("fold")[["outer_auc", "outer_stability", "outer_psi_vs_train"]].mean()
                same = [f for f in d4m.index if infos[f]["D4_identical_to_D3"]]   # 特征集合相同：不计入高低比较
                diff = (d3.loc[d4m.index, "outer_auc"] - d4m["outer_auc"]).drop(same)
                dd = d3.loc[d4m.index, list(d4m.columns)] - d4m
                cmp_ = [f for f in d4m.index if f not in same]
                # 两种分母都给出：全部开发折（特征集合相同的折差值为 0）与只算有区分度的折
                decisions["D3_minus_D4"] = {k: float(dd[k].mean()) for k in d4m.columns} | {
                    "comparable_mean": {k: float(dd.loc[cmp_, k].mean()) if cmp_ else None for k in d4m.columns},
                    "n_folds": len(d4m.index), "n_folds_comparable": len(cmp_),
                    "folds_D3_auc_higher": int((diff > 0).sum()), "folds_D3_auc_lower": int((diff < 0).sum()),
                    "folds_identical_sets": same, "folds": list(d4m.index)}
        _plot(fac, dev, ctx.artifacts / "drift_factorial_v2.png")
        ctx.save({"config": dc | {"d4_seeds": n_seeds, "time_decay_gammas": ctx.cfg["ablation"]["time_decay_gammas"],
                                  "csi_threshold": ctx.cfg["ablation"]["csi_threshold"], "weekly_psi_threshold": ctx.cfg["ablation"]["weekly_psi_threshold"]},
                  "arms": ARM_LABEL, "development_folds": dev, "fold_info": infos, "checks": checks, "decisions": decisions,
                  "decomposition": dsum if "O" in checks else None,
                  "notes": ["所有组使用 LightGBM 默认参数与同一折内特征；D4 与 D3 保留数量和来源表构成相同",
                            "漂移判定、重要度与 gamma 选择只用训练窗与选模窗；外层回放只做事后评估",
                            "拆解是描述性的：覆盖变化、客群构成变化、采集或记录方式改变都可能产生相同表现，不能据此确定原因",
                            "折 R / O 的 77–91 已被多次查看，是历史复查；可接受性只按开发折判断"]}, "drift_factorial_summary.json")
        print("checks", checks, flush=True)
        print("decisions", {a: (round(v["mean_delta"]["outer_auc"], 4), round(v["mean_delta"]["outer_stability"], 4),
                                round(v["mean_delta"]["outer_psi_vs_train"], 4), v["acceptable_stability_improvement"])
                            for a, v in decisions.items() if a.startswith("D") and "mean_delta" in v}, flush=True)


if __name__ == "__main__":
    main()
