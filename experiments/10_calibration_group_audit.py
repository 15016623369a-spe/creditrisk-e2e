"""阶段 10（P1-4）：分群校准、误拒率与阈值附近损益。除 scale_pos_weight 对照外只用已落盘预测。

符号（全文统一）：违约为正类、拒绝为“预测正类”。
  误拒率 = P(拒绝 | 未违约, 组)；风险拦截率 = P(拒绝 | 违约, 组)；通过率 = P(批准 | 组)。
校准器（Platt / Isotonic）只在 Valid 上拟合，固定后用于 OOT（与 06 相同）。
性别列只用于事后审计：不进入任何特征、模型、校准器或阈值；群体通过率或校准差异不能直接推出法律合规结论。
区间：比例用 Wilson 区间（假设申请之间独立）；组间差值用按连续周的移动块自助法（与 09 相同的块长与种子）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh, load_model_data
from src.data.loader import load_audit_group
from src.metrics.risk_metrics import (brier_score, calibration_intercept_slope, compute_auc, expected_calibration_error)
from src.metrics.uncertainty import QuotaStats, block_multiplicities, percentile_ci, wilson_ci
from src.models.calibration import IsotonicCalibrator, PlattCalibrator
from src.models.gbdt_trainer import fit_lgb_on
from src.policy.threshold_policy import apply_cut, approve_top, loan_profit
from src.utils.config import RunContext, context_from_cli
from src.utils.plotting import C3, INK, MUTED, save
from src.utils.reproducibility import load_json, track_stage

CALS = ("raw", "platt", "isotonic")


def _rate_row(k: float, n: float) -> dict[str, float]:
    lo, hi = wilson_ci(k, n)
    return {"rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi}


def group_calibration(y: np.ndarray, probs: dict[str, np.ndarray], grp: np.ndarray, widx: np.ndarray, M: np.ndarray,
                      level: float) -> tuple[list[dict], list[dict]]:
    """每组 × 校准器：样本量、事件数、实际违约率（Wilson）、平均预测、差距（平均预测 − 实际，按周分块区间）、Brier、ECE、校准截距/斜率。
    另给出组间差距之差（F − M 等，按周分块区间）。"""
    K = M.shape[1]
    groups = ["all", *sorted({g for g in grp if g != "missing"}), *(["missing"] if (grp == "missing").any() else [])]
    rows, gaps, gap_draws = [], [], {}
    for cal, p in probs.items():
        for g in groups:
            m = np.ones(len(y), bool) if g == "all" else grp == g
            if m.sum() == 0:
                continue
            n_k = np.bincount(widx[m], minlength=K).astype(float)
            e_k = np.bincount(widx[m], weights=y[m], minlength=K)
            p_k = np.bincount(widx[m], weights=p[m], minlength=K)
            d = (M @ p_k - M @ e_k) / (M @ n_k)
            gap_draws[(cal, g)] = d
            ci = percentile_ci(d, level)
            a = _rate_row(y[m].sum(), m.sum())
            ece, _ = expected_calibration_error(y[m], p[m], 10, "quantile")
            cs = calibration_intercept_slope(y[m], p[m]) if cal != "isotonic" and 0 < y[m].sum() < m.sum() else {}   # Isotonic 阶梯输出含 0，logit 后不宜估斜率
            rows.append({"calibrator": cal, "group": g, "n": int(m.sum()), "events": int(y[m].sum()), "actual": a["rate"],
                         "actual_ci_low": a["ci_low"], "actual_ci_high": a["ci_high"], "mean_pred": float(p[m].mean()),
                         "gap": float(p[m].mean() - y[m].mean()), "gap_ci_low": ci["ci_low"], "gap_ci_high": ci["ci_high"],
                         "brier": brier_score(y[m], p[m]), "ece_quantile": ece,
                         "calibration_intercept": cs.get("calibration_intercept"), "calibration_slope": cs.get("calibration_slope")})
        named = [g for g in groups if g not in ("all", "missing")]
        for i, ga in enumerate(named):
            for gb in named[i + 1:]:
                r = {x["group"]: x for x in rows if x["calibrator"] == cal}
                ci = percentile_ci(gap_draws[(cal, ga)] - gap_draws[(cal, gb)], level)
                gaps.append({"policy": "calibration", "calibrator": cal, "metric": "calibration_gap", "group_a": ga, "group_b": gb,
                             "estimate": r[ga]["gap"] - r[gb]["gap"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
    return rows, gaps


def same_risk_bins(y: np.ndarray, p: np.ndarray, grp: np.ndarray, n_bins: int) -> tuple[list[dict], dict[str, Any]]:
    """按 OOT 上校准概率等频分箱（全体样本定边界），箱内分组比较实际违约率。"""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    b = np.searchsorted(edges, p, side="right")
    rows = []
    named = sorted({g for g in grp if g != "missing"})
    for k in range(len(edges) + 1):
        for g in named:
            m = (b == k) & (grp == g)
            if not m.any():
                continue
            a = _rate_row(y[m].sum(), m.sum())
            rows.append({"bin": k + 1, "group": g, "n": int(m.sum()), "events": int(y[m].sum()), "mean_pred": float(p[m].mean()),
                         "actual": a["rate"], "actual_ci_low": a["ci_low"], "actual_ci_high": a["ci_high"]})
    t = pd.DataFrame(rows)
    summ: dict[str, Any] = {"n_bins": int(len(edges) + 1)}
    if len(named) == 2 and len(t):
        w = t.pivot(index="bin", columns="group", values="actual").dropna()
        ga, gb = named
        summ |= {"group_a": ga, "group_b": gb, "bins_compared": int(len(w)), "bins_a_lower_actual": int((w[ga] < w[gb]).sum()),
                 "bins_a_higher_actual": int((w[ga] > w[gb]).sum())}
        # 间接标准化：若组 a 在每个风险箱内的违约率与组 b 相同，组 a 应有的违约笔数
        tb = t.set_index(["bin", "group"])
        exp_a = sum(tb.loc[(k, ga), "n"] * tb.loc[(k, gb), "events"] / tb.loc[(k, gb), "n"] for k in w.index)
        obs_a = sum(tb.loc[(k, ga), "events"] for k in w.index)
        summ |= {"observed_events_a": int(obs_a), "expected_events_a_at_b_rates": float(exp_a),
                 "observed_to_expected_a": float(obs_a / exp_a) if exp_a else None}
    return rows, summ


def error_rates(y: np.ndarray, decisions: dict[tuple[str, str], np.ndarray], grp: np.ndarray, widx: np.ndarray, M: np.ndarray,
                quota_scores: dict[str, np.ndarray], quota_rate: float, level: float) -> tuple[list[dict], list[dict]]:
    """各策略 × 模型 × 组：通过率、误拒率、风险拦截率（含分母与 Wilson 区间）；组间差值的按周分块区间。
    整段固定配额在每个重采样样本内重新排名；冻结阈值与 EV 策略的阈值固定。"""
    K = M.shape[1]
    named = sorted({g for g in grp if g != "missing"})
    groups = ["all", *named, *(["missing"] if (grp == "missing").any() else [])]
    rows, gaps = [], []
    for (pol, model), ap in decisions.items():
        res: dict[str, dict[str, np.ndarray]] = {}
        if pol == "quota":
            cols = {}
            for g in named:
                mg = (grp == g).astype(float)
                cols |= {f"{g}_appr": mg, f"{g}_appr_good": mg * (1 - y), f"{g}_appr_bad": mg * y}
            q = QuotaStats(quota_scores[model], widx, cols).counts(M, quota_rate)
        for g in groups:
            m = np.ones(len(y), bool) if g == "all" else grp == g
            good, bad = m & (y == 0), m & (y == 1)
            ar, fr, rc = _rate_row(ap[m].sum(), m.sum()), _rate_row((~ap[good]).sum(), good.sum()), _rate_row((~ap[bad]).sum(), bad.sum())
            rows.append({"policy": pol, "model": model, "group": g, "n": int(m.sum()), "n_good": int(good.sum()), "n_bad": int(bad.sum()),
                         "approved": int(ap[m].sum()), "approval_rate": ar["rate"], "approval_ci_low": ar["ci_low"], "approval_ci_high": ar["ci_high"],
                         "false_reject_rate": fr["rate"], "false_reject_ci_low": fr["ci_low"], "false_reject_ci_high": fr["ci_high"],
                         "risk_capture_rate": rc["rate"], "risk_capture_ci_low": rc["ci_low"], "risk_capture_ci_high": rc["ci_high"],
                         "approved_bad_rate": float(y[m & ap].mean()) if (m & ap).any() else None})
            if g in named:
                n_k = M @ np.bincount(widx[m], minlength=K).astype(float)
                g_k = M @ np.bincount(widx[good], minlength=K).astype(float)
                b_k = M @ np.bincount(widx[bad], minlength=K).astype(float)
                if pol == "quota":
                    a_, ag, ab = q[f"{g}_appr"], q[f"{g}_appr_good"], q[f"{g}_appr_bad"]
                else:
                    a_ = M @ np.bincount(widx[m], weights=ap[m].astype(float), minlength=K)
                    ag = M @ np.bincount(widx[good], weights=ap[good].astype(float), minlength=K)
                    ab = M @ np.bincount(widx[bad], weights=ap[bad].astype(float), minlength=K)
                res[g] = {"approval_rate": a_ / n_k, "false_reject_rate": 1 - ag / g_k, "risk_capture_rate": 1 - ab / b_k}
        r = {x["group"]: x for x in rows if x["policy"] == pol and x["model"] == model}
        for i, ga in enumerate(named):
            for gb in named[i + 1:]:
                for met in ("approval_rate", "false_reject_rate", "risk_capture_rate"):
                    ci = percentile_ci(res[ga][met] - res[gb][met], level)
                    gaps.append({"policy": pol, "model": model, "metric": met, "group_a": ga, "group_b": gb,
                                 "estimate": r[ga][met] - r[gb][met], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
                lo, hi = sorted((r[ga]["approval_rate"], r[gb]["approval_rate"]))
                gaps.append({"policy": pol, "model": model, "metric": "disparate_impact_ratio", "group_a": ga, "group_b": gb,
                             "estimate": lo / hi if hi else None, "ci_low": None, "ci_high": None})
    return rows, gaps


def economics(y: np.ndarray, amount: np.ndarray, decisions: dict[tuple[str, str], np.ndarray], r: float, lgd: float, ead: float) -> list[dict]:
    """每种策略的单位经济：批准金额、利息收入（好客 × r）、损失（坏客 × EAD × LGD）与模拟利润；以数据集金额单位表示。"""
    out = []
    for (pol, model), ap in decisions.items():
        good, bad = ap & (y == 0), ap & (y == 1)
        inc, loss = float((amount[good] * r).sum()), float((amount[bad] * ead * lgd).sum())
        out.append({"policy": pol, "model": model, "n_applications": int(len(y)), "approved": int(ap.sum()), "approval_rate": float(ap.mean()),
                    "bads": int(bad.sum()), "bad_rate": float(y[ap].mean()) if ap.any() else None, "approved_amount": float(amount[ap].sum()),
                    "interest_income": inc, "loss": loss, "profit": inc - loss, "profit_per_application": (inc - loss) / len(y),
                    "profit_per_approved": (inc - loss) / ap.sum() if ap.any() else None})
    return out


def breakeven_bands(y: np.ndarray, amount: np.ndarray, p: np.ndarray, p_iso: np.ndarray, p_star: float, mult: list[float],
                    r: float, lgd: float, ead: float) -> list[dict]:
    """盈亏平衡概率 p* 附近事先规定的分段（p* 的倍数），每段：申请数、违约数、平均预测、实际违约率（Wilson）、
    金额加权实际违约率与“全部批准”时的模拟利润。分段在看结果之前写入配置。"""
    edges = [0.0, *[m * p_star for m in mult], 1.0 + 1e-12]
    lab = ["0", *[f"{m:g}p*" for m in mult], "1"]
    prof = loan_profit(y, amount, r, lgd, ead)
    out = []
    for i in range(len(edges) - 1):
        m = (p >= edges[i]) & (p < edges[i + 1])
        if not m.any():
            continue
        a = _rate_row(y[m].sum(), m.sum())
        out.append({"band": f"[{lab[i]}, {lab[i + 1]})", "p_low": edges[i], "p_high": min(edges[i + 1], 1.0),
                    "ev_decision": "approve" if edges[i + 1] <= p_star + 1e-15 else "reject",
                    "n": int(m.sum()), "events": int(y[m].sum()), "mean_pred_platt": float(p[m].mean()), "mean_pred_isotonic": float(p_iso[m].mean()),
                    "actual": a["rate"], "actual_ci_low": a["ci_low"], "actual_ci_high": a["ci_high"],
                    "amount_weighted_actual": float((amount[m] * y[m]).sum() / amount[m].sum()), "amount": float(amount[m].sum()),
                    "profit_if_approved": float(prof[m].sum()), "profit_per_application": float(prof[m].mean())})
    return out


def spw_experiment(ctx: RunContext, champ: str, s4: dict[str, Any], spw_ref: float, stored: np.ndarray) -> dict[str, Any]:
    """固定冠军 LightGBM 的特征与其余参数，只改 scale_pos_weight：原值 vs 对照值，各自重训后比较原始概率与两种校准路径。"""
    meta_p = ctx.processed / "models" / f"{champ}.meta.json"
    if s4["models"][champ]["model"] not in ("lgb_default", "lgb_tuned") or not meta_p.exists():
        return {"skipped": f"冠军 {champ} 不是 LightGBM 或缺少模型元数据，跳过 scale_pos_weight 对照"}
    meta = load_json(meta_p)
    params = dict(s4["tuning"]["best_params"]) if champ == "V3" else {}
    orig = float(params.get("scale_pos_weight", 1.0))
    if abs(orig - spw_ref) < 1e-12:
        return {"skipped": f"冠军的 scale_pos_weight 已等于对照值 {spw_ref}"}
    d = load_model_data(ctx)
    split, yv = d.df["split"], d.df["y"].to_numpy(dtype=float)
    tr, va, oo = (split == "train").to_numpy(), (split == "valid").to_numpy(), (split == "oot").to_numpy()
    rows, preds = [], {}
    for tag, spw in (("original", orig), ("reference", spw_ref)):
        pr, f = fit_lgb_on(d.df, meta["features"], split, ctx.cfg, ctx.mcfg["num_boost_round"], params | {"scale_pos_weight": spw})
        preds[tag] = pr
        cal = {"raw": None, "platt": PlattCalibrator().fit(pr[va], yv[va]), "isotonic": IsotonicCalibrator().fit(pr[va], yv[va])}
        for name, c in cal.items():
            ph = pr[oo] if c is None else c.predict(pr[oo])
            cs = calibration_intercept_slope(yv[oo], ph) if name != "isotonic" else {}
            rows.append({"variant": tag, "scale_pos_weight": spw, "best_iter": f.best_iter, "calibrator": name,
                         "oot_auc": compute_auc(yv[oo], pr[oo]),
                         "train_mean_pred": float((pr[tr] if c is None else c.predict(pr[tr])).mean()), "train_actual": float(yv[tr].mean()),
                         "valid_mean_pred": float((pr[va] if c is None else c.predict(pr[va])).mean()), "valid_actual": float(yv[va].mean()),
                         "oot_mean_pred": float(ph.mean()), "oot_actual": float(yv[oo].mean()), "oot_brier": brier_score(yv[oo], ph),
                         "oot_ece_quantile": expected_calibration_error(yv[oo], ph, 10, "quantile")[0],
                         "oot_ece_uniform": expected_calibration_error(yv[oo], ph, 10, "uniform")[0],
                         "oot_calibration_intercept": cs.get("calibration_intercept"), "oot_calibration_slope": cs.get("calibration_slope")})
    rep = float(np.abs(preds["original"][oo] - stored).max())
    return {"champion": champ, "features": len(meta["features"]), "original_spw": orig, "reference_spw": spw_ref, "rows": rows,
            "reproduction_max_abs_diff_oot": rep,
            "note": "两次重训只差 scale_pos_weight；original 与 04 落盘预测的最大绝对差记录在 reproduction_max_abs_diff_oot"}


def _plot(bins: pd.DataFrame, bands: pd.DataFrame, p_star: float, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    # C1/C2 固定表示评分卡/GBDT，分组不用；分组色只在左图出现，右图的预测/实际用中性灰/墨色，避免同色异义
    for g, c in zip(sorted(bins["group"].unique()), (C3, "#6a4ce2", "#f2a600")):
        t = bins[bins["group"] == g]
        ax.errorbar(t["mean_pred"] * 100, t["actual"] * 100, yerr=np.clip([(t["actual"] - t["actual_ci_low"]) * 100, (t["actual_ci_high"] - t["actual"]) * 100], 0, None),   # Wilson 区间含点估计，截掉浮点误差
                    fmt="o-", color=c, ms=4, lw=1.5, capsize=2, label=f"group {g}")
    hi = float(max(bins["mean_pred"].max(), bins["actual_ci_high"].max())) * 100
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1, ls="--", label="perfect calibration")
    ax.set(title="Same-risk bins on OOT (Platt-calibrated champion, deciles)", xlabel="Mean predicted default rate (%)",
           ylabel="Observed default rate (%) with 95% Wilson CI")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    x = np.arange(len(bands))
    ax.bar(x - 0.2, bands["mean_pred_platt"] * 100, 0.4, color="#cfcfcf", label="mean Platt prediction")
    ax.errorbar(x + 0.2, bands["actual"] * 100, yerr=np.clip([(bands["actual"] - bands["actual_ci_low"]) * 100, (bands["actual_ci_high"] - bands["actual"]) * 100], 0, None),
                fmt="s", color=INK, ms=5, capsize=3, label="observed (95% Wilson CI)")
    ax.axhline(p_star * 100, color=MUTED, lw=1, ls="--", label=f"break-even p* = {p_star:.2%}")
    ax.set_xticks(x, bands["band"], rotation=30, ha="right", fontsize=8)
    ax.set(title="Bands around the break-even probability (pre-specified)", ylabel="Default rate (%)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out)


def main() -> None:
    ctx = context_from_cli("10 calibration & group audit")
    ca, uc, pc, seed = ctx.cfg["calibration_audit"], ctx.cfg["uncertainty"], ctx.cfg["policy"], ctx.cfg["seed"]
    level, n_boot = uc["ci_level"], int(uc["n_boot"][ctx.mode])
    with track_stage("10_calibration_group_audit", ctx.run_meta):
        for f in ("preds_scorecard.parquet", "preds_gbdt.parquet"):
            assert_fresh(ctx.processed / f, ctx.processed / "features.parquet")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        champ = s4["champion"]
        lr = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")
        gb = pd.read_parquet(ctx.processed / "preds_gbdt.parquet")
        if not lr["id"].equals(gb["id"]):
            raise ValueError("两份预测的样本次序不一致")
        sc = {"V1": lr["V1"].to_numpy(float), champ: gb[champ].to_numpy(float)}
        va, oo = (lr["split"] == "valid").to_numpy(), (lr["split"] == "oot").to_numpy()
        y, yv = lr.loc[oo, "y"].to_numpy(float), lr.loc[va, "y"].to_numpy(float)
        amount, week = lr.loc[oo, "amount"].to_numpy(float), lr.loc[oo, "week"].to_numpy()
        weeks = np.unique(week)
        widx = np.searchsorted(weeks, week)
        M = block_multiplicities(len(weeks), uc["main_block_weeks"], n_boot, seed)
        # 校准器只在 Valid 上拟合（与 06 相同），核对 OOT 平均预测与 calibration_metrics.csv 一致
        cal = {m: {"raw": sc[m][oo], "platt": PlattCalibrator().fit(sc[m][va], yv).predict(sc[m][oo]),
                   "isotonic": IsotonicCalibrator().fit(sc[m][va], yv).predict(sc[m][oo])} for m in sc}
        cm = pd.read_csv(ctx.artifacts / "calibration_metrics.csv").set_index(["model", "calibrator"])["oot_mean_pred"]
        for m, key in (("V1", "lr"), (champ, "gbdt")):
            for c in CALS:
                if abs(cal[m][c].mean() - cm[(key, c)]) > 1e-12:
                    raise ValueError(f"{m}/{c} 的 OOT 平均预测与 calibration_metrics.csv 不一致")
        p_star = pc["interest_rate"] / (pc["interest_rate"] + pc["ead"] * pc["lgd"])
        thr = load_json(ctx.artifacts / "policy_thresholds.json")
        decisions = {("quota", m): approve_top(sc[m][oo], uc["quota_rate"]) for m in sc}
        if thr.get("challenger_cut") is not None:
            decisions |= {("frozen", "V1"): apply_cut(sc["V1"][oo], thr["base_cut"]), ("frozen", champ): apply_cut(sc[champ][oo], thr["challenger_cut"])}
        decisions |= {("ev_platt", m): cal[m]["platt"] < p_star for m in sc}
        eco = economics(y, amount, decisions, pc["interest_rate"], pc["lgd"], pc["ead"])
        po = load_json(ctx.artifacts / "policy_summary.json")                   # EV 策略与 06 的 B_ev_platt 结果一致
        for r_ in po["ev_decision"]["base_case"]:
            if r_["strategy"] == "B_ev_platt":
                e = next(x for x in eco if x["policy"] == "ev_platt" and x["model"] == ("V1" if r_["model"] == "lr" else champ))
                if abs(e["profit"] - r_["oot_profit"]) > 1e-3 * max(1.0, abs(r_["oot_profit"])) or abs(e["approval_rate"] - r_["oot_approval"]) > 1e-12:
                    raise ValueError("EV 策略的 OOT 利润或通过率与 policy_summary.json 不一致")
        bands = breakeven_bands(y, amount, cal[champ]["platt"], cal[champ]["isotonic"], p_star, ca["breakeven_multipliers"],
                                pc["interest_rate"], pc["lgd"], pc["ead"])
        wk = pd.DataFrame({"week": week, "y": y, **{c: cal[champ][c] for c in CALS}}).groupby("week").agg(
            n=("y", "size"), actual=("y", "mean"), **{f"mean_{c}": (c, "mean") for c in CALS}).reset_index()
        out: dict[str, Any] = {"champion": champ, "p_star": p_star, "assumptions": {"interest_rate": pc["interest_rate"], "lgd": pc["lgd"], "ead": pc["ead"]},
                               "bootstrap": {"block_weeks": uc["main_block_weeks"], "n_boot": n_boot, "seed": seed},
                               "weekly_overprediction": {c: int((wk[f"mean_{c}"] > wk["actual"]).sum()) for c in CALS} | {"n_weeks": int(len(wk))}}
        if ctx.dataset == "home_credit_2024":
            raw_g = load_audit_group(ctx, lr.loc[oo, "id"])
            grp = np.array([g if isinstance(g, str) else "missing" for g in raw_g], dtype=object)
            gc_rows, gc_gaps = group_calibration(y, {c: cal[champ][c] for c in CALS}, grp, widx, M, level)
            bins, bsum = same_risk_bins(y, cal[champ]["platt"], grp, ca["n_bins"])
            er_rows, er_gaps = error_rates(y, decisions, grp, widx, M, {m: sc[m][oo] for m in sc}, uc["quota_rate"], level)
            pd.DataFrame(gc_rows).assign(model=champ).to_csv(ctx.artifacts / "group_calibration.csv", index=False)
            pd.DataFrame(bins).to_csv(ctx.artifacts / "group_calibration_bins.csv", index=False)
            pd.DataFrame(er_rows).to_csv(ctx.artifacts / "group_error_rates.csv", index=False)
            gc_gaps = [g | {"model": champ} for g in gc_gaps]
            pd.DataFrame(gc_gaps + er_gaps).to_csv(ctx.artifacts / "group_gaps.csv", index=False)
            out |= {"group_column": ctx.cfg["compliance"]["fairness_audit_column"], "n_group_missing": int((grp == "missing").sum()),
                    "group_calibration": gc_rows, "same_risk_bins": bsum, "group_gaps": gc_gaps + er_gaps}
            _plot(pd.DataFrame(bins), pd.DataFrame(bands), p_star, ctx.artifacts / "calibration_group_audit.png")
        else:
            out["group_audit"] = {"skipped": "只适用于 home_credit_2024（需要 person_1 的审计分组列）"}
        pd.DataFrame(eco).to_csv(ctx.artifacts / "policy_economics.csv", index=False)
        pd.DataFrame(bands).to_csv(ctx.artifacts / "breakeven_bands.csv", index=False)
        wk.to_csv(ctx.artifacts / "calibration_weekly.csv", index=False)
        spw = spw_experiment(ctx, champ, s4, float(ca["spw_reference"]), sc[champ][oo])
        if "rows" in spw:
            pd.DataFrame(spw["rows"]).to_csv(ctx.artifacts / "calibration_spw.csv", index=False)
        out |= {"policy_economics": eco, "breakeven_bands": bands, "scale_pos_weight": {k: v for k, v in spw.items() if k != "rows"},
                "notes": ["违约为正类、拒绝为预测正类：误拒率 = P(拒绝 | 未违约, 组)，风险拦截率 = P(拒绝 | 违约, 组)",
                          "性别列只用于事后审计，不进入任何特征、模型、校准器或阈值；群体差异不能直接推出法律合规结论",
                          "校准截距 / 斜率只对原始概率与 Platt 报告：Isotonic 输出为含 0 的阶梯值，logit 变换后不适合估计",
                          "比例区间为 Wilson 区间（假设申请之间独立）；组间差值区间为按连续周的移动块自助法，整段固定配额在重采样内重新排名",
                          "盈亏平衡分段在看结果之前写入配置（p* 的倍数）；利润以数据集金额单位表示，利率、LGD、EAD 为人工假设",
                          "样本均为历史已放款申请，被拒申请的真实结局缺失，模拟利润不能代表完整申请池的实际净新增收益",
                          "OOT 已在此前的分析中被查看过，本节是事后诊断，不是全新的盲测"]}
        ctx.save(out, "calibration_audit.json")
        print("weeks over-predicted", out["weekly_overprediction"], "| spw", {k: v for k, v in spw.items() if k in ("original_spw", "reproduction_max_abs_diff_oot", "skipped")}, flush=True)
        for r_ in spw.get("rows", []):
            if r_["calibrator"] in ("raw", "platt"):
                print(r_["variant"], r_["calibrator"], round(r_["oot_auc"], 4), "mean", round(r_["oot_mean_pred"], 4), "actual", round(r_["oot_actual"], 4),
                      "citl", round(r_["oot_calibration_intercept"], 3), "slope", round(r_["oot_calibration_slope"], 3), flush=True)


if __name__ == "__main__":
    main()
