"""阶段 9（P1-2）：模型差异的配对区间、按周敏感性与逐周胜负。只对已落盘的预测重采样，不重新训练。

- 主比较事先指定（config 的 uncertainty.primary，默认冠军 vs 评分卡 V1）；其余为探索性对照，不据此改选冠军。
- ΔAUC：配对 DeLong（条件于这批申请、假设申请之间独立）+ 按连续周的移动块自助法（主块长 2 周，其余块长为敏感性分析）。
- KS、整段固定配额（重采样内重新排名）、逐周配额（各周名单固定）、冻结阈值（阈值固定）：同一套周抽样，先配对求差再取分位数。
- 趋势类指标（Gini Stability、斜率）不做拼接重采样（会破坏时间顺序），改报逐周剔除一周后的差值范围。
- 若 08 已保存各可用性级别的 OOT 预测，另对 主流程级别 − old 做同样的配对区间（独立的一组比较）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.availability import load_rules
from src.data.dataset import assert_fresh
from src.metrics.risk_metrics import compute_auc, compute_gini_stability, stability_from_weekly
from src.metrics.uncertainty import (QuotaStats, RankStats, block_multiplicities, delong_paired, holm, percentile_ci)
from src.policy.threshold_policy import apply_cut, approve_top
from src.utils.config import RunContext, context_from_cli
from src.utils.plotting import INK, MUTED, save
from src.utils.reproducibility import load_json, track_stage

GBDT = ("V2", "V3", "V4_xgb", "V4_cat", "V4_rank_avg")
METRICS = {   # 指标 → (说明, 越小越好)
    "auc": ("OOT AUC", False),
    "ks": ("OOT KS", False),
    "quota_bad_rate": ("整段固定配额：批准客群坏账率（重采样内重新排名）", True),
    "quota_bads": ("整段固定配额：批准客群违约笔数", True),
    "weekly_quota_bad_rate": ("逐周配额：批准客群坏账率（各周名单固定，先汇总分子分母）", True),
    "weekly_quota_bad_rate_eqw": ("逐周配额：各周坏账率的等权平均", True),
    "frozen_approval_rate": ("冻结阈值：通过率", False),
    "frozen_bad_rate": ("冻结阈值：批准客群坏账率", True),
    "frozen_bads": ("冻结阈值：批准客群违约笔数", True),
}


class ModelEval:
    """单个模型在 OOT 上的全部指标；draws(M) 返回周抽样矩阵 M 每一行下的取值（全 1 行即原样本）。"""

    def __init__(self, y: np.ndarray, score: np.ndarray, week_idx: np.ndarray, n_weeks: int, rate: float, cut: float | None):
        self.rate, self.K = rate, n_weeks
        self.rank = RankStats(y, score, week_idx, n_weeks)
        self.quota = QuotaStats(score, week_idx, {"bads": y})
        wa, wb = np.zeros(n_weeks), np.zeros(n_weeks)
        for k in range(n_weeks):                          # 逐周配额：各周内批准风险最低的 rate 比例，名单固定
            m = week_idx == k
            a = approve_top(score[m], rate)
            wa[k], wb[k] = a.sum(), y[m][a].sum()
        self.wa, self.wb = wa, wb
        self.frozen = None
        if cut is not None:
            ap = apply_cut(score, cut).astype(float)
            self.frozen = (np.bincount(week_idx, minlength=n_weeks).astype(float),
                           np.bincount(week_idx, weights=ap, minlength=n_weeks), np.bincount(week_idx, weights=ap * y, minlength=n_weeks))

    def draws(self, M: np.ndarray) -> dict[str, np.ndarray]:
        auc, ks = self.rank.auc_ks(M)
        q = self.quota.counts(M, self.rate)
        out = {"auc": auc, "ks": ks, "quota_bad_rate": q["bads"] / q["approved"], "quota_bads": q["bads"],
               "weekly_quota_bad_rate": (M @ self.wb) / (M @ self.wa),
               "weekly_quota_bad_rate_eqw": (M @ (self.wb / self.wa)) / M.sum(1)}
        if self.frozen is not None:
            n_k, a_k, b_k = self.frozen
            out |= {"frozen_approval_rate": (M @ a_k) / (M @ n_k), "frozen_bad_rate": (M @ b_k) / (M @ a_k), "frozen_bads": M @ b_k}
        return out


def _week_auc(y: np.ndarray, s: np.ndarray) -> float:
    return compute_auc(y, s) if 0 < y.sum() < len(y) else float("nan")


def compare_family(family: str, y: np.ndarray, week: np.ndarray, scores: dict[str, np.ndarray],
                   pairs: list[tuple[str, str, bool]], cuts: dict[str, float], uc: dict[str, Any], n_boot: int, seed: int,
                   stab: dict[str, float]) -> tuple[list[dict], list[dict], list[dict], dict[str, dict[str, float]]]:
    """一组配对比较：返回 (区间行, 逐周行, 每对摘要, 各模型原样本点估计)。"""
    weeks = np.unique(week)
    K, widx = len(weeks), np.searchsorted(weeks, week)
    rate, level, blocks = uc["quota_rate"], uc["ci_level"], uc["block_weeks"]
    models = list(dict.fromkeys(m for a, b, _ in pairs for m in (a, b)))
    ev = {m: ModelEval(y, scores[m], widx, K, rate, cuts.get(m)) for m in models}
    point = {m: {k: float(v[0]) for k, v in ev[m].draws(np.ones((1, K))).items()} for m in models}
    Ms = {L: block_multiplicities(K, L, n_boot, seed) for L in blocks}
    draws = {L: {m: ev[m].draws(Ms[L]) for m in models} for L in blocks}
    gini = {m: compute_gini_stability(y, scores[m], week, stab["w_fallingrate"], stab["w_resstd"]) for m in models}
    base = {"family": family, "fold": "oot", "n_weeks": K, "n_events": int(y.sum()), "n_rows": int(len(y)), "seed": seed}
    rows, wrows, summ = [], [], []
    for a, b, prim in pairs:
        tag = {**base, "model_a": a, "model_b": b, "primary": prim}
        dl = delong_paired(y, scores[a], scores[b], level)
        if abs(dl["delta"] - (point[a]["auc"] - point[b]["auc"])) > 1e-9:
            raise ValueError(f"{a} vs {b}：DeLong 与秩统计量的 ΔAUC 不一致")
        rows.append({**tag, "metric": "auc", "estimate": dl["delta"], "ci_low": dl["ci_low"], "ci_high": dl["ci_high"], "method": "delong",
                     "block_weeks": np.nan, "n_boot": np.nan, "n_valid_resamples": np.nan, "n_failed_resamples": np.nan,
                     "value_a": dl["auc_a"], "value_b": dl["auc_b"], "se": dl["se"], "p_value": dl["p_value"]})
        mets = [k for k in METRICS if k in point[a] and k in point[b]]
        main_ci = {}
        for k in mets:
            est = point[a][k] - point[b][k]
            for L in blocks:
                ci = percentile_ci(draws[L][a][k] - draws[L][b][k], level)
                rows.append({**tag, "metric": k, "estimate": est, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                             "method": "week_block_bootstrap", "block_weeks": L, "n_boot": n_boot, "n_valid_resamples": ci["n_valid"],
                             "n_failed_resamples": ci["n_failed"], "value_a": point[a][k], "value_b": point[b][k], "se": np.nan, "p_value": np.nan})
                if L == uc["main_block_weeks"]:
                    main_ci[k] = {"estimate": est, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "value_a": point[a][k], "value_b": point[b][k],
                                  "crosses_zero": bool(ci["ci_low"] <= 0 <= ci["ci_high"]), "n_failed_resamples": ci["n_failed"]}
        # 逐周胜负与最差周
        wk = []
        for k, w in enumerate(weeks):
            m = widx == k
            sa, sb = scores[a][m], scores[b][m]
            qa, qb = approve_top(sa, rate), approve_top(sb, rate)
            wk.append({"family": family, "model_a": a, "model_b": b, "week": int(w), "n": int(m.sum()), "n_events": int(y[m].sum()),
                       "auc_a": _week_auc(y[m], sa), "auc_b": _week_auc(y[m], sb),
                       "weekly_quota_bads_a": int(y[m][qa].sum()), "weekly_quota_bads_b": int(y[m][qb].sum())})
        wdf = pd.DataFrame(wk)
        wdf["delta_auc"] = wdf["auc_a"] - wdf["auc_b"]
        wdf["delta_weekly_quota_bads"] = wdf["weekly_quota_bads_a"] - wdf["weekly_quota_bads_b"]
        wrows += wdf.to_dict("records")
        ok = wdf["delta_auc"].notna()
        worst, best = wdf.loc[wdf.loc[ok, "delta_auc"].idxmin()], wdf.loc[wdf.loc[ok, "delta_auc"].idxmax()]
        # 逐周剔除一周：Gini Stability 与斜率的差值范围（趋势指标不做拼接重采样）
        ga, gb = gini[a]["weekly_gini"], gini[b]["weekly_gini"]
        common = [w for w in ga if w in gb]
        lowo = []
        for w in common:
            keep = [x for x in common if x != w]
            sa_ = stability_from_weekly({x: ga[x] for x in keep}, stab["w_fallingrate"], stab["w_resstd"])
            sb_ = stability_from_weekly({x: gb[x] for x in keep}, stab["w_fallingrate"], stab["w_resstd"])
            lowo.append({"dropped_week": int(w), "d_stability": sa_["stability_score"] - sb_["stability_score"],
                         "d_slope": sa_["slope_a"] - sb_["slope_a"]})
        lw = pd.DataFrame(lowo)
        d_st, d_sl = gini[a]["stability_score"] - gini[b]["stability_score"], gini[a]["slope_a"] - gini[b]["slope_a"]
        summ.append({"model_a": a, "model_b": b, "primary": prim, "n_weeks": K, "n_events": int(y.sum()),
                     "delong": dl, "main_block_weeks": uc["main_block_weeks"], "block_bootstrap": main_ci,
                     "weekly": {"weeks_a_higher_auc": int((wdf.loc[ok, "delta_auc"] > 0).sum()),
                                "weeks_a_lower_auc": int((wdf.loc[ok, "delta_auc"] < 0).sum()),
                                "weeks_evaluable": int(ok.sum()),
                                "worst_week": int(worst["week"]), "worst_delta_auc": float(worst["delta_auc"]),
                                "best_week": int(best["week"]), "best_delta_auc": float(best["delta_auc"]),
                                "weeks_a_fewer_quota_bads": int((wdf["delta_weekly_quota_bads"] < 0).sum()),
                                "weeks_a_more_quota_bads": int((wdf["delta_weekly_quota_bads"] > 0).sum())},
                     "leave_one_week_out": {"d_stability": d_st, "d_stability_min": float(lw["d_stability"].min()),
                                            "d_stability_max": float(lw["d_stability"].max()),
                                            "d_slope": d_sl, "d_slope_min": float(lw["d_slope"].min()), "d_slope_max": float(lw["d_slope"].max()),
                                            "stability_sign_flips": bool(((lw["d_stability"] > 0) != (d_st > 0)).any()),
                                            "slope_sign_flips": bool(((lw["d_slope"] > 0) != (d_sl > 0)).any())}})
    # Holm：只覆盖同一组内的探索性 ΔAUC（DeLong）比较；事先指定的主比较单独报告、不做多重比较校正
    idx = [i for i, r in enumerate(rows) if r["method"] == "delong"]
    expl = [i for i in idx if not rows[i]["primary"]]
    for i, ph in zip(expl, holm([rows[i]["p_value"] for i in expl])):
        rows[i]["p_holm"] = ph
    for s_, i in zip(summ, idx):
        s_["delong"]["p_holm"] = rows[i].get("p_holm")
    return rows, wrows, summ, point


def _check_against_artifacts(ctx: RunContext, point: dict[str, dict[str, float]], champ: str, rate: float) -> dict[str, Any]:
    """原样本点估计必须与 03/04/06 已落盘的结果一致，否则说明预测或口径错位。"""
    s4, s3 = load_json(ctx.artifacts / "gbdt_metrics.json"), load_json(ctx.artifacts / "scorecard_metrics.json")
    po = load_json(ctx.artifacts / "policy_summary.json")
    ref = {k: s4["models"][k]["oot"]["auc"] for k in point if k in s4["models"]}
    ref["V1"] = s3["V1"]["oot"]["auc"]
    for k, v in ref.items():
        if k in point and abs(point[k]["auc"] - v) > 1e-9:
            raise ValueError(f"{k} 的 OOT AUC 与已落盘指标不一致：{point[k]['auc']} vs {v}")
    sw = next(s for s in po["swap"] if abs(s["approval_rate"] - rate) < 1e-9)
    for k, v in (("V1", sw["same_approval"]["base_bad_rate"]), (champ, sw["same_approval"]["challenger_bad_rate"])):
        if abs(point[k]["quota_bad_rate"] - v) > 1e-12:
            raise ValueError(f"{k} 的固定配额坏账率与 policy_summary.json 不一致")
    fz = po.get("frozen_threshold") or {}
    if fz.get("status") == "ok":
        for k, m in (("V1", "lr"), (champ, "gbdt")):
            if abs(point[k]["frozen_bads"] - fz["oot_overall"][m]["bads"]) > 1e-9:
                raise ValueError(f"{k} 的冻结阈值违约笔数与 policy_summary.json 不一致")
    return {"checked": sorted(ref), "quota_rate": rate, "frozen_checked": fz.get("status") == "ok"}


def _interval_panel(ax: plt.Axes, summ: list[dict], title: str, legend: bool) -> None:
    for i, s in enumerate(summ):
        d, b = s["delong"], s["block_bootstrap"]["auc"]
        ax.plot([d["ci_low"], d["ci_high"]], [i + 0.15] * 2, color="#9a9a9a", lw=2.2, label="paired DeLong" if i == 0 else None)
        ax.plot([b["ci_low"], b["ci_high"]], [i - 0.15] * 2, color=INK, lw=2.2,
                label=f"{s['main_block_weeks']}-week block bootstrap" if i == 0 else None)
        ax.plot(d["delta"], i, "o", color=INK, ms=4)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(summ)), [f"{s['model_a']} − {s['model_b']}" for s in summ])
    ax.set_ylim(len(summ) - 0.5, -0.5)
    ax.set(title=title, xlabel="ΔAUC (model a − model b)")
    if legend:
        ax.legend(loc="lower right", fontsize=8)


def _plot(summ: list[dict], weekly: pd.DataFrame, primary: tuple[str, str], out: Path) -> None:
    """区间按量级分两栏（各自横轴），避免小差异被大差异压成一个点；方法用中性灰/墨色区分，不占用模型系列色。"""
    top = max(abs(s["delong"]["delta"]) for s in summ)
    big = [s for s in summ if abs(s["delong"]["delta"]) >= 0.25 * top]
    small = [s for s in summ if abs(s["delong"]["delta"]) < 0.25 * top]
    panels = [(big, "OOT ΔAUC, large differences")] + ([(small, "OOT ΔAUC, small differences (own scale)")] if small else [])
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(5.2 * (len(panels) + 1), 4.6))
    for k, (grp, title) in enumerate(panels):
        _interval_panel(axes[k], grp, title, legend=(k == len(panels) - 1))
    ax = axes[-1]
    w = weekly[(weekly["model_a"] == primary[0]) & (weekly["model_b"] == primary[1])]
    ax.bar(w["week"], w["delta_auc"], color=["#8a8a8a" if v >= 0 else "#cfcfcf" for v in w["delta_auc"]])
    ax.axhline(0, color=MUTED, lw=1)
    ax.set(title=f"Weekly ΔAUC, {primary[0]} − {primary[1]} (primary)", xlabel="WEEK_NUM", ylabel="ΔAUC")
    save(fig, out)


def main() -> None:
    ctx = context_from_cli("09 paired uncertainty")
    uc, stab, seed = ctx.cfg["uncertainty"], ctx.cfg["stability"], ctx.cfg["seed"]
    n_boot = int(uc["n_boot"][ctx.mode])
    with track_stage("09_paired_uncertainty", ctx.run_meta):
        for f in ("preds_scorecard.parquet", "preds_gbdt.parquet"):
            assert_fresh(ctx.processed / f, ctx.processed / "features.parquet")
        champ = load_json(ctx.artifacts / "gbdt_metrics.json")["champion"]
        lr = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")
        gb = pd.read_parquet(ctx.processed / "preds_gbdt.parquet")
        if not lr["id"].equals(gb["id"]):
            raise ValueError("两份预测的样本次序不一致")
        o = (lr["split"] == "oot").to_numpy()
        y, week = lr.loc[o, "y"].to_numpy(dtype=float), lr.loc[o, "week"].to_numpy()
        scores = {"V1": lr.loc[o, "V1"].to_numpy(dtype=float), **{k: gb.loc[o, k].to_numpy(dtype=float) for k in GBDT if k in gb}}
        res = lambda m: champ if m == "champion" else m                                     # noqa: E731
        pairs = [(res(uc["primary"][0]), res(uc["primary"][1]), True)]
        pairs += [(res(a), res(b), False) for a, b in uc["exploratory"] if res(a) != res(b) and res(a) in scores and res(b) in scores
                  and (res(a), res(b)) != pairs[0][:2]]
        thr = load_json(ctx.artifacts / "policy_thresholds.json")
        cuts = {thr["models"]["baseline"]: thr["base_cut"]}
        if thr.get("challenger_cut") is not None:
            cuts[thr["models"]["challenger"]] = thr["challenger_cut"]
        rows, wrows, summ, point = compare_family("models", y, week, scores, pairs, cuts, uc, n_boot, seed, stab)
        check = _check_against_artifacts(ctx, point, champ, uc["quota_rate"])
        families: dict[str, Any] = {"models": {"primary": list(pairs[0][:2]), "comparisons": summ, "point": point,
                                               "consistency_check": check}}
        # 可用性级别：主流程级别 − old（08 保存的 OOT 预测）
        rules = load_rules()
        av = ctx.processed / "availability"
        fa, fb = av / f"preds_oot_{rules['level']}.parquet", av / "preds_oot_old.parquet"
        if fa.exists() and fb.exists():
            A, B = pd.read_parquet(fa), pd.read_parquet(fb)
            if not A["id"].equals(B["id"]) or not np.array_equal(A["y"].to_numpy(), B["y"].to_numpy()):
                raise ValueError("各可用性级别的 OOT 预测行次序或标签不一致")
            ms = [m for m in ("V1", "V2", "V3") if m in A and m in B]
            sc = {**{f"{m}@{rules['level']}": A[m].to_numpy(float) for m in ms}, **{f"{m}@old": B[m].to_numpy(float) for m in ms}}
            ap = [(f"{m}@{rules['level']}", f"{m}@old", False) for m in ms]
            r2, w2, s2, p2 = compare_family("availability", A["y"].to_numpy(float), A["week"].to_numpy(), sc, ap, {}, uc, n_boot, seed, stab)
            rc = pd.read_csv(ctx.artifacts / "retrain_comparison.csv").set_index(["level", "model"])["oot_auc"]
            for k, v in p2.items():
                m, lv = k.split("@")
                if abs(v["auc"] - rc[(lv, m)]) > 1e-9:
                    raise ValueError(f"{k} 的 OOT AUC 与 retrain_comparison.csv 不一致")
            rows += r2
            wrows += w2
            families["availability"] = {"main_level": rules["level"], "comparisons": s2, "point": p2,
                                        "note": "各级别使用同一冻结算法参数重训；V3 参数在主流程级别特征上调得，比较对主流程级别有利"}
        else:
            families["availability"] = {"skipped": "未找到 08 保存的各级别 OOT 预测（需先运行 08）"}
        cols = ["family", "fold", "model_a", "model_b", "primary", "metric", "estimate", "ci_low", "ci_high", "method", "block_weeks",
                "n_boot", "n_weeks", "n_events", "n_rows", "n_valid_resamples", "n_failed_resamples", "seed", "value_a", "value_b", "se",
                "p_value", "p_holm"]
        pd.DataFrame(rows).reindex(columns=cols).to_csv(ctx.artifacts / "paired_comparisons.csv", index=False)
        wdf = pd.DataFrame(wrows)
        wdf.to_csv(ctx.artifacts / "paired_weekly.csv", index=False)
        _plot(summ, wdf, pairs[0][:2], ctx.artifacts / "paired_auc_intervals.png")
        ctx.save({"config": {"n_boot": n_boot, "block_weeks": uc["block_weeks"], "main_block_weeks": uc["main_block_weeks"],
                             "ci_level": uc["ci_level"], "quota_rate": uc["quota_rate"], "seed": seed},
                  "metrics": {k: {"label": v[0], "lower_is_better": v[1]} for k, v in METRICS.items()},
                  "families": families,
                  "notes": ["差值一律为 模型 a − 模型 b；区间跨零表示现有证据不足以区分方向，不能据此断言等效",
                            "只对已落盘的模型分重采样，刻画固定模型下的评估不确定性；训练过程是否稳健需跨窗口、跨种子重训",
                            f"OOT 只有 {int(len(np.unique(week)))} 周，块越长，可用的独立信息越少",
                            "DeLong 区间条件于这批申请并假设申请之间独立；同客户重复申请或周内相关时偏窄，因此同时给出按周分块的区间",
                            "冠军由 04 按 Valid 选出，OOT 已在此前的分析中被查看过；这些区间是事后复核，不是全新的盲测",
                            "主比较事先指定为冠军 vs 评分卡 V1，单独报告、不做多重比较校正；Holm 校正只覆盖同一组内的探索性 ΔAUC（DeLong）比较"]},
                 "uncertainty_summary.json")
        p0 = summ[0]
        print("primary", p0["model_a"], "-", p0["model_b"], "dAUC", round(p0["delong"]["delta"], 4),
              "DeLong", (round(p0["delong"]["ci_low"], 4), round(p0["delong"]["ci_high"], 4)),
              "block", (round(p0["block_bootstrap"]["auc"]["ci_low"], 4), round(p0["block_bootstrap"]["auc"]["ci_high"], 4)), flush=True)
        for s_ in summ[1:] + families["availability"].get("comparisons", []):
            print(s_["model_a"], "-", s_["model_b"], round(s_["delong"]["delta"], 4),
                  (round(s_["block_bootstrap"]["auc"]["ci_low"], 4), round(s_["block_bootstrap"]["auc"]["ci_high"], 4)), flush=True)


if __name__ == "__main__":
    main()
