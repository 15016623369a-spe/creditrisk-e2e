"""阶段6：OOT 上的通过率-坏账率权衡、Swap-in/out 矩阵、利润敏感性、概率校准（先验漂移审计）与单笔期望利润决策。
阈值、校准器与策略参数一律只在 Valid 上拟合/寻优，固定后在 OOT 上盲测。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh
from src.metrics.risk_metrics import brier_score, expected_calibration_error
from src.models.calibration import IsotonicCalibrator, PlattCalibrator
from src.policy.threshold_policy import (apply_cut, fit_frozen_pair, frozen_outcomes, loan_profit, simulate_profit, swap_analysis,
                                         tradeoff_curve)
from src.utils.config import context_from_cli
from src.utils.plotting import C1, C2, C3, plot_swap_heat, save
from src.utils.reproducibility import load_json, track_stage


def ev_decision(p: np.ndarray, hold: dict[str, np.ndarray], rate: float, lgd: float, ead: float) -> dict:
    """单笔期望利润决策：EV_i = (1 - p_i)·Amount_i·r - p_i·Amount_i·EAD·LGD > 0 即批准。
    放款额 > 0 时等价于 p_i < p* = r / (r + EAD·LGD)（盈亏平衡概率），与放款额无关。"""
    ps = rate / (rate + ead * lgd)
    m = p < ps
    prof = loan_profit(hold["y"], hold["amount"], rate, lgd, ead)
    return {"p_star": ps, "oot_approval": float(m.mean()), "oot_bad_rate": float(hold["y"][m].mean()) if m.any() else None,
            "oot_profit": float(prof[m].sum()), "approve_all_profit": float(prof.sum())}


def calibration_audit(df: pd.DataFrame, v: dict, h: dict, out: Path) -> tuple[dict, dict]:
    """在 Valid 上拟合 Platt / Isotonic，OOT 上比较 Brier、ECE（10 箱等频 / 等宽）与平均预测违约率 vs 实际违约率。"""
    cals: dict[str, dict] = {}
    rows, tables = [], {}
    tr = (df["split"] == "train").to_numpy()
    for k in ("gbdt", "lr"):
        cals[k] = {"raw": None, "platt": PlattCalibrator().fit(v[k], v["y"]), "isotonic": IsotonicCalibrator().fit(v[k], v["y"])}
        for name, c in cals[k].items():
            ph = h[k] if c is None else c.predict(h[k])
            eq, tq = expected_calibration_error(h["y"], ph, 10, "quantile")
            eu, _ = expected_calibration_error(h["y"], ph, 10, "uniform")
            rows.append({"model": k, "calibrator": name, "oot_brier": brier_score(h["y"], ph), "oot_ece_quantile": eq,
                         "oot_ece_uniform": eu, "oot_mean_pred": float(ph.mean()), "oot_actual": float(h["y"].mean())})
            tables[(k, name)] = tq
    prior = {k: {"train_mean_pred": float(df.loc[tr, k].mean()), "train_actual": float(df.loc[tr, "y"].mean()),
                 "valid_mean_pred": float(v[k].mean()), "valid_actual": float(v["y"].mean()),
                 "oot_mean_pred": float(h[k].mean()), "oot_actual": float(h["y"].mean())} for k in ("gbdt", "lr")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k, title in ((axes[0], "gbdt", "Champion GBDT"), (axes[1], "lr", "V1 scorecard")):
        hi = 0.0
        for name, c in (("raw", "#999999"), ("platt", C1), ("isotonic", C3)):
            t = tables[(k, name)]
            ax.plot(t["mean_pred"] * 100, t["actual"] * 100, marker="o", markersize=4, color=c, label=name)
            hi = max(hi, t["mean_pred"].max(), t["actual"].max())
        ax.plot([0, hi * 100], [0, hi * 100], color=C2, lw=1, ls="--", label="perfect calibration")
        ax.set(title=f"Reliability on OOT, {title} (10 quantile bins)", xlabel="Mean predicted default rate (%)",
               ylabel="Observed default rate (%)")
        ax.legend(loc="upper left", fontsize=8)
    save(fig, out)
    res = {"fit_split": "valid", "eval_split": "oot", "metrics": rows, "prior_shift": prior,
           "platt_params": {k: {"slope": cals[k]["platt"].slope, "intercept": cals[k]["platt"].intercept} for k in cals}}
    return res, cals


def frozen_threshold_backtest(v: dict, h: dict, pc: dict, champ: str, ctx) -> dict:
    """冻结阈值回测：阈值只在 Valid 上拟合（基线 V1 按目标通过率，冠军在基线坏账率上限内最大化批准数），
    然后逐笔应用到 OOT，执行时不使用任何 OOT 标签；结果按整段与逐周汇总。"""
    n_min = max(1, int(pc["frozen_min_approved_share"] * len(v["y"])))
    fr = fit_frozen_pair(v["y"], v["lr"], v["gbdt"], pc["frozen_rate"], n_min)
    thr = {"rule": "基线 V1：Valid 上达到目标通过率的最小阈值（完整并列分组）；冠军：Valid 上坏账率不超过基线批准客群、批准数最多的完整并列分组阈值",
           "fit_split": "valid", "fit_weeks": [int(v["week"].min()), int(v["week"].max())], "apply_split": "oot",
           "score_scale": "原始违约概率（未校准），越高风险越高；批准条件 score <= 阈值",
           "tie_policy": "完整并列分组：同分的申请同批准或同拒绝", "models": {"baseline": "V1", "challenger": champ}, "calibrator": None,
           "min_approved_rule": f"冠军在 Valid 上的批准数不少于 Valid 样本的 {pc['frozen_min_approved_share']:.0%}", **fr}
    ctx.save(thr, "policy_thresholds.json")
    if fr["status"] != "ok":
        return {"thresholds": thr, "status": "infeasible", "note": "Valid 上找不到满足上限的冠军阈值；按事先规定不放宽目标、不使用 OOT 修正"}
    a = {"lr": apply_cut(h["lr"], fr["base_cut"]), "gbdt": apply_cut(h["gbdt"], fr["challenger_cut"])}
    overall = {m: frozen_outcomes(x, h["y"], h["amount"]).drop(columns="g").iloc[0].to_dict() for m, x in a.items()}
    wk = []
    for m, x in a.items():
        wk.append(frozen_outcomes(x, h["y"], h["amount"], h["week"].astype(int)).rename(columns={"g": "week"}).assign(model=m))
    wk = pd.concat(wk, ignore_index=True)
    base_rate = wk[wk["model"] == "lr"].set_index("week")["bad_rate"]
    wk["exceeds_same_week_baseline"] = (wk["model"] == "gbdt") & (wk["bad_rate"] > wk["week"].map(base_rate))
    wk["exceeds_valid_limit"] = wk["bad_rate"] > fr["target_bad_rate"]
    wk.to_csv(ctx.artifacts / "policy_frozen_weekly.csv", index=False)
    both, s_in, s_out = a["lr"] & a["gbdt"], a["gbdt"] & ~a["lr"], a["lr"] & ~a["gbdt"]
    if int(s_in.sum()) - int(s_out.sum()) != int(a["gbdt"].sum()) - int(a["lr"].sum()):  # 冻结阈值：换入 − 换出 = 净增批准数
        raise ValueError("冻结阈值的换入换出与净增批准数不一致")
    seg = lambda m: {"n": int(m.sum()), "bads": int(h["y"][m].sum()), "bad_rate": float(h["y"][m].mean()) if m.any() else None}  # noqa: E731
    g = wk[wk["model"] == "gbdt"]
    return {"thresholds": thr, "status": "ok", "oot_overall": overall,
            "delta": {"approval_rate_pp": (overall["gbdt"]["approval_rate"] - overall["lr"]["approval_rate"]) * 100,
                      "approved": int(overall["gbdt"]["approved"] - overall["lr"]["approved"]),
                      "bads": int(overall["gbdt"]["bads"] - overall["lr"]["bads"]),
                      "bad_rate_pp": (overall["gbdt"]["bad_rate"] - overall["lr"]["bad_rate"]) * 100,
                      "default_amount": overall["gbdt"]["default_amount"] - overall["lr"]["default_amount"]},
            "n_weeks": int(g["week"].nunique()),
            "weeks_exceeding_same_week_baseline": g.loc[g["exceeds_same_week_baseline"], "week"].astype(int).tolist(),
            "weeks_exceeding_valid_limit": {m: wk.loc[(wk["model"] == m) & wk["exceeds_valid_limit"], "week"].astype(int).tolist() for m in a},
            "swap": {"both_approve": seg(both), "swap_in": seg(s_in), "swap_out": seg(s_out), "both_reject": seg(~a["lr"] & ~a["gbdt"])},
            "note": "阈值在 Valid 上拟合后冻结，逐笔应用到 OOT；OOT 已在此前的分析中被查看过，这是事后设计的冻结阈值复核，不是全新的盲测"}


def main() -> None:
    ctx = context_from_cli("06 policy simulation")
    pc = ctx.cfg["policy"]
    with track_stage("06_policy_simulation", ctx.run_meta):
        for f in ("preds_scorecard.parquet", "preds_gbdt.parquet"):
            assert_fresh(ctx.processed / f, ctx.processed / "features.parquet")
        champ = load_json(ctx.artifacts / "gbdt_metrics.json")["champion"]
        lr = pd.read_parquet(ctx.processed / "preds_scorecard.parquet")
        gb = pd.read_parquet(ctx.processed / "preds_gbdt.parquet")
        if not lr["id"].equals(gb["id"]):
            raise ValueError("两份预测的样本次序不一致")
        df = lr[["split", "y", "amount", "week"]].assign(lr=lr["V1"], gbdt=gb[champ])
        parts = {s: {c: df.loc[df["split"] == s, c].to_numpy(dtype=float) for c in ("y", "amount", "lr", "gbdt", "week")}
                 for s in ("valid", "oot")}
        v, h = parts["valid"], parts["oot"]
        swaps = [swap_analysis(h["y"], h["lr"], h["gbdt"], r) for r in pc["approval_rates"]]
        for s_ in swaps:                                                   # 固定配额：两模型批准人数相同，换入必须等于换出
            if s_["matrix"]["swap_in"]["n"] != s_["matrix"]["swap_out"]["n"]:
                raise ValueError("固定配额下换入人数不等于换出人数")
        frozen = frozen_threshold_backtest(v, h, pc, champ, ctx)
        # 事后通过率-坏账率曲线：用 OOT 标签反查，只作描述性比较，不作为任何阈值的输入
        fr_rows = []
        for k in ("lr", "gbdt"):
            cv = tradeoff_curve(h["y"], h[k])
            fr_rows.append(cv.iloc[:: max(1, len(cv) // 2000)].assign(model=k, uses_oot_labels=True))
        pd.concat(fr_rows, ignore_index=True).to_csv(ctx.artifacts / "policy_frontier_oot.csv", index=False)
        pd.DataFrame([{"approval_rate": s["approval_rate"], **{f"{g}_{k}": s["matrix"][g][k] for g in s["matrix"] for k in ("n", "bads", "bad_rate")},
                       **{f"same_approval_{k}": x for k, x in s["same_approval"].items()},
                       **{f"same_bad_rate_{k}": x for k, x in s["same_bad_rate"].items()}} for s in swaps]
                     ).to_csv(ctx.artifacts / "swap_matrix.csv", index=False)
        plot_swap_heat(swaps, ctx.artifacts / "swap_heat_table.png", "LR", "GBDT")
        sens = [{"model": k, **simulate_profit(v, h, k, ir, lgd, pc["ead"])}
                for ir in pc["interest_grid"] for lgd in pc["lgd_grid"] for k in ("lr", "gbdt")]
        t = pd.DataFrame(sens)
        t.to_csv(ctx.artifacts / "profit_sensitivity.csv", index=False)
        w = t.pivot(index=["interest_rate", "lgd"], columns="model", values="oot_profit")
        uplift = [{"interest_rate": i, "lgd": l, "lr_profit": r["lr"], "gbdt_profit": r["gbdt"], "uplift": r["gbdt"] - r["lr"],
                   "uplift_pct": (r["gbdt"] - r["lr"]) / abs(r["lr"]) if r["lr"] else None} for (i, l), r in w.iterrows()]
        base = {k: simulate_profit(v, h, k, pc["interest_rate"], pc["lgd"], pc["ead"]) for k in ("lr", "gbdt")}
        amount_col = ctx.schema.get("amount")

        # ---- 概率校准与先验漂移审计 + 单笔期望利润（EV）决策 vs 统一分数阈值 ----
        calib, cals = calibration_audit(df, v, h, ctx.artifacts / "calibration_curve.png")
        pd.DataFrame(calib["metrics"]).to_csv(ctx.artifacts / "calibration_metrics.csv", index=False)
        cal_oot = {(k, n): (h[k] if c is None else c.predict(h[k])) for k in cals for n, c in cals[k].items()}
        ev_rows = []
        for ir in pc["interest_grid"]:
            for lgd in pc["lgd_grid"]:
                for k in ("gbdt", "lr"):
                    a = simulate_profit(v, h, k, ir, lgd, pc["ead"])
                    ev_rows.append({"model": k, "interest_rate": ir, "lgd": lgd, "strategy": "A_uniform_cutoff",
                                    "threshold_raw_prob": a["cutoff"], "oot_approval": a["oot_approval"], "oot_bad_rate": a["oot_bad_rate"],
                                    "oot_profit": a["oot_profit"]})
                    for n in ("raw", "platt", "isotonic"):
                        b = ev_decision(cal_oot[(k, n)], h, ir, lgd, pc["ead"])
                        ev_rows.append({"model": k, "interest_rate": ir, "lgd": lgd, "strategy": f"B_ev_{n}", "threshold_raw_prob": None,
                                        "p_star": b["p_star"], "oot_approval": b["oot_approval"], "oot_bad_rate": b["oot_bad_rate"],
                                        "oot_profit": b["oot_profit"]})
        evt = pd.DataFrame(ev_rows)
        evt.to_csv(ctx.artifacts / "ev_decision.csv", index=False)
        is_base = (evt["interest_rate"] == pc["interest_rate"]) & (evt["lgd"] == pc["lgd"])
        cut = {k: simulate_profit(v, h, k, pc["interest_rate"], pc["lgd"], pc["ead"])["cutoff"] for k in ("gbdt", "lr")}
        ev_summary = {"p_star_base": pc["interest_rate"] / (pc["interest_rate"] + pc["ead"] * pc["lgd"]),
                      "base_case": evt[is_base].to_dict("records"),
                      "valid_cutoff_vs_p_star": {k: {"valid_cutoff_raw_prob": cut[k],
                                                     "valid_cutoff_as_platt_prob": float(cals[k]["platt"].predict(np.array([cut[k]]))[0]),
                                                     "valid_cutoff_as_isotonic_prob": float(cals[k]["isotonic"].predict(np.array([cut[k]]))[0])}
                                                 for k in cut},
                      "best_strategy_by_grid": {k: evt[evt["model"] == k].loc[lambda t: t.groupby(["interest_rate", "lgd"])["oot_profit"].idxmax(), "strategy"]
                                                .value_counts().to_dict() for k in ("gbdt", "lr")},
                      "rule": "B：EV_i = (1-p)·Amount·r − p·Amount·EAD·LGD > 0 ⇔ p < p* = r/(r+EAD·LGD)；A：Valid 上寻优的统一分数阈值"}
        ctx.save({"champion": champ, "evaluation_split": "oot", "swap": swaps, "profit_base_case": base, "frozen_threshold": frozen,
                  "calibration": calib, "ev_decision": ev_summary,
                  "profit_uplift_grid": uplift,
                  "assumptions": {"interest_rate": pc["interest_rate"], "lgd": pc["lgd"], "ead": pc["ead"],
                                  "grid": {"interest": pc["interest_grid"], "lgd": pc["lgd_grid"]}, "amount_column": amount_col,
                                  "notes": ["利润单位为数据集原始金额单位；利率、LGD、EAD 为人工设定假设，非数据推断",
                                            "好客收益 = 放款额 × 净利率；坏客损失 = 放款额 × EAD × LGD；未计资金/获客/运营成本",
                                            "利润最优阈值只在 Valid 上寻优，固定后应用到 OOT",
                                            "样本均为历史已放款客户，Swap-in 客群存在拒绝推断偏差，实际效果需小流量验证"]}},
                 "policy_summary.json")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        lab = {"lr": "V1 scorecard", "gbdt": f"{champ} GBDT"}
        for k, c in (("lr", C1), ("gbdt", C2)):
            cv = tradeoff_curve(h["y"], h[k])
            cv = cv[cv["approval_rate"] >= 0.05].iloc[:: max(1, len(cv) // 2000)]
            axes[0].plot(cv["approval_rate"], cv["bad_rate"], color=c, label=lab[k])
            o = np.argsort(h[k], kind="stable")
            pr = np.cumsum(loan_profit(h["y"], h["amount"], pc["interest_rate"], pc["lgd"], pc["ead"])[o])
            axes[1].plot(np.arange(1, len(o) + 1) / len(o), pr / 1e6, color=c, label=lab[k])
        axes[0].axhline(h["y"].mean(), color="#999999", lw=1)
        axes[0].annotate("approve-all bad rate", (0.06, h["y"].mean()), xytext=(0, 4), textcoords="offset points", fontsize=8)
        axes[0].set(title="Approval rate vs. bad rate (OOT)", xlabel="Approval rate", ylabel="Bad rate among approved")
        axes[1].set(title=f"Cumulative profit (interest {pc['interest_rate']:.0%}, LGD {pc['lgd']:.0%})",
                    xlabel="Approval rate", ylabel="Profit (million, dataset currency)")
        axes[0].legend(loc="lower right")
        axes[1].legend(loc="lower right")
        save(fig, ctx.artifacts / "approval_bad_rate_profit.png")
    for s in swaps:
        print(s["approval_rate"], {k: round(x, 4) for k, x in s["same_approval"].items() if x is not None})


if __name__ == "__main__":
    main()
