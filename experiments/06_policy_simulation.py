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
from src.policy.threshold_policy import loan_profit, simulate_profit, swap_analysis, tradeoff_curve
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
        df = lr[["split", "y", "amount"]].assign(lr=lr["V1"], gbdt=gb[champ])
        parts = {s: {c: df.loc[df["split"] == s, c].to_numpy(dtype=float) for c in ("y", "amount", "lr", "gbdt")}
                 for s in ("valid", "oot")}
        v, h = parts["valid"], parts["oot"]
        swaps = [swap_analysis(h["y"], h["lr"], h["gbdt"], r) for r in pc["approval_rates"]]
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
        ctx.save({"champion": champ, "evaluation_split": "oot", "swap": swaps, "profit_base_case": base,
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
