"""阶段6：OOT 上的通过率-坏账率权衡、Swap-in/out 矩阵与利润敏感性（阈值仅在 Valid 上寻优）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh
from src.policy.threshold_policy import loan_profit, simulate_profit, swap_analysis, tradeoff_curve
from src.utils.config import context_from_cli
from src.utils.plotting import C1, C2, plot_swap_heat, save
from src.utils.reproducibility import load_json, track_stage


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
        ctx.save({"champion": champ, "evaluation_split": "oot", "swap": swaps, "profit_base_case": base,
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
