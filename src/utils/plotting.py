"""统一图表风格（英文标注避免中文字体缺失乱码；160 DPI）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

C1, C2, C3 = "#257de0", "#f47230", "#00b894"      # 固定含义：C1=评分卡，C2=GBDT，C3=第三系列
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 2, "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False})


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_discrimination(y: np.ndarray, preds: dict[str, np.ndarray], path: Path, title: str,
                        colors: tuple[str, ...] = (C1, C2, C3)) -> None:
    """ROC 与 KS 曲线（累计好坏差）；KS 数值写入图例，避免压线。"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for (name, s), c in zip(preds.items(), colors):
        o = np.argsort(-s, kind="stable")
        tpr, fpr = np.cumsum(y[o]) / y.sum(), np.cumsum(1 - y[o]) / (1 - y).sum()
        axes[0].plot(fpr, tpr, color=c, label=name)
        x = np.arange(1, len(y) + 1) / len(y)
        gap = tpr - fpr
        i = int(gap.argmax())
        axes[1].plot(x, gap, color=c, label=f"{name} (KS {gap[i]:.3f})")
        axes[1].scatter([x[i]], [gap[i]], color=c, s=36, zorder=3, edgecolor="white")
    axes[0].plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
    axes[0].set(title=f"ROC - {title}", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="KS: cumulative bad minus good capture", xlabel="Population share (riskiest first)", ylabel="TPR - FPR")
    for a in axes:
        a.legend(loc="lower right" if a is axes[0] else "lower center")
    save(fig, path)


def plot_lift(tables: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.38
    for i, ((name, t), c) in enumerate(zip(tables.items(), (C1, C2))):
        ax.bar(t["decile"] + (i - 0.5) * (w + 0.03), t["lift"], width=w, color=c, label=name)
    ax.axhline(1, color="#999999", lw=1)
    ax.set(title=f"Lift by risk decile - {title}", xlabel="Decile (1 = riskiest)", ylabel="Lift vs. average bad rate", xticks=range(1, 11))
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, path)


def plot_hbar(names: list[str], vals: list[float], path: Path, title: str, xlabel: str,
              lines: tuple[float, ...] = ()) -> None:
    fig, ax = plt.subplots(figsize=(8, max(2.4, 0.3 * len(names) + 1)))
    ax.barh(names[::-1], vals[::-1], color=C1, height=0.6)
    for i, v in enumerate(lines):                      # 相邻阈值标签分别左/右对齐，避免重叠
        ax.axvline(v, color="#999999", lw=1)
        ax.annotate(f"{v:g}", (v, 1), xycoords=("data", "axes fraction"), ha="right" if i % 2 == 0 else "left",
                    va="bottom", fontsize=8, color=MUTED, xytext=(-2 if i % 2 == 0 else 2, 0), textcoords="offset points")
    ax.set_title(title, pad=16)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    save(fig, path)


SPLIT_SHADE = {"train": "#ffffff", "valid": "#f3f3f3", "oot": "#e6e6e6"}


def _shade_splits(ax: plt.Axes, weekly: pd.DataFrame, week_col: str) -> None:
    """用浅灰底色标出 Valid / OOT 时间窗，并在顶部写名称。"""
    for s, g in weekly.groupby("split"):
        lo, hi = g[week_col].min() - 0.5, g[week_col].max() + 0.5
        if s != "train":
            ax.axvspan(lo, hi, color=SPLIT_SHADE[s], zorder=0)
        ax.annotate(s.upper() if s == "oot" else s.capitalize(), ((lo + hi) / 2, 1), xycoords=("data", "axes fraction"),
                    ha="center", va="bottom", fontsize=8, color=MUTED)


def plot_weekly_bad_rate(weekly: pd.DataFrame, week_col: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    _shade_splits(ax, weekly, week_col)
    ax.plot(weekly[week_col], weekly["bad_rate"], color=C1)
    ax.set_title(f"Weekly default rate across {weekly[week_col].nunique()} weeks", pad=16)
    ax.set(xlabel="WEEK_NUM", ylabel="Default rate")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    save(fig, path)


def plot_weekly_gini(series: dict[str, dict[float, float]], path: Path, title: str,
                     colors: tuple[str, ...] = (C1, C2, C3, "#f2a600", "#6a4ce2")) -> None:
    """逐周 Gini 折线；图例附带拟合斜率由调用方写入名称。"""
    fig, ax = plt.subplots(figsize=(9, 4))
    for (name, s), c in zip(series.items(), colors):
        w = sorted(s)
        ax.plot(w, [s[k] for k in w], color=c, marker="o", markersize=4, label=name)
    ax.set_title(title)
    ax.set(xlabel="WEEK_NUM", ylabel="Gini (2*AUC - 1)")
    ax.legend(loc="lower left", fontsize=8)
    save(fig, path)


def plot_swap_heat(swaps: list[dict], path: Path, base: str, chal: str) -> None:
    """每个通过率一个 2x2 矩阵：格内写人数与实际坏账率，底色深浅表示坏账率。"""
    fig, axes = plt.subplots(1, len(swaps), figsize=(4.2 * len(swaps), 3.8))
    axes = np.atleast_1d(axes)
    # 行 = 挑战者（GBDT）批准/拒绝，列 = 基线（LR）批准/拒绝；swap_in = 基线拒绝、挑战者批准
    cells = [("both_approve", 0, 0), ("swap_in", 0, 1), ("swap_out", 1, 0), ("both_reject", 1, 1)]
    vmax = max(s["matrix"][k]["bad_rate"] or 0 for s in swaps for k, *_ in cells)
    for ax, s in zip(axes, swaps):
        grid = np.zeros((2, 2))
        for k, r, c in cells:
            grid[r, c] = s["matrix"][k]["bad_rate"] or 0
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax * 1.15)
        for k, r, c in cells:
            m = s["matrix"][k]
            ax.text(c, r, f"{k.replace('_', ' ')}\nn={m['n']:,}\nbad {100 * (m['bad_rate'] or 0):.2f}%", ha="center", va="center",
                    fontsize=9, color="white" if grid[r, c] > vmax * 0.6 else INK)
        ax.set_xticks([0, 1], [f"{base}\napprove", f"{base}\nreject"])
        ax.set_yticks([0, 1], [f"{chal}\napprove", f"{chal}\nreject"])
        ax.grid(False)
        ax.set_title(f"Approval rate {s['approval_rate']:.0%}")
    save(fig, path)
