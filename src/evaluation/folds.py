"""向前回放（P1-1）的折定义与折内特征初筛。

每折从外层回放起点往回依次排出：策略拟合窗 → 校准窗 → 选模窗（早停、调参、冠军选择）→ 训练窗（从最早一周开始）。
四段互不重叠，外层回放只用于事后评估。假设性总标签延迟 lag 周：label_available_at = 决策周 + lag，
所有拟合窗只使用决策周 < 外层起点 − lag 的申请。lag 是敏感性假设，不代表数据集真实的违约观察期与回传延迟。

时间口径为“外层截点统一拟合”（LAG_PROTOCOL）：训练、选模、校准与策略拟合都在外层起点回顾性完成，lag 只衡量历史数据
可用截点的变化（满足 策略窗末周 + lag < 外层起点）。它不模拟逐阶段按真实日期部署：例如 lag = 12 时，训练窗末周的标签
要到选模窗之后才可见，但在外层起点统一回顾时可以使用。若要模拟逐阶段部署，需要对每个相邻阶段都满足
前一段末周 + lag < 后一段起点，并重新回放相关折。

窗口违约数不足 min_events 时，按事先规定把该窗口起点逐周往前扩，直到够数；随后的更早窗口相应顺延。
训练窗短于 min_train_weeks 或任何窗口扩到最早一周仍不够数时，该折记为不可估计，不改用其他切法。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data.leakage_guard import assert_model_features, audit_high_iv
from src.features.pipeline import build, prescreen
from src.utils.config import RunContext

STEPS = ("train", "select", "calib", "policy")
LAG_PROTOCOL = {"name": "outer_cutoff_retrospective", "label": "外层截点统一拟合",
                "rule": "所有拟合窗只用决策周 < 外层起点 − lag 的申请；各内部窗口在外层起点回顾性拟合，不模拟逐阶段按真实日期部署"}

# 特征名前缀 → 来源表；*_CNT 为该表在审批时可用规则处理后的记录数（缺失 = 该申请在此表无记录）
SOURCES = (("D2APP_", "applprev_2", "D2APP_CNT"), ("D2CBA_", "credit_bureau_a_2", "D2CBA_CNT"),
           ("D2CBB_", "credit_bureau_b_2", "D2CBB_CNT"), ("D2PER_", "person_2", "D2PER_CNT"),
           ("APP_", "applprev_1", "APP_CNT"), ("CBA_", "credit_bureau_a_1", "CBA_CNT"), ("CBB_", "credit_bureau_b_1", "CBB_CNT"),
           ("TAXA_", "tax_registry_a_1", "TAXA_CNT"), ("TAXB_", "tax_registry_b_1", "TAXB_CNT"), ("TAXC_", "tax_registry_c_1", "TAXC_CNT"),
           ("PER0_", "person_1", "PER_CNT"), ("PER_", "person_1", "PER_CNT"), ("DEB_", "debitcard_1", "DEB_CNT"),
           ("DEP_", "deposit_1", "DEP_CNT"), ("OTH_", "other_1", "OTH_CNT"), ("DOM_", "domain_derived", None))


def source_of(feature: str) -> tuple[str, str | None]:
    """返回 (来源表, 记录数列)。无前缀的是 Depth=0 静态表字段；DOM_ 为跨表业务衍生特征，没有单一来源。"""
    for prefix, table, cnt in SOURCES:
        if feature.startswith(prefix):
            return table, cnt
    return "static", None


@dataclass
class FoldSpec:
    name: str
    lag: int
    outer: tuple[int, int]
    windows: dict[str, tuple[int, int]]              # train / select / calib / policy，闭区间
    protocol: str = "separated"                      # separated：四段互不重叠；original：原三段切分，Valid 兼做选模、校准与策略
    status: str = "ok"
    reason: str | None = None
    extended_weeks: dict[str, int] = field(default_factory=dict)

    @property
    def last_fit_week(self) -> int:
        return max(hi for _, hi in self.windows.values())

    def mask(self, week: Any, part: str) -> np.ndarray:
        lo, hi = self.outer if part == "outer" else self.windows[part]
        w = np.asarray(week)
        return (w >= lo) & (w <= hi)

    def split_labels(self, week: Any) -> pd.Series:
        """供 fit_lgb_on 使用：训练窗为 train，选模窗为 valid（早停），其余为空串。"""
        out = np.full(len(week), "", dtype=object)
        out[self.mask(week, "train")] = "train"
        out[self.mask(week, "select")] = "valid"
        return pd.Series(out, index=week.index if isinstance(week, pd.Series) else None)

    def record(self, rows: pd.Series, events: pd.Series) -> dict[str, Any]:
        """每折数据清单：各窗口周次、申请数、违约数，标签可用截止与扩窗情况。"""
        def cnt(s: pd.Series, lo: int, hi: int) -> int:
            return int(s.loc[(s.index >= lo) & (s.index <= hi)].sum())
        r: dict[str, Any] = {"fold": self.name, "lag_weeks": self.lag, "protocol": self.protocol, "status": self.status,
                             "reason": self.reason, "last_fit_week": self.last_fit_week if self.windows else None,
                             "outer_start": self.outer[0], "outer_end": self.outer[1],
                             "outer_rows": cnt(rows, *self.outer), "outer_events": cnt(events, *self.outer)}
        for k in STEPS:
            lo, hi = self.windows.get(k, (None, None))
            r |= {f"{k}_start": lo, f"{k}_end": hi,
                  f"{k}_rows": cnt(rows, lo, hi) if lo is not None else None,
                  f"{k}_events": cnt(events, lo, hi) if lo is not None else None,
                  f"{k}_extended_weeks": self.extended_weeks.get(k, 0)}
        return r


def _events(ev: pd.Series, lo: int, hi: int) -> int:
    return int(ev.loc[(ev.index >= lo) & (ev.index <= hi)].sum()) if hi >= lo else 0


def build_separated(name: str, outer: tuple[int, int], events: pd.Series, lag: int, window_weeks: dict[str, int],
                    min_events: int, min_train_weeks: int) -> FoldSpec:
    """events：按周次索引的违约数。从 外层起点 − lag − 1 往回排策略窗、校准窗、选模窗，剩余为训练窗。"""
    first = int(events.index.min())
    end = int(outer[0]) - int(lag) - 1
    win: dict[str, tuple[int, int]] = {}
    ext: dict[str, int] = {}
    reason = None
    for step in ("policy", "calib", "select"):
        n = int(window_weeks[step])
        start = end - n + 1
        while _events(events, start, end) < min_events and start > first:
            start -= 1
        win[step] = (start, end)
        ext[step] = (end - start + 1) - n
        if reason is None and (start < first or _events(events, start, end) < min_events):
            reason = f"{step} 窗口扩到第 {first} 周仍不足 {min_events} 笔违约"
        end = start - 1
    win["train"] = (first, end)
    assert win["policy"][1] + int(lag) < int(outer[0]), "外层截点统一拟合要求 策略窗末周 + lag < 外层起点"
    if reason is None and end - first + 1 < min_train_weeks:
        reason = f"训练窗只剩 {max(0, end - first + 1)} 周，少于 {min_train_weeks} 周"
    return FoldSpec(name, int(lag), (int(outer[0]), int(outer[1])), {k: win[k] for k in STEPS}, "separated",
                    "ok" if reason is None else "not_estimable", reason, ext)


def original_fold(first_week: int, train_max: int, valid_max: int, last_week: int) -> FoldSpec:
    """原三段切分：Train 训练，Valid 同时承担早停、调参、冠军选择、校准与策略拟合，OOT 评估。"""
    v = (train_max + 1, valid_max)
    return FoldSpec("O", 0, (valid_max + 1, last_week), {"train": (first_week, train_max), "select": v, "calib": v, "policy": v},
                    "original")


def screen_features(df: pd.DataFrame, groups: dict[str, list[str]], y: pd.Series, tr_mask: np.ndarray,
                    cfg: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """折内有监督与无监督初筛，只用该折训练窗：常量 / 高缺失 / 高相关剔除，再做高 IV 审计拦截。
    步骤与随机状态同 02 阶段（src/features/pipeline.engineer），原三段切分下结果必须与主流程完全一致（11 阶段会核对）。"""
    lk, seed = cfg["leakage"], cfg["seed"]
    cand = groups["static"] + groups["depth1"] + groups["depth2"]
    tr = df.loc[tr_mask, cand]
    kept, pre = prescreen(tr, cand, cfg, seed)
    n_iv = min(len(tr), cfg["prescreen"]["corr_sample_rows"])
    ivs = tr.sample(n_iv, random_state=seed)
    iv = audit_high_iv(ivs, y.loc[ivs.index], kept, lk["iv_suspect_threshold"], lk["iv_review_whitelist"] or {})
    final = set(kept) - set(iv["blocked"])
    out = {k: [c for c in v if c in final] for k, v in groups.items()}
    return out, {"n_candidates": len(cand), "n_after_prescreen": len(kept), "iv_blocked": iv["blocked"],
                 "n_final": sum(len(v) for v in out.values())}


def base_table(ctx: RunContext) -> tuple[pd.DataFrame, dict[str, list[str]], pd.Series, np.ndarray, pd.DataFrame]:
    """主流程同级别（full）规则下的未初筛特征宽表（DuckDB SQL + 业务特征，均不依赖标签），只构建一次，各折共用。"""
    sp = pd.read_parquet(ctx.processed / "split.parquet")
    sc = ctx.schema
    df, groups, _ = build(ctx, sp, ctx.cfg)
    df = df.rename(columns={"case_id": sc["id"]})
    if len(df) != len(sp) or not (df[sc["id"]].to_numpy() == sp[sc["id"]].to_numpy()).all():
        raise ValueError("特征表与切分表行次序不一致")
    groups = {k: groups[k] for k in ("static", "depth1", "depth2")}
    assert_model_features(df, groups["static"] + groups["depth1"] + groups["depth2"], ctx.cfg)
    y = pd.Series(sp[sc["target"]].to_numpy(), index=df.index, name="y")
    return df, groups, y, sp[sc["week"]].to_numpy(), sp


def spec_from_record(r: dict[str, Any]) -> FoldSpec:
    """由 rolling_folds.csv 的一行还原折定义（12 阶段复用 11 阶段的折，避免两处各算一遍）。"""
    win = {k: (int(r[f"{k}_start"]), int(r[f"{k}_end"])) for k in STEPS}
    return FoldSpec(str(r["fold"]), int(r["lag_weeks"]), (int(r["outer_start"]), int(r["outer_end"])), win, str(r["protocol"]),
                    str(r["status"]), None, {k: int(r[f"{k}_extended_weeks"]) for k in STEPS})
