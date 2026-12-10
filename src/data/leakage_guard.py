"""自动防穿越守卫：时间列/原始日期列硬拦截、受保护属性合规拦截、切分次序校验、高 IV 预警、缺失率突变检测。"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.features.domain_features import DOM_SOURCES
from src.metrics.risk_metrics import compute_woe_iv


class LeakageError(RuntimeError):
    """检测到确定性的数据穿越。"""


class ComplianceError(LeakageError):
    """受保护属性（或由其派生的特征）进入了模型特征集合。"""


_RAW_NAME = re.compile(r"^(?P<name>.+)_(?P<num>\d+)[A-Z]$")


def _stem_pattern(raw: str) -> re.Pattern[str]:
    """原始列 sex_738L -> 匹配 sex_738L、PER0_sex_738L、APP_sex_738L_mode、birth_259_DAYS 等全部衍生名。"""
    m = _RAW_NAME.match(raw)
    if not m:
        raise ValueError(f"受保护属性列名不符合“名称_编号+后缀”格式：{raw}")
    return re.compile(rf"(?:^|_){re.escape(m['name'])}_{m['num']}(?:[A-Z]|_DAYS)(?:_|$)")


def derived_features(features: list[str], raw_columns: list[str]) -> list[str]:
    """返回由给定原始列直接或间接派生的特征（保持输入顺序）：
    1. 名称含该列“名称_编号”词干的原始列与各级聚合列；
    2. 来源列（DOM_SOURCES）中含上述列的业务衍生特征。
    """
    pats = [_stem_pattern(r) for r in raw_columns]

    def hit(name: str) -> bool:
        return any(p.search(name) for p in pats)
    return [f for f in features if hit(f) or any(hit(s) for s in DOM_SOURCES.get(f, ()))]


def protected_features(features: list[str], raw_columns: list[str]) -> list[str]:
    """受保护原始列（性别/婚姻/年龄等）的全部派生特征。"""
    return derived_features(features, raw_columns)


def forbidden_values(df: pd.DataFrame, features: list[str], rules: list[dict[str, Any]]) -> dict[str, list[str]]:
    """枚举值合规检查：按 compliance.enum_value_remediation，返回仍含被归并取值（如 HANDICAPPED*）的字符串特征及其取值。"""
    bad: dict[str, list[str]] = {}
    for r in rules:
        for c in derived_features([f for f in features if f in df.columns], [r["column"]]):
            s = df[c]
            if pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
                continue
            vals = (s.cat.remove_unused_categories().cat.categories if isinstance(s.dtype, pd.CategoricalDtype)   # 只看实际出现的取值
                    else s.dropna().unique())
            hit = sorted({str(v) for v in vals if str(v).startswith(r["merge_values_prefix"])})
            if hit:
                bad[c] = hit
    return bad


def forbidden_features(df: pd.DataFrame, features: list[str], forbidden: list[str], raw_date_pattern: str) -> list[str]:
    """返回不允许入模的列：黑名单时间/主键列、未转换的 D 后缀日期列、DATE/TIMESTAMP 类型列。"""
    pat = re.compile(raw_date_pattern)
    bad = []
    for c in features:
        dtype = df[c].dtype if c in df.columns else None
        is_dt = dtype is not None and (pd.api.types.is_datetime64_any_dtype(dtype) or str(dtype).startswith("date"))
        if c in forbidden or pat.search(c) or is_dt:
            bad.append(c)
    return bad


def assert_model_features(df: pd.DataFrame, features: list[str], cfg: dict[str, Any]) -> None:
    """训练前硬性拦截；任何违规直接抛错，不做静默剔除。"""
    lk = cfg["leakage"]
    bad = forbidden_features(df, features, lk["forbidden_columns"], lk["raw_date_pattern"])
    if bad:
        raise LeakageError(f"禁止入模的时间/日期/主键列: {bad[:20]}")
    prot = protected_features(features, (cfg.get("compliance") or {}).get("protected_attributes_dropped") or [])
    if prot:
        raise ComplianceError(f"受保护属性（性别/婚姻/家庭状况）及其衍生特征禁止入模: {prot[:20]}")
    vals = forbidden_values(df, features, (cfg.get("compliance") or {}).get("enum_value_remediation") or [])
    if vals:
        raise ComplianceError(f"特征中仍含应归并的合规敏感枚举值: {vals}")


def assert_no_overlap(ids: pd.Series, split: pd.Series) -> dict[str, int]:
    """同一主键不得重复，也不得跨越多个切分。"""
    if ids.duplicated().any():
        raise LeakageError(f"主键重复 {int(ids.duplicated().sum())} 条")
    parts = {s: set(ids[split == s]) for s in split.unique()}
    names = list(parts)
    res = {f"{a}&{b}": len(parts[a] & parts[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    if any(res.values()):
        raise LeakageError(f"切分索引重叠: {res}")
    return res


def assert_time_order(week: pd.Series, split: pd.Series) -> dict[str, list[int]]:
    """Train 最大周 < Valid 最小周，Valid 最大周 < OOT 最小周（严格递增，无重叠周）。"""
    rng = {s: [int(week[split == s].min()), int(week[split == s].max())] for s in ("train", "valid", "oot")}
    if not (rng["train"][1] < rng["valid"][0] and rng["valid"][1] < rng["oot"][0]):
        raise LeakageError(f"切分周次交叉: {rng}")
    return rng


def quick_iv(x: pd.Series, y: pd.Series, bins: int = 10) -> float:
    """等频快速 IV（仅供审计预警；入模 IV 由 binning_woe 在 Train 上计算）。"""
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
        v = x.to_numpy(dtype=float, na_value=np.nan)
        ok = v[~np.isnan(v)]
        if len(ok) == 0:
            return 0.0
        edges = np.unique(np.quantile(ok, np.linspace(0, 1, bins + 1)[1:-1]))
        b = np.where(np.isnan(v), -1, np.searchsorted(edges, v, side="left"))
    else:
        b = x.astype(object).where(x.notna(), "Missing").astype(str).to_numpy()
    return compute_woe_iv(b, y)[1]


def audit_high_iv(train: pd.DataFrame, y: pd.Series, features: list[str], threshold: float,
                  whitelist: dict[str, str]) -> dict[str, Any]:
    """拦截 IV > threshold 的特征；仅当人工核查清单给出理由时放行。"""
    iv = {c: quick_iv(train[c], y) for c in features}
    flagged = {c: v for c, v in sorted(iv.items(), key=lambda t: -t[1]) if v > threshold}
    return {"threshold": threshold, "n_checked": len(features),
            "flagged": [{"feature": c, "iv": v, "action": "released" if c in whitelist else "blocked",
                         "review_reason": whitelist.get(c, "未经人工核查，自动剔除")} for c, v in flagged.items()],
            "blocked": [c for c in flagged if c not in whitelist],
            "top20_iv": dict(sorted(iv.items(), key=lambda t: -t[1])[:20])}


def audit_missing_jump(train: pd.DataFrame, other: pd.DataFrame, features: list[str],
                       jump: float) -> list[dict[str, Any]]:
    """缺失率突变检测：仅记录告警，不参与特征决策。"""
    a, b = train[features].isna().mean(), other[features].isna().mean()
    d = (b - a).abs().sort_values(ascending=False)
    return [{"feature": c, "train_missing": a[c], "other_missing": b[c]} for c in d.index[d > jump]]
