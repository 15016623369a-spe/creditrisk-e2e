"""新版漂移治理消融（P1-3）：漂移判定、消融组定义与“覆盖变化 / 已观测取值变化”拆解。

漂移判定与 05 阶段对照 D 相同，只看 训练窗 → 选模窗（不看外层回放）：
整体 CSI > csi_threshold，或选模窗中样本足够的任一周 PSI > weekly_psi_threshold。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.leakage_guard import derived_features
from src.evaluation.folds import source_of
from src.metrics.risk_metrics import compute_csi, compute_psi, psi_by_group


def identify_drift(df: pd.DataFrame, feats: list[str], tr: np.ndarray, va: np.ndarray, week: np.ndarray,
                   ab: dict[str, Any], jump_threshold: float) -> pd.DataFrame:
    """返回逐特征表：csi、max_weekly_psi、drift（是否触发漂移规则）、coverage_jump（缺失率变化 > 阈值）、system_timestamp。"""
    csi = compute_csi(df.loc[tr, feats], df.loc[va, feats], feats)
    vw = pd.Series(week[va])
    big = [w for w, n in vw.value_counts().items() if n >= ab["weekly_psi_min_rows"]]
    vb = va & np.isin(week, big)
    wk_psi = {}
    for c in feats:
        if not big:
            wk_psi[c] = np.nan
        elif pd.api.types.is_numeric_dtype(df[c]):
            wk_psi[c] = max(psi_by_group(df.loc[tr, c], df.loc[vb, c], week[vb]).values())
        else:
            wk_psi[c] = max(compute_psi(df.loc[tr, c], df.loc[vb & (week == w), c])[0] for w in big)
    csi["max_weekly_psi_valid"] = csi["feature"].map(wk_psi)
    csi["drift"] = (csi["csi"] > ab["csi_threshold"]) | (csi["max_weekly_psi_valid"].fillna(0) > ab["weekly_psi_threshold"])
    miss_tr, miss_va = df.loc[tr, feats].isna().mean(), df.loc[va, feats].isna().mean()
    csi["missing_train"] = csi["feature"].map(miss_tr)
    csi["missing_select"] = csi["feature"].map(miss_va)
    csi["coverage_jump"] = (csi["missing_select"] - csi["missing_train"]).abs() > jump_threshold
    sys_ts = set(derived_features(feats, ab["system_timestamp_columns"]))
    csi["system_timestamp"] = csi["feature"].isin(sys_ts)
    csi["source"] = csi["feature"].map(lambda c: source_of(c)[0])
    return csi


def factorial_arms(feats: list[str], drift: pd.DataFrame, importance: pd.Series, low_share: float,
                   n_random: int, seed: int) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """各消融组的入模特征（保持 feats 原顺序）。

    R = 触发漂移规则的特征；J = 其中缺失率突变（覆盖变化）的；S = 系统时间戳派生特征。
    允许保留池 A = R − J − S。K = 旧 D1 规则在 A 中保留的数量（重要度排名位于全部特征前 1 − low_share）。
      D0 全特征；D1 删除全部 R；D2 只删除 J；D3 删除 R 后按重要度从 A 中放回前 K 个；
      D4 删除 R 后从 A 中随机放回 K 个，各来源表的数量与 D3 相同，重复 n_random 个种子。D5（时间衰减）用 D0 的特征。"""
    d = drift.set_index("feature").reindex(feats)
    R = [c for c in feats if bool(d.loc[c, "drift"])]
    J = [c for c in R if bool(d.loc[c, "coverage_jump"])]
    S = {c for c in R if bool(d.loc[c, "system_timestamp"])}
    A = [c for c in R if c not in set(J) and c not in S]
    rank = importance.reindex(feats).fillna(0.0).rank(ascending=False, method="first")
    high = rank <= len(feats) * (1 - low_share)
    K = int(sum(bool(high[c]) for c in A))
    top = sorted(A, key=lambda c: rank[c])[:K]
    base = [c for c in feats if c not in set(R)]

    def with_back(back: set[str]) -> list[str]:
        return [c for c in feats if c not in set(R) or c in back]

    arms = {"D0": list(feats), "D1": base, "D2": [c for c in feats if c not in set(J)], "D3": with_back(set(top))}
    by_src = pd.Series({c: d.loc[c, "source"] for c in A}, dtype=object)
    need = pd.Series([by_src[c] for c in top], dtype=object).value_counts() if top else pd.Series(dtype=int)
    for i in range(n_random):
        rng = np.random.default_rng([seed, i])
        pick: set[str] = set()
        for src, k in need.items():
            pool = sorted(by_src.index[by_src == src])
            pick |= set(rng.choice(pool, int(k), replace=False).tolist())
        arms[f"D4_s{i}"] = with_back(pick)
    # 某来源表的池子大小等于 D3 在该表放回的数量时，随机放回没有选择余地；所有来源都如此时 D4 与 D3 完全相同
    d4_sets = {frozenset(arms[f"D4_s{i}"]) for i in range(n_random)}
    info = {"n_features": len(feats), "n_drift": len(R), "n_coverage_jump": len(J), "n_system_timestamp_in_drift": len(S),
            "n_retain_pool": len(A), "K": K, "D3_retained": top, "D3_by_source": {str(k): int(v) for k, v in need.items()},
            "retain_pool_by_source": {str(k): int(v) for k, v in by_src.value_counts().items()},
            "D4_distinct_sets": len(d4_sets), "D4_identical_to_D3": d4_sets == {frozenset(arms["D3"])},
            "old_d1_kept": top}
    return arms, info


def observed_value_psi(train: pd.Series, other: pd.Series, min_rows: int) -> tuple[float, str | None]:
    """只比较非缺失取值的分布（切点来自训练期非缺失值）；后期非缺失少于 min_rows 时不可估计。"""
    a, b = train.dropna(), other.dropna()
    if len(a) < min_rows:
        return np.nan, "训练期非缺失值不足"
    if len(b) < min_rows:
        return np.nan, "后期非缺失值不足（几乎全缺失）"
    return float(compute_psi(a, b)[0]), None


def decompose(df: pd.DataFrame, feats: list[str], periods: dict[str, np.ndarray], segments: dict[str, np.ndarray],
              min_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐个漂移特征拆解：覆盖差异（表级有无记录 vs 有记录但字段缺失）、已观测取值漂移、客群内漂移。
    periods 必须含 train，其余（如 select / outer）与 train 比较；segments 为 {客群名: 布尔掩码}。"""
    rows, seg_rows = [], []
    tr = periods["train"]
    for c in feats:
        table, cnt = source_of(c)
        r: dict[str, Any] = {"feature": c, "source": table}
        for p, m in periods.items():
            x = df.loc[m, c]
            r[f"nonmissing_{p}"] = float(x.notna().mean())
            if cnt is not None and cnt in df.columns:
                has = df.loc[m, cnt].notna()
                r[f"has_record_{p}"] = float(has.mean())
                r[f"field_missing_given_record_{p}"] = float(x[has.to_numpy()].isna().mean()) if has.any() else np.nan
            if p != "train":
                r[f"csi_total_{p}"] = float(compute_psi(df.loc[tr, c], x)[0])
                r[f"csi_observed_{p}"], r[f"csi_observed_{p}_note"] = observed_value_psi(df.loc[tr, c], x, min_rows)
                r[f"coverage_delta_{p}"] = r[f"nonmissing_{p}"] - r["nonmissing_train"]
        rows.append(r)
        for g, gm in segments.items():
            for p, m in periods.items():
                if p == "train":
                    continue
                v, note = observed_value_psi(df.loc[tr & gm, c], df.loc[m & gm, c], min_rows)
                seg_rows.append({"feature": c, "segment": g, "period": p, "rows_train": int((tr & gm).sum()), "rows_period": int((m & gm).sum()),
                                 "nonmissing_train": float(df.loc[tr & gm, c].notna().mean()) if (tr & gm).any() else np.nan,
                                 "nonmissing_period": float(df.loc[m & gm, c].notna().mean()) if (m & gm).any() else np.nan,
                                 "csi_observed": v, "note": note})
    return pd.DataFrame(rows), pd.DataFrame(seg_rows)
