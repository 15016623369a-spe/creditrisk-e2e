"""按 WEEK_NUM 严格升序切分 Train / Valid / OOT；随机分层切分仅供消融对照。"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "valid", "oot")


def week_split(week: pd.Series, train_max: int, valid_max: int) -> pd.Series:
    """Train: week<=train_max；Valid: train_max<week<=valid_max；OOT: week>valid_max。不做任何打乱。"""
    if not train_max < valid_max:
        raise ValueError("切分边界必须 train_max < valid_max")
    out = np.where(week <= train_max, "train", np.where(week <= valid_max, "valid", "oot"))
    return pd.Series(out, index=week.index, name="split")


def ratio_week_bounds(week: pd.Series, train: float, valid: float) -> tuple[int, int]:
    """按周序号比例换算边界（ieee_cis 使用）：前 train 比例的周为 Train，以此类推。"""
    w = np.sort(week.unique())
    return int(w[int(np.ceil(len(w) * train)) - 1]), int(w[int(np.ceil(len(w) * (train + valid))) - 1])


def stratified_random_split(y: pd.Series, ratios: dict[str, float], seed: int) -> pd.Series:
    """随机分层切分（对照 B 专用，主流程禁用）。"""
    rng = np.random.default_rng(seed)
    out = np.empty(len(y), dtype=object)
    yv = y.to_numpy()
    for cls in np.unique(yv):
        ix = rng.permutation(np.flatnonzero(yv == cls))
        a = int(round(len(ix) * ratios["train"]))
        b = int(round(len(ix) * (ratios["train"] + ratios["valid"])))
        out[ix[:a]], out[ix[a:b]], out[ix[b:]] = SPLITS
    return pd.Series(out, index=y.index, name="split")
