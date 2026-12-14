"""实验脚本共用：读取特征宽表、切分与特征分组，并在入口处执行防穿越硬拦截。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.leakage_guard import assert_model_features
from src.utils.config import RunContext
from src.utils.reproducibility import load_json


@dataclass
class ModelData:
    df: pd.DataFrame                  # 全部行：特征 + y / week / split / amount
    groups: dict[str, list[str]]      # static / depth1 / depth2
    extra: dict[str, list[str]] = field(default_factory=dict)

    @property
    def static(self) -> list[str]:
        return self.groups["static"]

    @property
    def full(self) -> list[str]:
        """Depth=0 + Depth=1（V1 及 GBDT 基础特征集）。"""
        return self.groups["static"] + self.groups["depth1"]

    def mask(self, split: str) -> np.ndarray:
        return (self.df["split"] == split).to_numpy()

    def part(self, split: str) -> pd.DataFrame:
        return self.df[self.mask(split)]


def assert_fresh(newer: Path, *older: Path) -> None:
    """下游文件必须存在且不早于上游文件，防止误用上一次运行残留的中间产物。"""
    for o in older:
        if not newer.exists() or not o.exists():
            raise FileNotFoundError(f"缺少 {newer.name if not newer.exists() else o.name}，请按 01→06 顺序运行")
        if newer.stat().st_mtime < o.stat().st_mtime:
            raise RuntimeError(f"{newer.name} 早于上游 {o.name}，是过期产物，请重新运行生成它的阶段")


def model_data_from(features: pd.DataFrame, groups: dict[str, list[str]], sp: pd.DataFrame, ctx: RunContext,
                    cfg: dict | None = None) -> ModelData:
    """由内存中的特征表、分组与切分组装 ModelData，并按 cfg（缺省 ctx.cfg）执行训练前硬拦截。"""
    sc = ctx.schema
    df = features.merge(sp, on=sc["id"], validate="one_to_one")
    df = df.rename(columns={sc["target"]: "y", sc["week"]: "week"})
    amt = sc.get("amount")
    df["amount"] = df[amt].astype("float64").fillna(df[amt].median()) if amt in df.columns else 1.0
    d = ModelData(df, {k: groups[k] for k in ("static", "depth1", "depth2")})
    assert_model_features(df, d.full + d.groups["depth2"], cfg or ctx.cfg)      # 训练前硬拦截
    return d


def load_model_data(ctx: RunContext) -> ModelData:
    f, s = ctx.processed / "features.parquet", ctx.processed / "split.parquet"
    assert_fresh(f, s)
    return model_data_from(pd.read_parquet(f), load_json(ctx.processed / "feature_groups.json"), pd.read_parquet(s), ctx)


def save_preds(ctx: RunContext, d: ModelData, preds: dict[str, np.ndarray], name: str) -> None:
    pd.DataFrame({"id": d.df[ctx.schema["id"]], "split": d.df["split"], "week": d.df["week"], "y": d.df["y"],
                  "amount": d.df["amount"], **preds}).to_parquet(ctx.processed / f"{name}.parquet", index=False)
