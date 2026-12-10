"""主表读取与 smoke / dev / full 按 WEEK_NUM 分层抽样；全量模式校验真实数据规模。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import RunContext


def week_stratified_sample(df: pd.DataFrame, week: str, target: str, n: int | None, seed: int) -> pd.DataFrame:
    """按 (周, 标签) 联合分层等比例抽样：保留全部周次与各周坏账率，原始行序不变。"""
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    frac, keep = n / len(df), []
    for _, ix in sorted(df.groupby([week, target]).indices.items()):
        k = max(1, int(round(len(ix) * frac)))                    # 每格至少 1 行，保证每周两类都在
        keep.append(rng.choice(ix, size=min(k, len(ix)), replace=False))
    return df.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)


def load_base(ctx: RunContext) -> pd.DataFrame:
    """返回 id / target / WEEK_NUM / date_decision（若有）/ MONTH（若有）。"""
    sc = ctx.schema
    if ctx.dataset == "home_credit_2024":
        df = pd.read_parquet(ctx.raw_dir / "train_base.parquet")
        df[sc["date"]] = pd.to_datetime(df[sc["date"]]).dt.normalize()
    else:
        df = pd.read_csv(ctx.raw_dir / "train_transaction.csv", usecols=[sc["id"], sc["target"], "TransactionDT"])
        df[sc["week"]] = (df["TransactionDT"] // (7 * 86400)).astype(int)
        df[sc["week"]] -= df[sc["week"]].min()
    if ctx.mode == "full" and ctx.data_source == "kaggle":
        ds = ctx.cfg["dataset"]
        if len(df) < ds["full_min_rows"][ctx.dataset]:
            raise ValueError(f"主表仅 {len(df)} 行，低于官方训练集规模，拒绝以全量模式运行")
        want = ds.get("full_n_weeks", {}).get(ctx.dataset)
        if want and df[sc["week"]].nunique() != want:
            raise ValueError(f"WEEK_NUM 取值 {df[sc['week']].nunique()} 个，期望 {want} 个")
    return week_stratified_sample(df, sc["week"], sc["target"], ctx.mcfg["n_rows"], ctx.cfg["seed"])


def load_audit_group(ctx: RunContext, ids: pd.Series, column: str | None = None) -> np.ndarray:
    """仅供事后审计：从原始 person_1 读取申请人行（num_group1 = 0）的某一列（默认性别），读取的是归并前的原始取值。
    读取结果不进入任何特征表或模型；该列本身在 compliance.protected_attributes_dropped 中，被 leakage_guard 硬拦截。"""
    import duckdb

    from src.features.duckdb_feature_engine import TABLES
    col = column or ctx.cfg["compliance"]["fairness_audit_column"]
    files = sorted(ctx.raw_dir.glob(TABLES["person_1"][0]))
    lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
    g = duckdb.sql(f"SELECT case_id, CAST({col} AS VARCHAR) AS g FROM read_parquet({lst}, union_by_name = true) "
                   f"WHERE num_group1 = 0").df()
    if g["case_id"].duplicated().any():
        raise ValueError("person_1 申请人行不唯一")
    return ids.map(g.set_index("case_id")["g"]).to_numpy(dtype=object)
