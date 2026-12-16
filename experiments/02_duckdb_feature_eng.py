"""阶段2：DuckDB 多层 Parquet 特征构建 + 业务特征 + 防穿越与合规拦截 + 审批时可用性规则 + Train 上的初筛与高 IV 审计。
主体逻辑在 src/features/pipeline.py（engineer），本脚本只负责读写。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.features.pipeline import engineer
from src.utils.config import context_from_cli
from src.utils.reproducibility import save_json, track_stage


def main() -> None:
    ctx = context_from_cli("02 duckdb feature engineering")
    with track_stage("02_duckdb_feature_eng", ctx.run_meta) as info:
        sp = pd.read_parquet(ctx.processed / "split.parquet")
        out, groups, audit_info = engineer(ctx, sp)
        out.to_parquet(ctx.processed / "features.parquet", index=False)
        save_json(groups, ctx.processed / "feature_groups.json")
        info.update(n_features={k: len(v) for k, v in groups.items()})
        ctx.save(audit_info, "feature_audit.json")
    iv = audit_info["high_iv_audit"]
    pre = audit_info["prescreen"]
    print({k: len(v) for k, v in groups.items()}, "blocked:", iv["blocked"], "prescreen dropped:", pre["n_in"] - pre["n_out"],
          "| availability:", {r["table"]: r["rows_excluded"] for r in audit_info["availability"].get("tables", [])})


if __name__ == "__main__":
    main()
