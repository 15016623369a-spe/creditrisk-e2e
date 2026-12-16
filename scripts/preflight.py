"""运行前检查（run_all.sh 的第一步）：在任何耗时训练之前发现缺失与不一致。

检查依赖、原始数据与必要字段、可用性规则引用的字段、合规配置格式、输出目录可写，并报告每个研究基准
（R0/R1/R3）将被复用、重建还是尚待构建。新环境没有缓存属于正常情况（报告为待构建，由 build_references 阶段自动重建）。
硬错误以非零状态退出；结果写入 artifacts/<mode>/preflight.json。

用法：python scripts/preflight.py [--smoke | --dev | --full]
"""
from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb
import pandas as pd

from src.data import references as refs
from src.data.availability import load_rules
from src.data.leakage_guard import protected_features
from src.features.duckdb_feature_engine import TABLES
from src.utils.config import ROOT, context_from_cli
from src.utils.reproducibility import load_json

PACKAGES = ("duckdb", "pandas", "numpy", "pyarrow", "sklearn", "scipy", "lightgbm", "xgboost", "catboost", "optuna", "shap", "yaml", "matplotlib")


def _cols(files: list[Path]) -> set[str]:
    lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
    return {r[0] for r in duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet({lst}, union_by_name = true)").fetchall()}


def _period_cooccurrence(files: list[Path], groups: list[dict]) -> dict[str, dict[str, int]]:
    """真实数据上的还款期组结构：同组的年、月必须在同样的行上非空；组内逾期天数 / 金额只出现在本组年月非空的行上。"""
    lst = "[" + ", ".join("'" + str(f).replace("'", "''") + "'" for f in files) + "]"
    out = {}
    for g in groups:
        y, m = g["year"], g["month"]
        other = [f for f in g["fields"] if f not in (y, m)]
        q = (f"SELECT count(*) AS rows, count_if({y} IS NOT NULL AND {m} IS NULL) AS year_without_month, "
             f"count_if({y} IS NULL AND {m} IS NOT NULL) AS month_without_year, "
             f"count_if(({' OR '.join(f'{f} IS NOT NULL' for f in other) or 'FALSE'}) AND ({y} IS NULL OR {m} IS NULL)) AS fields_outside_group "
             f"FROM read_parquet({lst}, union_by_name = true)")
        out[g["name"]] = {k: int(v) for k, v in duckdb.sql(q).df().iloc[0].items()}
    return out


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    for p in PACKAGES:
        try:
            importlib.import_module(p)
        except ImportError as e:
            errors.append(f"缺少依赖 {p}：{e}")
    ctx = context_from_cli("preflight")
    sc = ctx.schema
    report: dict = {"raw_dir_source": ctx.data_source, "errors": errors, "warnings": warnings}
    if ctx.dataset == "home_credit_2024":
        base = ctx.raw_dir / "train_base.parquet"
        if not base.exists():
            errors.append(f"缺少 {base.name}")
        else:
            miss = {sc["id"], sc["target"], sc["week"], sc["date"]} - _cols([base])
            if miss:
                errors.append(f"train_base 缺少字段 {sorted(miss)}")
        found = {t: sorted(ctx.raw_dir.glob(pat)) for t, (pat, _) in TABLES.items()}
        found = {t: f for t, f in found.items() if f}
        required = set()
        for f in sorted((ROOT / "sql").glob("0[1-4]_*.sql")):
            m = re.search(r"--\s*requires:\s*(.+)", f.read_text(encoding="utf-8"))
            required |= {x.strip() for x in m.group(1).split(",")} if m else set()
        for t in sorted(required - set(found)):
            errors.append(f"核心 SQL 需要的原始表 {t} 不存在（模式 {TABLES[t][0]}）")
        report["tables_found"] = {t: len(f) for t, f in found.items()}
        rules = load_rules()
        for t, spec in (rules.get("tables") or {}).items():
            if t not in found:
                continue
            cols = _cols(found[t])
            refd = []
            if spec.get("row_event"):
                refd.append(spec["row_event"]["column"])
            if spec.get("result_mask"):
                refd += spec["result_mask"]["late_times"] + spec["result_mask"]["fields"]      # 时间列与遮罩目标都要存在
            for g in spec.get("period_groups", []):
                refd += [g["year"], g["month"], *g["fields"]]
            if spec.get("parent"):
                refd += spec["parent"]["key"]
            missing = sorted(set(refd) - cols)
            if missing:
                # 真实数据上规则字段缺失（例如字段名拼错）会让规则静默失效：直接报错；合成 / 简化数据只告警
                (errors if ctx.data_source == "kaggle" else warnings).append(
                    f"可用性规则引用的字段在 {t} 中不存在（对应规则不生效）：{missing}")
            if spec.get("period_groups") and not missing:
                report.setdefault("period_group_cooccurrence", {})[t] = co = _period_cooccurrence(found[t], spec["period_groups"])
                for name, c in co.items():
                    bad = c["year_without_month"] + c["month_without_year"] + c["fields_outside_group"]
                    if bad:
                        (errors if ctx.data_source == "kaggle" else warnings).append(
                            f"{t} 还款期组 {name} 的年月 / 字段共现结构与规则不符（年有月无 {c['year_without_month']:,}、"
                            f"月有年无 {c['month_without_year']:,}、组外字段非空 {c['fields_outside_group']:,}）：年月配对可能有误")
        cp = ctx.cfg["compliance"]
        try:
            protected_features([], cp["protected_attributes_dropped"] + cp["protected_attributes_age"])
        except ValueError as e:
            errors.append(str(e))
        if "person_1" in found and cp["fairness_audit_column"] not in _cols(found["person_1"]):
            errors.append(f"公平性审计列 {cp['fairness_audit_column']} 不在 person_1 中")
    for d in (ctx.processed, ctx.artifacts):
        d.mkdir(parents=True, exist_ok=True)
        if not os.access(d, os.W_OK):
            errors.append(f"输出目录不可写：{d}")
    # 研究基准缓存状态（需要 01–04 的产物才能计算完整输入清单）
    sp_path, g4_path = ctx.processed / "split.parquet", ctx.artifacts / "gbdt_metrics.json"
    status = {}
    if ctx.dataset == "home_credit_2024":
        if sp_path.exists() and g4_path.exists():
            sp = pd.read_parquet(sp_path)
            depth2 = bool(load_json(g4_path)["depth2_decision"]["used"])
            for v in refs.VARIANTS:
                st, diff = refs.status(ctx, v, refs.expected_inputs(ctx, v, sp, depth2))
                status[v] = {"reuse": "复用缓存", "missing": "缺失，将在 build_references 阶段重建",
                             "stale": f"已过期（{', '.join(diff)}），将在 build_references 阶段重建"}[st]
        else:
            status = {v: "待构建：01–04 尚未产出切分与 Depth=2 取舍，build_references 阶段将自动构建" for v in refs.VARIANTS}
    report["references"] = status
    ctx.save(report, "preflight.json")
    for e in errors:
        print("ERROR", e)
    for w in warnings:
        print("WARN ", w)
    for v, s in status.items():
        print(f"研究基准 {v}：{s}")
    print("预检：", "失败" if errors else "通过")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
