"""DuckDB 特征引擎：注册多层级 Parquet 视图、未来日期审计、按序执行 sql/*.sql 生成客户级宽表。"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.data.availability import create_views, load_rules
from src.utils.config import ROOT

# 逻辑表名 -> (文件匹配模式, depth)。同一逻辑表的多个分片按列名合并读取。
TABLES: dict[str, tuple[str, int]] = {
    "static_0": ("train_static_0_*.parquet", 0), "static_cb_0": ("train_static_cb_0.parquet", 0),
    "applprev_1": ("train_applprev_1_*.parquet", 1), "credit_bureau_a_1": ("train_credit_bureau_a_1_*.parquet", 1),
    "credit_bureau_b_1": ("train_credit_bureau_b_1.parquet", 1), "person_1": ("train_person_1.parquet", 1),
    "tax_registry_a_1": ("train_tax_registry_a_1.parquet", 1), "tax_registry_b_1": ("train_tax_registry_b_1.parquet", 1),
    "tax_registry_c_1": ("train_tax_registry_c_1.parquet", 1), "debitcard_1": ("train_debitcard_1.parquet", 1),
    "deposit_1": ("train_deposit_1.parquet", 1), "other_1": ("train_other_1.parquet", 1),
    "applprev_2": ("train_applprev_2.parquet", 2), "person_2": ("train_person_2.parquet", 2),
    "credit_bureau_a_2": ("train_credit_bureau_a_2_*.parquet", 2), "credit_bureau_b_2": ("train_credit_bureau_b_2.parquet", 2),
}
CORE_SQL = {"01", "02", "03", "04"}                 # 规范要求的 4 个 SQL，缺表直接报错
GROUP_OF_SQL = {"01": "static", "02": "depth1", "03": "depth1", "04": "depth1", "05": "depth1", "06": "depth2"}
PAD = "ZPAD"
RAW_DATE = re.compile(r"_\d+D$")
WL_SUFFIX = "_WL"                                    # 未来日期白名单列在原始视图中的后缀


def _sql_str(v: str) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def _lit(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def connect(raw_dir: Path, cohort: pd.DataFrame, cfg: dict[str, Any], tmp_dir: Path,
            availability_level: str | None = None) -> tuple[duckdb.DuckDBPyConnection, dict[str, list[Path]]]:
    """cohort 需含 case_id 与 date_decision（DATE）。返回连接与实际存在的表文件。

    视图两层：src_<表> 为原始数据（白名单日期改名、合规枚举归并、占位列），供审计；
    raw_<表> 为按 configs/feature_availability.yaml 处理后的审批时可用数据，所有特征 SQL 只读 raw_<表>。
    availability_level 缺省取规则文件中的 level（主流程 full）。"""
    rt = cfg["runtime"]
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET threads={int(rt['sql_threads'])}")
    con.execute(f"SET memory_limit='{rt['sql_memory_limit']}'")
    con.execute(f"SET temp_directory={_lit(tmp_dir)}")
    con.execute("SET VARIABLE masked_null = ?", [cfg["dataset"]["masked_null_token"]])
    con.execute("SET VARIABLE sentinel_years = ?", [int(cfg["leakage"]["sentinel_future_years"])])
    con.register("cohort_df", cohort[["case_id", "date_decision"]])
    con.execute("CREATE TABLE cohort AS SELECT case_id, CAST(date_decision AS DATE) AS date_decision FROM cohort_df")
    found: dict[str, list[Path]] = {}
    whitelist = set(cfg["leakage"].get("future_date_whitelist") or {})
    enum_rules = (cfg.get("compliance") or {}).get("enum_value_remediation") or []
    pads = ", ".join([f"NULL::VARCHAR AS {PAD}_0{s}" for s in "DMLT"] + [f"NULL::DOUBLE AS {PAD}_0{s}" for s in "PA"]
                     + [f"NULL::VARCHAR AS {PAD}_1D{WL_SUFFIX}"])
    for name, (pattern, _) in TABLES.items():
        files = sorted(raw_dir.glob(pattern))
        if files:
            lst = "[" + ", ".join(_lit(f) for f in files) + "]"
            src = f"read_parquet({lst}, union_by_name = true)"
            # 白名单日期列改名为 *D_WL：不再匹配通用 _\d+D$ 未来置空规则，由 norm() 的白名单分支转带符号天数
            cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
            wl = [c for c in cols if c in whitelist]
            # 合规枚举值归并（compliance.enum_value_remediation）：在原始视图层把被归并取值替换掉，所有下游聚合口径一致
            fix = [r for r in enum_rules if r["column"] in cols]
            star = "*" + (" REPLACE (" + ", ".join(
                f"CASE WHEN starts_with(CAST({r['column']} AS VARCHAR), {_sql_str(r['merge_values_prefix'])}) "
                f"THEN {_sql_str(r['merge_into'])} ELSE {r['column']} END AS {r['column']}" for r in fix) + ")" if fix else "")
            star += (" RENAME (" + ", ".join(f"{c} AS {c}{WL_SUFFIX}" for c in wl) + ")" if wl else "")
            con.execute(f"CREATE VIEW src_{name} AS SELECT {star}, {pads} FROM {src}")
            found[name] = files
    rules = load_rules()
    create_views(con, found, rules, availability_level or rules["level"])
    con.execute((ROOT / "sql" / "00_macros.sql").read_text(encoding="utf-8"))
    return con, found


def raw_date_columns(con: duckdb.DuckDBPyConnection, table: str) -> list[tuple[str, str, bool]]:
    """返回 [(视图列名, 原始列名, 是否白名单)]。白名单列在视图中带 _WL 后缀。"""
    out = []
    for c in (r[0] for r in con.execute(f"DESCRIBE src_{table}").fetchall()):
        if c.startswith(PAD):
            continue
        if c.endswith(WL_SUFFIX) and RAW_DATE.search(c[: -len(WL_SUFFIX)]):
            out.append((c, c[: -len(WL_SUFFIX)], True))
        elif RAW_DATE.search(c):
            out.append((c, c, False))
    return out


def audit_future_dates(con: duckdb.DuckDBPyConnection, found: dict[str, list[Path]], sentinel_years: int) -> dict[str, Any]:
    """逐表逐 D 列审计：
    - future：晚于 date_decision 的值数；非白名单列这些值在 norm() 中置 NULL，白名单列保留为负天数；
    - sentinel：晚于 date_decision 超过 sentinel_years 年的极端占位值数（所有列都计数；白名单列内置 NULL）。
    """
    out: dict[str, Any] = {}
    for t in found:
        cols = raw_date_columns(con, t)
        if not cols:
            continue
        parts = ", ".join(
            f"count({v}), count(*) FILTER (WHERE TRY_CAST({v} AS DATE) > k.date_decision), "
            f"count(*) FILTER (WHERE TRY_CAST({v} AS DATE) > k.date_decision + to_years({int(sentinel_years)})), "
            f"max(date_diff('day', k.date_decision, TRY_CAST({v} AS DATE)))"
            for v, _, _ in cols)
        row = con.execute(f"SELECT count(*), {parts} FROM src_{t} JOIN cohort k USING (case_id)").fetchone()
        per = {}
        for i, (_, orig, wl) in enumerate(cols):
            nn, fut, sen, mx = row[1 + 4 * i: 5 + 4 * i]
            per[orig] = {"non_null": int(nn), "future": int(fut), "sentinel": int(sen),
                         "max_days_after_decision": None if mx is None else int(mx), "whitelisted": wl,
                         "action": ("白名单：保留为负天数（剩余期限），哨兵值置空" if wl else "晚于审批日一律置空")}
        nulled = sum(v["sentinel"] if v["whitelisted"] else v["future"] for v in per.values())
        out[t] = {"rows_in_cohort": int(row[0]), "date_columns": len(cols),
                  "future_values_nulled": int(nulled),
                  "whitelist_future_kept": int(sum(v["future"] - v["sentinel"] for v in per.values() if v["whitelisted"])),
                  "sentinel_values": int(sum(v["sentinel"] for v in per.values())),
                  "columns_with_future": {c: v for c, v in per.items() if v["future"] > 0}}
    return out


def table_coverage(con: duckdb.DuckDBPyConnection, found: dict[str, list[Path]]) -> dict[str, Any]:
    out = {}
    for t, files in found.items():
        n, cust = con.execute(f"SELECT count(*), count(DISTINCT case_id) FROM src_{t} SEMI JOIN cohort USING (case_id)").fetchone()
        out[t] = {"files": [f.name for f in files], "depth": TABLES[t][1], "rows_in_cohort": n, "customers": cust}
    return out


def _requires(sql: str) -> list[str]:
    m = re.search(r"--\s*requires:\s*(.+)", sql)
    return [s.strip() for s in m.group(1).split(",")] if m else []


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """删占位列；数值 -> float32；字符串 -> category（降内存）；布尔 -> float32。"""
    df = df.loc[:, [c for c in df.columns if PAD not in c]]
    for c in df.columns:
        if c == "case_id":
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            df[c] = s.astype("float32")
        elif pd.api.types.is_numeric_dtype(s):
            df[c] = s.astype("float32")
        else:
            df[c] = s.astype("string").astype("category")
    return df


def build_features(con: duckdb.DuckDBPyConnection, cohort: pd.DataFrame, found: dict[str, list[Path]]
                   ) -> tuple[pd.DataFrame, dict[str, list[str]], list[dict[str, Any]]]:
    """依次执行 sql/0[1-9]*.sql，左连接到 cohort；返回宽表、特征分组与执行日志。"""
    out = cohort[["case_id"]].copy()
    groups: dict[str, list[str]] = {"static": [], "depth1": [], "depth2": []}
    log = []
    for f in sorted((ROOT / "sql").glob("0[1-9]_*.sql")):
        sql, key = f.read_text(encoding="utf-8"), f.name[:2]
        missing = [t for t in _requires(sql) if t not in found]
        if missing:
            if key in CORE_SQL:
                raise FileNotFoundError(f"{f.name} 缺少必需表 {missing}；data/raw 中现有表: {sorted(found)}")
            log.append({"sql": f.name, "skipped": True, "missing_tables": missing})
            continue
        t0 = time.perf_counter()
        feat = _tidy(con.execute(sql).df())
        if feat["case_id"].duplicated().any():
            raise ValueError(f"{f.name} 输出 case_id 重复")
        new = [c for c in feat.columns if c != "case_id"]
        clash = set(new) & set(out.columns)
        if clash:
            raise ValueError(f"{f.name} 特征名与已有列冲突: {sorted(clash)[:5]}")
        out = out.merge(feat, on="case_id", how="left", validate="one_to_one")
        groups[GROUP_OF_SQL[key]] += new
        log.append({"sql": f.name, "group": GROUP_OF_SQL[key], "n_features": len(new),
                    "customers": int(feat["case_id"].isin(cohort["case_id"]).sum()),
                    "coverage": float(feat["case_id"].isin(cohort["case_id"]).sum() / len(cohort)),
                    "seconds": time.perf_counter() - t0})
    if len(out) != len(cohort):
        raise ValueError("SQL 特征连接后行数变化")
    return out, groups, log
