"""审批时可用性规则的执行与审计（configs/feature_availability.yaml）。

视图分两层：src_<表> 是原始数据（只做白名单改名、枚举归并与占位列），raw_<表> 是按规则处理后的数据，
所有特征 SQL 只读 raw_<表>。规则依赖每条记录自身的时间与本笔申请的审批日（cohort.date_decision）：
- row_event：记录自身事件时间晚于审批日 → 整行剔除；conservative 级别再剔除同日与时间缺失/无法解析的行；
- result_mask：结果字段（状态、拒绝原因等）的代理可见时间晚于审批日 → 字段置空，并输出 known_flag 供比例类特征修正分母；
- parent：子表只保留父记录仍然存在的行（半连接，父键须事先验证唯一）；
- period_groups：还款年月晚于审批所在月 → 遮罩该组字段；同一行所有存在的组都在未来时整行剔除；
  conservative 再剔除同月/同年（只有年份时）与无法解析的组。
同一套布尔表达式既用于建视图，也用于审计计数，二者不会不一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import yaml

LEVELS = ("old", "applprev_rows", "full", "conservative")
DEFAULT_RULES = Path(__file__).resolve().parents[2] / "configs" / "feature_availability.yaml"


def load_rules(path: Path | None = None) -> dict[str, Any]:
    rules = yaml.safe_load((path or DEFAULT_RULES).read_text(encoding="utf-8"))
    if rules["level"] not in LEVELS:
        raise ValueError(f"未知的可用性级别 {rules['level']}")
    return rules


def at_least(level: str, ref: str) -> bool:
    return LEVELS.index(level) >= LEVELS.index(ref)


def _cols(con: duckdb.DuckDBPyConnection, view: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]


def _date(col: str) -> str:
    return f"TRY_CAST(s.{col} AS DATE)"


def _helpers(spec: dict[str, Any], cols: list[str], level: str) -> tuple[list[str], list[str], dict[str, str]]:
    """返回 (辅助列表达式, 剔除条件, 字段遮罩条件 {字段: 条件列})。辅助列均为非空布尔。"""
    h, ex, mask = [], [], {}
    cons = level == "conservative"
    re_ = spec.get("row_event")
    if re_ and re_["column"] in cols:
        d = _date(re_["column"])
        h += [f"COALESCE({d} > k.date_decision, FALSE) AS __fut",
              f"COALESCE({d} = k.date_decision, FALSE) AS __same",
              f"({d} IS NULL) AS __null"]
        if at_least(level, re_["from"]):
            ex.append("__fut" + (" OR __same OR __null" if cons else ""))
    rm = spec.get("result_mask")
    if rm:
        late = [f"COALESCE({_date(c)} > k.date_decision, FALSE)" for c in rm["late_times"] if c in cols] or ["FALSE"]
        h.append(f"({' OR '.join(late)}) AS __late")
        on = "__late" if at_least(level, rm["from"]) else "FALSE"
        h.append(f"({on}) AS __mask")
        mask.update({f: "__mask" for f in rm["fields"] if f in cols})
    groups = [g for g in spec.get("period_groups", []) if g["year"] in cols]
    if groups:
        dm = "(year(k.date_decision) * 12 + month(k.date_decision))"
        on = at_least(level, spec["period_from"])
        parts = []
        for g in groups:
            y = f"TRY_CAST(s.{g['year']} AS INTEGER)"
            mo = f"TRY_CAST(s.{g['month']} AS INTEGER)" if g["month"] in cols else "NULL"
            pnow = f"({y} * 12 + {mo})"
            fut = f"CASE WHEN {mo} IS NOT NULL THEN {pnow} > {dm} ELSE {y} > year(k.date_decision) END"
            same = f"CASE WHEN {mo} IS NOT NULL THEN {pnow} = {dm} ELSE {y} = year(k.date_decision) END"
            n = g["name"]
            h += [f"(s.{g['year']} IS NOT NULL) AS __pres_{n}",
                  f"COALESCE({fut}, FALSE) AS __fut_{n}",
                  f"COALESCE({same}, FALSE) OR (s.{g['year']} IS NOT NULL AND {y} IS NULL) AS __same_{n}"]
            eff = "FALSE" if not on else (f"(__fut_{n} OR __same_{n})" if cons else f"__fut_{n}")
            h.append(f"({eff}) AS __eff_{n}")
            mask.update({f: f"__eff_{n}" for f in g["fields"] if f in cols})
            parts.append(n)
        present = " OR ".join(f"__pres_{n}" for n in parts)
        all_future = " AND ".join(f"(NOT __pres_{n} OR __eff_{n})" for n in parts)
        ex.append(f"(({present}) AND {all_future})")
    return h, ex, mask


def create_views(con: duckdb.DuckDBPyConnection, found: dict[str, Any], rules: dict[str, Any], level: str | None = None) -> None:
    """为每张表创建 raw_<表>。登记了规则的表先建辅助视图 h_<表>；有父表的表在父表之后处理。"""
    level = level or rules["level"]
    specs = rules.get("tables") or {}
    for t in sorted(found, key=lambda x: "parent" in (specs.get(x) or {})):
        spec = specs.get(t)
        if not spec:
            con.execute(f"CREATE OR REPLACE VIEW raw_{t} AS SELECT * FROM src_{t}")
            continue
        cols = _cols(con, f"src_{t}")
        par = spec.get("parent")
        if par:
            if at_least(level, par["from"]) and par["table"] in found:
                on = " AND ".join(f"c.{x} = p.{x}" for x in par["key"])
                con.execute(f"CREATE OR REPLACE VIEW raw_{t} AS SELECT c.* FROM src_{t} c SEMI JOIN raw_{par['table']} p ON {on}")
            else:
                con.execute(f"CREATE OR REPLACE VIEW raw_{t} AS SELECT * FROM src_{t}")
            continue
        h, ex, mask = _helpers(spec, cols, level)
        if not h:                                   # 规则依赖的时间列都不存在：原样透传（结果字段视为已知），审计中只报行数
            flag = f", TRUE AS {spec['result_mask']['known_flag']}" if spec.get("result_mask") else ""
            con.execute(f"CREATE OR REPLACE VIEW h_{t} AS SELECT s.* FROM src_{t} s JOIN cohort k USING (case_id)")
            con.execute(f"CREATE OR REPLACE VIEW raw_{t} AS SELECT *{flag} FROM src_{t}")
            continue
        con.execute(f"CREATE OR REPLACE VIEW h_{t} AS SELECT s.*, {', '.join(h)} FROM src_{t} s JOIN cohort k USING (case_id)")
        hcols = [c.split(" AS ")[-1] for c in h]
        rep = (" REPLACE (" + ", ".join(f"CASE WHEN {cond} THEN NULL ELSE {f} END AS {f}" for f, cond in mask.items()) + ")") if mask else ""
        flag = (f", NOT __mask AS {spec['result_mask']['known_flag']}") if spec.get("result_mask") else ""
        where = f" WHERE NOT ({' OR '.join(ex)})" if ex else ""
        # 先在内层算出 known_flag，再在外层排除辅助列
        con.execute(f"CREATE OR REPLACE VIEW raw_{t} AS SELECT * EXCLUDE ({', '.join(hcols)}){rep}{flag} FROM h_{t}{where}")


def audit(con: duckdb.DuckDBPyConnection, found: dict[str, Any], rules: dict[str, Any], level: str | None = None) -> list[dict[str, Any]]:
    """逐表统计：原始行（cohort 内）、保留行、各互斥剔除原因的行数、字段遮罩行数。原始计数与级别无关，剔除计数随级别变化。"""
    level = level or rules["level"]
    out = []
    for t, spec in (rules.get("tables") or {}).items():
        if t not in found:
            continue
        n_src = con.execute(f"SELECT count(*) FROM src_{t} SEMI JOIN cohort USING (case_id)").fetchone()[0]
        n_raw = con.execute(f"SELECT count(*) FROM raw_{t} SEMI JOIN cohort USING (case_id)").fetchone()[0]
        rec: dict[str, Any] = {"table": t, "level": level, "rows_in_cohort": int(n_src), "rows_kept": int(n_raw),
                               "rows_excluded": int(n_src - n_raw)}
        if spec.get("parent"):
            rec["excluded_parent_missing"] = int(n_src - n_raw)
            out.append(rec)
            continue
        hc = _cols(con, f"h_{t}")
        q = []
        if "__fut" in hc:
            q += ["count(*) FILTER (WHERE __fut) AS raw_future_rows", "count(*) FILTER (WHERE __same) AS raw_same_day_rows",
                  "count(*) FILTER (WHERE __null) AS raw_time_missing_rows"]
        if "__late" in hc:
            q += ["count(*) FILTER (WHERE __late AND NOT __fut) AS raw_result_late_rows" if "__fut" in hc else
                  "count(*) FILTER (WHERE __late) AS raw_result_late_rows"]
        for g in spec.get("period_groups", []):
            n = g["name"]
            if f"__pres_{n}" in hc:
                q += [f"count(*) FILTER (WHERE __pres_{n}) AS raw_{n}_period_rows", f"count(*) FILTER (WHERE __fut_{n}) AS raw_{n}_future_rows",
                      f"count(*) FILTER (WHERE __same_{n}) AS raw_{n}_same_or_unparsed_rows"]
        if q:
            rec.update(con.execute(f"SELECT {', '.join(q)} FROM h_{t}").df().iloc[0].astype(int).to_dict())
        if spec.get("result_mask"):
            f = spec["result_mask"]["known_flag"]
            rec["masked_result_rows"] = int(con.execute(f"SELECT count(*) FILTER (WHERE NOT {f}) FROM raw_{t}").fetchone()[0])
        for g in spec.get("period_groups", []):
            n = g["name"]
            if f"__eff_{n}" in hc:
                rec[f"masked_{n}_rows_kept"] = int(con.execute(
                    f"SELECT count(*) FROM h_{t} WHERE __eff_{n} AND NOT (" +
                    " AND ".join(f"(NOT __pres_{x['name']} OR __eff_{x['name']})" for x in spec['period_groups'] if f"__pres_{x['name']}" in hc)
                    + ")").fetchone()[0])
        out.append(rec)
    return out
