"""报告关键数字的语义溯源：每个关键单元格 / 摘要短语登记来源、模型、切分、策略、单位与小数位，
门禁从产物独立重算期望文本，再到报告中的指定位置核对。

数字溯源（scripts/verify_traceability.py 原有部分）只能回答“这个数字在产物里出现过吗”；
这里回答“这个位置的数字是不是这个模型、这个切分、这个单位的那个值”，因此能发现：
互换两个模型的 AUC、把 Valid 的值填进 OOT 表、把相对变化写成百分点。

定位方式：
- table：按表头（header_exact 完全一致，或 header_has 包含这些列）找到唯一一张表，按首列找行、按表头找列；
  label 非空时在单元格内找 label 之后的文本。
- text：找到以 anchor 开头的唯一一行；after 非空时从其首次出现之后开始；label 非空时取其后首次出现的位置。
期望文本必须紧跟在定位点之后，且后面不再接数字（避免 0.86 匹配 0.8651）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# 单位：(是否带符号, 是否千分位, 后缀)。百分比类取值以小数存放时配合 transform="x100"。
UNITS: dict[str, tuple[bool, bool, str]] = {
    "decimal": (False, False, ""),
    "signed_decimal": (True, False, ""),
    "percent": (False, False, "%"),
    "relative_percent": (False, False, "%"),
    "pp": (True, False, "pp"),
    "pp_cn": (True, False, " 个百分点"),
    "count": (False, True, ""),
    "signed_count": (True, True, ""),
}
TRANSFORMS = {"identity": lambda v: v, "x100": lambda v: v * 100}
_TOKEN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:%|pp| 个百分点)?")


@dataclass(frozen=True)
class Claim:
    metric_id: str
    doc: str                          # "report" | "readme" | "model_card"
    locator: dict[str, Any]
    source_file: str                  # artifacts 下的相对路径
    source_key: str                   # JSON：a.b[field=value].c / [0]；CSV：col=value&col=value#column
    unit: str
    decimals: int
    transform: str = "identity"
    model: str | None = None
    split: str | None = None
    policy: str | None = None


@dataclass
class Result:
    claim: Claim
    ok: bool
    expected: str | None = None
    actual: str | None = None
    kind: str = "ok"                  # ok | value_mismatch | unit_mismatch | not_found | source_error
    detail: str = ""
    value: float | None = None
    span: tuple[int, int] | None = field(default=None, repr=False)


# ---------------- 取值与渲染 ----------------
def _match(item: Any, fld: str, val: str) -> bool:
    if not isinstance(item, dict) or fld not in item:
        return False
    x = item[fld]
    try:
        return math.isclose(float(x), float(val), rel_tol=0, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(x) == val


def resolve_json(obj: Any, key: str) -> Any:
    """a.b[field=value].c[0]：字典键、列表按字段选唯一元素、列表下标。"""
    for part in re.findall(r"[^.\[\]]+|\[[^\]]*\]", key):
        if part.startswith("["):
            sel = part[1:-1]
            if "=" in sel:
                fld, val = sel.split("=", 1)
                hit = [x for x in obj if _match(x, fld, val)]
                if len(hit) != 1:
                    raise KeyError(f"{key}：{sel} 匹配 {len(hit)} 个元素")
                obj = hit[0]
            else:
                obj = obj[int(sel)]
        else:
            obj = obj[part]
    return obj


def resolve(art: Path, claim: Claim, cache: dict[str, Any]) -> float:
    path = art / claim.source_file
    if claim.source_file not in cache:
        cache[claim.source_file] = (json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else pd.read_csv(path))
    src = cache[claim.source_file]
    if isinstance(src, pd.DataFrame):
        filt, col = claim.source_key.split("#", 1)
        m = pd.Series(True, index=src.index)
        for cond in filt.split("&"):
            k, v = cond.split("=", 1)
            m &= src[k].astype(str) == v
        hit = src.loc[m, col]
        if len(hit) != 1:
            raise KeyError(f"{claim.source_key}：匹配 {len(hit)} 行")
        return float(hit.iloc[0])
    return float(resolve_json(src, claim.source_key))


def render(value: float, unit: str, decimals: int, transform: str = "identity") -> str:
    signed, thousands, suffix = UNITS[unit]
    x = TRANSFORMS[transform](value)
    return format(x, f"{'+' if signed else ''}{',' if thousands else ''}.{decimals}f") + suffix


# ---------------- 定位 ----------------
def _tables(md: str) -> list[tuple[int, list[str], list[tuple[int, list[tuple[int, int]]]]]]:
    """返回 (表头行起点, 表头单元格, [(行起点, [单元格 (起, 止) 绝对位置])])。"""
    out, lines, pos = [], md.split("\n"), 0
    starts = []
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    i = 0
    while i < len(lines) - 1:
        if lines[i].startswith("|") and re.match(r"^\|(?:-+\|)+\s*$", lines[i + 1]):
            head = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                cells, k, s = [], starts[j] + 1, lines[j]
                for seg in s[1:].rstrip().rstrip("|").split("|"):
                    lead = len(seg) - len(seg.lstrip())
                    cells.append((k + lead, k + lead + len(seg.strip())))
                    k += len(seg) + 1
                rows.append((starts[j], cells))
                j += 1
            out.append((starts[i], head, rows))
            i = j
        else:
            i += 1
    return out


def _after_point(md: str, lo: int, hi: int, after: str | None, label: str | None) -> int:
    p = lo
    if after:
        q = md.find(after, p, hi)
        if q < 0:
            raise LookupError(f"找不到前置文本「{after}」")
        p = q + len(after)
    if label:
        q = md.find(label, p, hi)
        if q < 0:
            raise LookupError(f"找不到标签「{label}」")
        p = q + len(label)
    return p


def locate(md: str, loc: dict[str, Any]) -> tuple[int, int]:
    """返回期望值应出现的 (起点, 所在单元格或行的终点)。"""
    if loc["kind"] == "table":
        cand = [t for t in _tables(md)
                if (loc.get("header_exact") and t[1] == loc["header_exact"])
                or (loc.get("header_has") and set(loc["header_has"]) <= set(t[1]))]
        if len(cand) != 1:
            raise LookupError(f"表头 {loc.get('header_exact') or loc.get('header_has')} 匹配 {len(cand)} 张表")
        _, head, rows = cand[0]
        if loc["col"] not in head:
            raise LookupError(f"表中没有列「{loc['col']}」")
        ci = head.index(loc["col"])
        hit = [cells for _, cells in rows if md[cells[0][0]:cells[0][1]] == loc["row"]]
        if len(hit) != 1:
            raise LookupError(f"行「{loc['row']}」匹配 {len(hit)} 行")
        lo, hi = hit[0][ci]
        return _after_point(md, lo, hi, None, loc.get("label")), hi
    if loc["kind"] == "text":
        lines = [m for m in re.finditer(r"^.*$", md, flags=re.M) if m.group(0).startswith(loc["anchor"])]
        if len(lines) != 1:
            raise LookupError(f"以「{loc['anchor']}」开头的行有 {len(lines)} 行")
        lo, hi = lines[0].span()
        return _after_point(md, lo, hi, loc.get("after"), loc.get("label")), hi
    raise ValueError(f"未知定位方式 {loc['kind']}")


def check(md: str, claim: Claim, expected: str) -> Result:
    try:
        p, hi = locate(md, claim.locator)
    except LookupError as e:
        return Result(claim, False, expected, None, "not_found", str(e))
    seg = md[p:hi]
    lead = len(seg) - len(seg.lstrip(" "))
    seg, p = seg.lstrip(" "), p + lead
    tok = _TOKEN.match(seg)
    actual = tok.group(0) if tok else seg[:16]
    if seg.startswith(expected) and not re.match(r"[\d.]", seg[len(expected):len(expected) + 1]):
        return Result(claim, True, expected, expected, "ok", span=(p, p + len(expected)))
    bare = expected.rstrip("%").removesuffix("pp").removesuffix(" 个百分点")
    if tok and tok.group(0).rstrip("%").removesuffix("pp").removesuffix(" 个百分点") == bare:
        return Result(claim, False, expected, actual, "unit_mismatch", f"数值相同但单位应为「{UNITS[claim.unit][2] or '无'}」",
                      span=(p, p + len(actual)))
    return Result(claim, False, expected, actual, "value_mismatch", "", span=(p, p + len(actual)) if tok else None)


def verify(claims: list[Claim], docs: dict[str, str], art: Path) -> list[Result]:
    cache: dict[str, Any] = {}
    out = []
    for c in claims:
        try:
            v = resolve(art, c, cache)
        except (KeyError, IndexError, TypeError, ValueError, FileNotFoundError) as e:
            out.append(Result(c, False, None, None, "source_error", f"{type(e).__name__}: {e}"))
            continue
        exp = render(v, c.unit, c.decimals, c.transform)
        r = check(docs[c.doc], c, exp)
        r.value = v
        out.append(r)
    return out


# ---------------- 同一次运行与指纹 ----------------
META_KEYS = ("data_source", "mode", "dataset", "seed")


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def inputs_fingerprint(claims: list[Claim], art: Path, mode: str, current: dict[str, str] | None,
                       outputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """被引用产物必须同属一次运行（mode / 数据源 / 数据集 / 种子一致；full 必须是真实全量）。
    current 非空时，产物目录下每个带 _meta 的 JSON 产物记录的输入清单都要与当前输入（配置、规则、原始数据、代码）一致——
    比对的是产物生成时已记录的清单，不按当前文件重新签发。run_id 也由已记录的清单得出。
    outputs 为 CSV 摘要清单（src/reporting/outputs.py）：给出时，被引用 CSV 的摘要取登记值，没有登记即报错，不按当前文件现算。"""
    from src.utils import lineage

    files = sorted({c.source_file for c in claims})
    metas, hashes, problems = {}, {}, []
    for f in files:
        p = art / f
        if p.suffix == ".csv" and outputs is not None:
            e = outputs["files"].get(f)
            hashes[f] = e["sha256"][:16] if e else None
            if e is None:
                problems.append(f"{f} 没有登记摘要")
        else:
            hashes[f] = sha16(p)
        if p.suffix == ".json":
            m = json.loads(p.read_text(encoding="utf-8")).get("_meta")
            if m is None:
                problems.append(f"{f} 缺少 _meta")
            else:
                metas[f] = {k: m.get(k) for k in META_KEYS}
    distinct = {json.dumps(m, sort_keys=True) for m in metas.values()}
    if len(distinct) > 1:
        problems.append(f"被引用产物的运行信息不一致：{sorted(distinct)}")
    if mode == "full" and any(m["mode"] != "full" or m["data_source"] != "kaggle" for m in metas.values()):
        problems.append("正式报告引用了非真实全量产物")
    all_meta = {}
    for p in sorted(art.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "_meta" in d:
            all_meta[p.name] = d["_meta"]
    if current is not None:
        problems += lineage.check(all_meta, current)
    return {"run_id": lineage.run_id(all_meta), "run_meta": json.loads(next(iter(distinct))) if len(distinct) == 1 else None,
            "inputs_sha256_16": hashes, "lineage_current": current, "n_artifacts_with_lineage": sum(bool(m.get("lineage")) for m in all_meta.values()),
            "n_artifacts_checked": len(all_meta), "problems": problems}


def sidecar(results: list[Result], fp: dict[str, Any]) -> dict[str, Any]:
    return {"run_id": fp["run_id"], "run_meta": fp["run_meta"], "inputs_sha256_16": fp["inputs_sha256_16"],
            "lineage_current": fp["lineage_current"], "n_artifacts_checked": fp["n_artifacts_checked"],
            "n_claims": len(results), "n_failed": sum(not r.ok for r in results),
            "claims": [{**{k: v for k, v in asdict(r.claim).items()}, "run_id": fp["run_id"], "value": r.value,
                        "rendered": r.expected, "status": r.kind} for r in results]}


# ---------------- 故障注入（对真实报告自检，也供单元测试使用） ----------------
def replace_span(md: str, span: tuple[int, int], text: str) -> str:
    return md[:span[0]] + text + md[span[1]:]


def swap_values(md: str, a: Result, b: Result) -> str:
    """互换两处已核对通过的数字（后出现的先替换，避免位置偏移）。"""
    (sa, ta), (sb, tb) = (a.span, a.expected), (b.span, b.expected)
    for span, text in sorted([(sa, tb), (sb, ta)], key=lambda x: -x[0][0]):
        md = replace_span(md, span, text)
    return md


def pick_injections(results: list[Result], prefer: tuple[str, ...] = ("V2", "V3")) -> dict[str, tuple[str, list[Result]]]:
    """从已通过的核对项中挑出三类故障：同指标同切分互换模型、同模型同指标填入另一切分、相对变化写成百分点。"""
    base = lambda r: r.claim.metric_id.rsplit(".", 1)[-1]                      # noqa: E731
    # 优先用 OOT AUC 这类最容易混淆、影响结论的指标，以及方案示例中的 V2 / V3
    ok = sorted([r for r in results if r.ok and r.claim.doc == "report"],
                key=lambda r: (base(r) not in ("oot_auc", "valid_auc"), r.claim.model not in prefer, r.claim.metric_id))
    out: dict[str, tuple[str, list[Result]]] = {}
    for a in ok:
        for b in ok:
            if (a is not b and a.claim.locator.get("kind") == "table" and base(a) == base(b) and a.claim.split == b.claim.split
                    and a.claim.model != b.claim.model and a.expected != b.expected and a.claim.locator.get("col") == b.claim.locator.get("col")):
                out.setdefault("swap_models", (f"互换 {a.claim.model} 与 {b.claim.model} 的「{a.claim.locator['col']}」", [a, b]))
            if (a.claim.split == "oot" and b.claim.split == "valid" and a.claim.model is not None and a.claim.model == b.claim.model
                    and a.claim.unit == b.claim.unit
                    and a.claim.locator.get("kind") == "table" and a.expected != b.expected
                    and a.claim.metric_id.split(".")[0] == b.claim.metric_id.split(".")[0] and base(a).removeprefix("oot_") == base(b).removeprefix("valid_")):
                out.setdefault("wrong_split", (f"把 {b.claim.model} 的 Valid 值填入 OOT 列「{a.claim.locator['col']}」", [a, b]))
        if a.claim.unit == "relative_percent":
            out.setdefault("wrong_unit", (f"把相对变化 {a.expected} 写成百分点", [a]))
    return out


def inject(md: str, kind: str, rs: list[Result]) -> str:
    if kind == "swap_models":
        return swap_values(md, rs[0], rs[1])
    if kind == "wrong_split":
        return replace_span(md, rs[0].span, rs[1].expected)
    if kind == "wrong_unit":
        return replace_span(md, rs[0].span, rs[0].expected.removesuffix("%") + " 个百分点")
    raise ValueError(kind)
