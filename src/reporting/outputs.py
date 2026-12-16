"""CSV 产物的摘要清单：登记与校验分开，校验只读清单，从不改写。

JSON 产物在 _meta.lineage 中自带输入清单；CSV 没有地方记录，混入另一次运行的 CSV 时，只看 JSON 的检查发现不了。
清单（<产物目录>/manifest/outputs.json）为每个 CSV 记录 SHA-256、所属阶段、该阶段脚本的摘要与运行编号，来源分两种：
- stage_run：scripts/run_stage.py 在阶段成功结束后立即登记该阶段写出的 CSV；
- post_hoc：scripts/register_outputs.py 从一个已复核的 git 提交读取文件内容登记。这是事后核验，不是生成时的记录。
清单放在子目录中，避免摘要里的数字混入“报告数字可溯源”的取值集合。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import lineage

REL = Path("manifest") / "outputs.json"
FIX = "重跑所属阶段：python scripts/run_stage.py <阶段名> [--smoke | --dev | --full]"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load(art: Path) -> dict[str, Any] | None:
    p = art / REL
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _write(art: Path, files: dict[str, dict[str, Any]], notes: list[str]) -> None:
    p = art / REL
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": 1, "notes": notes, "files": dict(sorted(files.items()))}, ensure_ascii=False, indent=1) + "\n",
                 encoding="utf-8")


def _stage_runs(docs: dict[str, Any]) -> dict[str, set[tuple[str | None, str | None]]]:
    """{阶段脚本: {(运行编号, 脚本摘要)}}，取自各 JSON 产物记录的输入清单。"""
    out: dict[str, set[tuple[str | None, str | None]]] = {}
    for name, d in docs.items():
        meta = d.get("_meta") if isinstance(d, dict) else None
        lin = (meta or {}).get("lineage") or {}
        if lin.get("stage"):
            out.setdefault(lin["stage"], set()).add((lineage.run_id({name: meta}), lin.get("stage_code")))
    return out


def _jsons(art: Path) -> dict[str, Any]:
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(art.glob("*.json"))}


def _entry(b: bytes, stage: str, runs: dict[str, set[tuple[str | None, str | None]]], **src: str) -> dict[str, Any]:
    got = runs.get(stage, set())
    if len(got) != 1:
        raise ValueError(f"{stage} 的 JSON 产物记录了 {len(got)} 种输入清单，无法确定 CSV 属于哪次运行")
    rid, code = next(iter(got))
    return {"sha256": sha256(b), "stage": stage, "stage_code": code, "run_id": rid, **src}


# ---------------- 登记 ----------------
def register_stage(art: Path, stage: str, since_ns: int) -> list[str]:
    """阶段成功结束后调用：登记 since_ns 之后写出的 CSV。该阶段以前登记、这次没有重新写出的条目一并删除，
    留在目录中的旧文件会在校验时报“没有登记摘要”。"""
    man = load(art) or {"files": {}, "notes": []}
    files = {k: v for k, v in man["files"].items() if v["stage"] != stage}
    new = [p for p in sorted(art.glob("*.csv")) if p.stat().st_mtime_ns >= since_ns]
    if new:
        runs = _stage_runs({n: d for n, d in _jsons(art).items() if (art / n).stat().st_mtime_ns >= since_ns})
        files |= {p.name: _entry(p.read_bytes(), stage, runs, basis="stage_run") for p in new}
    notes = man["notes"] if any(v["basis"] == "post_hoc" for v in files.values()) else []
    _write(art, files, notes)
    return [p.name for p in new]


def _git(root: Path, *args: str) -> bytes | None:
    try:
        r = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return r.stdout if r.returncode == 0 else None


def register_commit(root: Path, commit: str, stage_of: dict[str, str], notes: list[str], sub: str = "artifacts") -> dict[str, Any]:
    """从 git 提交中读取 CSV 与 JSON 的内容登记摘要（不读取当前目录）；交叉核对不通过时不写清单。"""
    full = _git(root, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if full is None:
        raise ValueError(f"本地仓库中找不到提交 {commit}")
    sha = full.decode().strip()
    names = [n for n in (_git(root, "ls-tree", "--name-only", sha, f"{sub}/") or b"").decode().split("\n") if n]
    blob = {Path(n).name: _git(root, "show", f"{sha}:{n}") for n in names if n.endswith((".csv", ".json"))}
    csvs = {n: b for n, b in blob.items() if n.endswith(".csv")}
    if set(csvs) != set(stage_of):
        raise ValueError(f"提交中的 CSV 与阶段登记表不一致：{sorted(set(csvs) ^ set(stage_of))}")
    docs = {n: json.loads(b) for n, b in blob.items() if n.endswith(".json")}
    bad = cross_check(docs, {n: pd.read_csv(io.BytesIO(b)) for n, b in csvs.items() if n in CROSS_CSV})[1]
    if bad:
        raise ValueError(f"提交 {sha[:7]} 的 CSV 与 JSON 不一致，不登记：{bad[:5]}")
    runs = _stage_runs(docs)
    files = {n: _entry(b, stage_of[n], runs, basis="post_hoc", commit=sha) for n, b in csvs.items()}
    _write(root / sub, files, notes)
    return files


# ---------------- 校验（只读） ----------------
def verify(art: Path, root: Path | None = None, sub: str = "artifacts") -> tuple[dict[str, int], list[str]]:
    """产物目录下每个 CSV 都必须已登记、内容与登记的摘要一致，且登记时的运行与所属阶段 JSON 记录的一致。
    root 非空时，事后核验的条目再与登记的提交内容比对；本地没有该提交（例如压缩合并后的新副本）时只计数，不算失败。"""
    man = load(art)
    if man is None:
        return {}, [f"缺少 CSV 摘要清单 {REL}"]
    files, problems = man["files"], []
    disk = {p.name for p in art.glob("*.csv")}
    problems += [f"{n} 没有登记摘要（{FIX}）" for n in sorted(disk - set(files))]
    problems += [f"{n} 已登记但文件不存在" for n in sorted(set(files) - disk)]
    runs = _stage_runs(_jsons(art))
    n_commit = n_no_commit = 0
    for n, e in files.items():
        if n in disk and sha256((art / n).read_bytes()) != e["sha256"]:
            problems.append(f"{n} 的内容与登记的摘要不一致（{FIX}）")
        if runs.get(e["stage"]) != {(e["run_id"], e["stage_code"])}:
            problems.append(f"{n} 登记时的运行与 {e['stage']} 当前 JSON 产物记录的不一致")
        if e["basis"] == "post_hoc" and root is not None:
            b = _git(root, "show", f"{e['commit']}:{sub}/{n}")
            if b is None:
                n_no_commit += 1
            else:
                n_commit += 1
                if sha256(b) != e["sha256"]:
                    problems.append(f"{n} 登记的摘要与提交 {e['commit'][:7]} 中的文件不一致")
    info = {"registered": len(files), "post_hoc": sum(e["basis"] == "post_hoc" for e in files.values()),
            "commit_checked": n_commit, "commit_unavailable": n_no_commit}
    return info, problems


# ---------------- CSV 与 JSON 交叉核对 ----------------
CROSS_CSV = ("paired_comparisons.csv", "rolling_folds.csv", "rolling_metrics.csv", "rolling_policy.csv")


def _same(a: Any, b: Any) -> bool:
    """空值（None / NaN）相等；数值按相对误差 1e-9 比较；其余按文本比较。"""
    na, nb = a is None or a != a, b is None or b != b
    if na or nb:
        return na and nb
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        return str(a) == str(b)


class _Checker:
    def __init__(self) -> None:
        self.n, self.bad = 0, []

    def eq(self, what: str, csv: Any, js: Any) -> None:
        self.n += 1
        if not _same(csv, js):
            self.bad.append(f"{what}：CSV {csv}，JSON {js}")


def _cross_paired(c: _Checker, u: dict[str, Any], d: pd.DataFrame) -> None:
    """09：主比较与全部探索性对照，DeLong 与主块长分块区间的点估计和两端。"""
    key = ["family", "model_a", "model_b", "method", "metric"]
    main = d[(d["method"] == "delong") | (d["block_weeks"] == u["config"]["main_block_weeks"])]
    rows = {k: r for k, r in zip(main[key].itertuples(index=False, name=None), main.to_dict("records"))}
    c.eq("paired_comparisons.csv 重复行数", len(main) - len(rows), 0)
    want = {}
    for fam, f in u["families"].items():
        for s in f.get("comparisons") or []:
            k = (fam, s["model_a"], s["model_b"])
            want[(*k, "delong", "auc")] = {"estimate": s["delong"]["delta"], **{e: s["delong"][e] for e in ("ci_low", "ci_high")}}
            for m, b in s["block_bootstrap"].items():
                want[(*k, "week_block_bootstrap", m)] = {e: b[e] for e in ("estimate", "ci_low", "ci_high")}
    for k in sorted(set(want) ^ set(rows)):
        c.bad.append(f"paired_comparisons.csv {' / '.join(k)}：只出现在{'JSON' if k in want else ' CSV '}中")
    for k in sorted(set(want) & set(rows)):
        for e, v in want[k].items():
            c.eq(f"paired_comparisons.csv {' / '.join(k)} {e}", rows[k][e], v)


def _cross_rolling(c: _Checker, s: dict[str, Any], folds: pd.DataFrame, met: pd.DataFrame, pol: pd.DataFrame) -> None:
    """11：折清单逐项核对；主比较、标签延迟汇总与 R / O 复查由指标表和策略表重新汇总后核对。"""
    c.eq("rolling_folds.csv 行数", len(folds), len(s["folds"]))
    for r, j in zip(folds.to_dict("records"), s["folds"]):
        for k, v in j.items():
            c.eq(f"rolling_folds.csv {j['fold']} lag {j['lag_weeks']} {k}", r.get(k), v)
    for r in pol.to_dict("records"):
        t = met[(met["fold"] == r["fold"]) & (met["lag_weeks"] == r["lag_weeks"])]
        ch = t.loc[t["is_champion"].astype(bool), "model"].tolist()
        c.eq(f"rolling_metrics.csv {r['fold']} lag {r['lag_weeks']} 冠军（与 rolling_policy.csv）", ch, [r["champion"]])
        info = s["fold_info"].get(f"{r['fold']}_lag{r['lag_weeks']}") or {}
        c.eq(f"rolling_policy.csv {r['fold']} lag {r['lag_weeks']} 冠军", r["champion"], info.get("champion"))
        a = t.set_index("model")["outer_auc"]
        if r["champion"] in a and "V1" in a:
            c.eq(f"rolling_metrics.csv {r['fold']} lag {r['lag_weeks']} ΔAUC（与 rolling_policy.csv）", a[r["champion"]] - a["V1"], r["delong_delta_auc"])
    p0 = pol[pol["lag_weeks"] == 0].set_index("fold")
    for f, v in s["primary_lag0"]["delta_auc"].items():
        c.eq(f"rolling_policy.csv {f} 主比较 ΔAUC", p0["delong_delta_auc"].get(f), v)
    for row in s["lag_sensitivity"]:
        t = met[(met["lag_weeks"] == row["lag_weeks"]) & met["fold"].isin(row["folds"])]
        for m in s["config"]["lag_models"]:
            u = t[t["model"] == m]
            c.eq(f"rolling_metrics.csv lag {row['lag_weeks']} {m} 平均外层 AUC", u["outer_auc"].mean() if len(u) else None, row[m]["mean_outer_auc"])
            c.eq(f"rolling_metrics.csv lag {row['lag_weeks']} {m} Platt 平均偏差",
                 ((u["outer_platt_mean_pred"] - u["outer_actual"]) * 100).mean() if len(u) else None, row[m]["mean_platt_gap_pp"])
    cols = {"V1_frozen_approval_rate": "V1_approval_rate", "champion_frozen_approval_rate": "champion_approval_rate",
            "champion_frozen_bad_rate": "champion_bad_rate", "frozen_bads_delta": "bads_delta"}
    for k, col in cols.items():
        for f in ("R", "O"):
            if k in s["review_vs_original"]:
                c.eq(f"rolling_policy.csv {f} {col}", p0[col].get(f), s["review_vs_original"][k][f])


def cross_check(docs: dict[str, Any], tables: dict[str, pd.DataFrame]) -> tuple[int, list[str]]:
    """摘要即使被重新登记，同一阶段的 CSV 与 JSON 也必须给出相同的数。返回（核对项数，问题）。"""
    c = _Checker()
    miss = [n for n in CROSS_CSV if n not in tables] + [n for n in ("uncertainty_summary.json", "rolling_summary.json") if n not in docs]
    if miss:
        return 0, [f"缺少交叉核对所需的产物：{', '.join(miss)}"]
    _cross_paired(c, docs["uncertainty_summary.json"], tables["paired_comparisons.csv"])
    _cross_rolling(c, docs["rolling_summary.json"], *(tables[f"rolling_{n}.csv"] for n in ("folds", "metrics", "policy")))
    return c.n, c.bad


def cross_check_dir(art: Path) -> tuple[int, list[str]]:
    return cross_check(_jsons(art), {n: pd.read_csv(art / n) for n in CROSS_CSV if (art / n).is_file()})
