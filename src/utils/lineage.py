"""产物的输入清单（lineage）：每次 ctx.save 都在 _meta 中记录产生该产物时的输入摘要，验收时与当前输入比对。

记录的摘要：
- config / availability_rules：configs/config.yaml 与 configs/feature_availability.yaml 解析后的规范化内容（注释改动不影响）；
- raw_data：原始数据目录下全部 Parquet 的流式内容哈希；
- shared_code：src/ 下的 Python（不含只负责生成报告与门禁的 src/reporting）与 sql/；
- stage / stage_code：产生该产物的脚本及其内容哈希。
验收（scripts/verify_traceability.py）读取产物里已记录的清单与当前输入比对，不重新签发清单：配置、规则、原始数据或代码改变而
产物没有重新生成时，门禁失败。复用未改动的上游阶段是允许的，只要它记录的摘要与当前输入一致。
"""
from __future__ import annotations

import functools
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SHARED_KEYS = ("config", "availability_rules", "raw_data", "shared_code")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()[:16]


def yaml_digest(p: Path) -> str:
    return _sha(json.dumps(yaml.safe_load(p.read_text(encoding="utf-8")), sort_keys=True, ensure_ascii=False, default=str).encode())


@functools.lru_cache(maxsize=8)
def _raw(files: tuple[tuple[str, int, int], ...]) -> str:
    h = hashlib.sha256()
    for f, _, _ in files:
        h.update(Path(f).name.encode())
        h.update(file_sha(Path(f)).encode())
    return h.hexdigest()[:16]


def raw_digest(raw_dir: Path) -> str:
    files = sorted(raw_dir.glob("*.parquet"))
    return _raw(tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files))


def shared_code_digest(root: Path = ROOT) -> str:
    files = sorted([p for p in (root / "src").rglob("*.py") if "reporting" not in p.relative_to(root / "src").parts]
                   + list((root / "sql").glob("*.sql")))
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(file_sha(p).encode())
    return h.hexdigest()[:16]


def current_inputs(raw_dir: Path, root: Path = ROOT) -> dict[str, str]:
    return {"config": yaml_digest(root / "configs" / "config.yaml"),
            "availability_rules": yaml_digest(root / "configs" / "feature_availability.yaml"),
            "raw_data": raw_digest(raw_dir), "shared_code": shared_code_digest(root)}


def stage_entry(root: Path = ROOT) -> dict[str, str | None]:
    """产生产物的脚本（命令行入口）。不在项目内（例如测试进程）时只记名称。"""
    p = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else None
    if p is None or not p.is_file():
        return {"stage": None, "stage_code": None}
    if p.is_relative_to(root):
        return {"stage": str(p.relative_to(root)), "stage_code": file_sha(p)}
    return {"stage": p.name, "stage_code": None}


def record(raw_dir: Path, root: Path = ROOT) -> dict[str, Any]:
    return current_inputs(raw_dir, root) | stage_entry(root)


def check(artifacts: dict[str, dict[str, Any]], current: dict[str, str], root: Path = ROOT) -> list[str]:
    """artifacts：{文件名: 该产物 _meta}。返回问题清单（空 = 全部与当前输入一致）。"""
    problems = []
    for name, meta in sorted(artifacts.items()):
        lin = (meta or {}).get("lineage")
        if not lin:
            problems.append(f"{name} 没有记录输入清单（早于输入清单机制的旧产物），需要重新生成")
            continue
        diff = [k for k in SHARED_KEYS if lin.get(k) != current[k]]
        st = lin.get("stage")
        if st and lin.get("stage_code") and (root / st).is_file() and file_sha(root / st) != lin["stage_code"]:
            diff.append(f"stage_code（{st}）")
        if diff:
            problems.append(f"{name} 生成后输入已改变：{', '.join(diff)}")
    recorded = {json.dumps({k: (m or {}).get("lineage", {}).get(k) for k in SHARED_KEYS}, sort_keys=True)
                for m in artifacts.values() if (m or {}).get("lineage")}
    if len(recorded) > 1:
        problems.append(f"产物记录的输入清单彼此不一致（{len(recorded)} 种），不是同一次运行的结果")
    return problems


def run_id(artifacts: dict[str, dict[str, Any]]) -> str | None:
    """由产物记录的共享输入摘要得出的运行编号（不读取当前文件，不重新签发）。"""
    recorded = {json.dumps({k: (m or {}).get("lineage", {}).get(k) for k in SHARED_KEYS}, sort_keys=True)
                for m in artifacts.values() if (m or {}).get("lineage")}
    return _sha(next(iter(recorded)).encode())[:12] if len(recorded) == 1 else None
