"""全局随机种子、结构化 JSON 指标落盘与内存/耗时监控。"""
from __future__ import annotations

import json
import os
import platform
import random
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """锁定 Python / NumPy 随机源（各模型库另行传入 seed）。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _to_builtin(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return _to_builtin(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None   # JSON 无 NaN/Inf
    if isinstance(o, Path):
        return o.name
    return o


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_builtin(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def peak_rss_gb() -> float:
    """进程峰值常驻内存（macOS 单位为字节，Linux 为 KB）。"""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


@contextmanager
def track_stage(stage: str, run_meta: Path, extra: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """记录阶段耗时、峰值内存与硬件环境，追加写入 run_meta.json。"""
    info: dict[str, Any] = dict(extra or {})
    t0 = time.perf_counter()
    yield info
    meta = load_json(run_meta) if run_meta.exists() else {"stages": {}}
    meta["hardware"] = {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                        "python": platform.python_version(),
                        "memory_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9}
    meta["stages"][stage] = {"seconds": time.perf_counter() - t0, "peak_rss_gb": peak_rss_gb(), **info}
    save_json(meta, run_meta)
