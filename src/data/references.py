"""研究基准（R0/R1/R3）的输入清单、缓存判定与校验加载。

基准预测是客户级数据，只保存在本地 data/processed/<mode>/references/<变体>/（不入库）；
清单与聚合指标保存在 artifacts/<mode>/references/<变体>/。缓存只在全部输入的内容哈希都一致时复用：
原始文件清单、切分、特征与可用性规则、代码、模型参数、运行模式、随机种子、Depth=2 取舍与运行环境。
加载时再校验预测文件哈希、ID 唯一、ID/标签/切分与本次运行一致，不依赖文件修改时间或单个指标相等。
"""
from __future__ import annotations

import functools
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.duckdb_feature_engine import TABLES
from src.utils.config import ROOT, RunContext
from src.utils.reproducibility import load_json, save_json

VARIANTS: dict[str, dict[str, Any]] = {
    "R0": {"drop_protected": False, "merge_enums": False, "drop_age": False,
           "label": "保留性别/婚姻/家庭状况，残障枚举不归并（仅隔离审计）"},
    "R1": {"drop_protected": True, "merge_enums": False, "drop_age": False, "label": "剔除性别/婚姻/家庭状况，残障枚举不归并"},
    "R3": {"drop_protected": True, "merge_enums": True, "drop_age": True, "label": "主流程（R2）再剔除出生日期/年龄类特征"},
}
MAIN = "R2"
MAIN_LABEL = "主流程：剔除性别/婚姻/家庭状况，残障枚举归并至 OTHER，保留年龄"
# 影响基准预测的代码：数据与可用性规则、特征、模型、指标、SQL、构建脚本（报告与策略代码的改动不使缓存失效）
CODE_GLOBS = ("src/data/*.py", "src/features/*.py", "src/models/*.py", "src/metrics/*.py", "src/utils/config.py", "sql/*.sql",
              "experiments/build_references.py", "configs/feature_availability.yaml")       # 可用性规则改动同样使基准失效
CFG_KEYS = ("dataset", "split", "leakage", "compliance", "prescreen", "binning", "scorecard", "gbdt", "seed")


class ReferenceError(RuntimeError):
    """研究基准缺失、过期或与本次运行不一致。"""


def _h(obj: Any) -> str:
    b = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()
    return hashlib.sha256(b).hexdigest()[:16]


def _file_sha(p: Path) -> str:
    """逐文件流式计算内容哈希（不整体读入内存）。"""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _files_hash(paths: list[Path], content: bool = True) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name).encode())
        h.update(_file_sha(p).encode() if content else str(p.stat().st_size).encode())
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=8)
def _raw_manifest(files: tuple[tuple[str, int, int], ...]) -> str:
    return _files_hash([Path(f) for f, _, _ in files], content=True)


def raw_manifest_hash(raw_dir: Path) -> str:
    """原始数据清单：按文件内容哈希（等长改值也会改变清单）。同一进程内按 (路径, 字节数, 修改时间) 复用一次计算结果。"""
    files = [f for pat, _ in TABLES.values() for f in raw_dir.glob(pat)] + list(raw_dir.glob("train_base.parquet"))
    return _raw_manifest(tuple(sorted((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)))


def split_hash(sp: pd.DataFrame, ctx: RunContext) -> str:
    sc = ctx.schema
    cols = [sc["id"], sc["week"], sc["target"], "split"]
    return _h(pd.util.hash_pandas_object(sp[cols], index=False).to_numpy().tobytes())


def environment_hash() -> str:
    import duckdb
    import lightgbm
    import sklearn
    import xgboost
    return _h({"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "duckdb": duckdb.__version__,
               "lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__, "sklearn": sklearn.__version__})


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:                                    # noqa: BLE001  无 git 时只做记录
        return "unknown"


def expected_inputs(ctx: RunContext, variant: str, sp: pd.DataFrame, depth2_used: bool) -> dict[str, Any]:
    """决定该基准能否复用的全部输入（只含内容哈希与取值，不含时间戳）。"""
    code = [p for g in CODE_GLOBS for p in ROOT.glob(g)] + [ROOT / "configs" / "feature_availability.yaml"]
    return {"variant": variant, "variant_rules": VARIANTS[variant], "mode": ctx.mode, "data_source": ctx.data_source,
            "seed": ctx.cfg["seed"], "raw_manifest_hash": raw_manifest_hash(ctx.raw_dir), "split_hash": split_hash(sp, ctx),
            "feature_rules_hash": _h({k: ctx.cfg.get(k) for k in CFG_KEYS}), "code_hash": _files_hash(code, content=True),
            "model_params_hash": _h({"mode_cfg": ctx.mcfg, "gbdt": ctx.cfg["gbdt"], "seed": ctx.cfg["seed"]}),
            "depth2_used": bool(depth2_used), "environment_hash": environment_hash()}


def _dirs(ctx: RunContext, variant: str) -> tuple[Path, Path]:
    return ctx.processed / "references" / variant, ctx.artifacts / "references" / variant


def prediction_hash(preds: pd.DataFrame) -> str:
    return _h(pd.util.hash_pandas_object(preds, index=False).to_numpy().tobytes())


def status(ctx: RunContext, variant: str, inputs: dict[str, Any]) -> tuple[str, list[str]]:
    """返回 ("reuse" | "missing" | "stale", 不一致的输入键)。"""
    p, a = _dirs(ctx, variant)
    if not (a / "manifest.json").exists() or not (p / "preds.parquet").exists():
        return "missing", []
    old = load_json(a / "manifest.json").get("inputs", {})
    diff = sorted(k for k in set(inputs) | set(old) if inputs.get(k) != old.get(k))
    return ("stale", diff) if diff else ("reuse", [])


def save(ctx: RunContext, variant: str, preds: pd.DataFrame, metrics: dict[str, Any], inputs: dict[str, Any], info: dict[str, Any]) -> None:
    p, a = _dirs(ctx, variant)
    p.mkdir(parents=True, exist_ok=True)
    a.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(p / "preds.parquet", index=False)
    save_json(metrics, a / "metrics.json")
    save_json({"inputs": inputs, "git_sha": git_sha(), "prediction_hash": prediction_hash(preds), "n_rows": len(preds), **info},
              a / "manifest.json")


def load_reference(ctx: RunContext, variant: str, sp: pd.DataFrame, inputs: dict[str, Any] | None = None) -> pd.DataFrame:
    """按 ID 与本次切分对齐后返回基准预测；任何不一致都抛 ReferenceError（不会静默沿用旧数字）。"""
    p, a = _dirs(ctx, variant)
    if not (a / "manifest.json").exists() or not (p / "preds.parquet").exists():
        raise ReferenceError(f"缺少研究基准 {variant}（{p / 'preds.parquet'}）：请先运行 experiments/build_references.py")
    man = load_json(a / "manifest.json")
    if inputs is not None:
        diff = sorted(k for k in set(inputs) | set(man["inputs"]) if inputs.get(k) != man["inputs"].get(k))
        if diff:
            raise ReferenceError(f"研究基准 {variant} 已过期，输入不一致：{diff}；请重新运行 experiments/build_references.py")
    preds = pd.read_parquet(p / "preds.parquet")
    if prediction_hash(preds) != man["prediction_hash"]:
        raise ReferenceError(f"研究基准 {variant} 的预测文件与清单哈希不一致（文件被改动）")
    if preds["id"].duplicated().any():
        raise ReferenceError(f"研究基准 {variant} 的 ID 不唯一")
    sc = ctx.schema
    ref = sp.set_index(sc["id"])
    got = preds.set_index("id")
    if len(got) != len(ref) or not got.index.isin(ref.index).all():
        raise ReferenceError(f"研究基准 {variant} 的样本与本次切分不一致")
    got = got.reindex(ref.index)
    if not (got["y"].to_numpy() == ref[sc["target"]].to_numpy()).all() or not (got["split"].to_numpy() == ref["split"].to_numpy()).all():
        raise ReferenceError(f"研究基准 {variant} 的标签或切分与本次运行不一致")
    return got.rename_axis("id").reset_index()
