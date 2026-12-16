"""配置加载、路径管理与运行上下文（smoke / dev / full 三档产物严格隔离）。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.utils.reproducibility import save_json, set_seed

ROOT = Path(__file__).resolve().parents[2]
KEY_FILE = {"home_credit_2024": "train_base.parquet", "ieee_cis": "train_transaction.csv"}
MARKER = "SYNTHETIC_DO_NOT_REPORT.txt"


@dataclass
class RunContext:
    cfg: dict[str, Any]
    mode: str                 # smoke | dev | full
    raw_dir: Path
    processed: Path
    artifacts: Path
    data_source: str          # kaggle | synthetic

    @property
    def dataset(self) -> str:
        return self.cfg["dataset"]["name"]

    @property
    def schema(self) -> dict[str, Any]:
        return self.cfg["schema"][self.dataset]

    @property
    def mcfg(self) -> dict[str, Any]:
        return self.cfg["modes"][self.mode]

    @property
    def run_meta(self) -> Path:
        return self.artifacts / "run_meta.json"

    def save(self, obj: dict[str, Any], name: str) -> None:
        """落盘指标，强制附带数据来源与模式标记，防止合成或抽样结果冒充正式结果。"""
        from src.utils.lineage import record                  # 产生该产物时的输入清单（配置、规则、原始数据、代码），供验收比对
        meta = {"data_source": self.data_source, "mode": self.mode, "dataset": self.dataset, "seed": self.cfg["seed"],
                "lineage": record(self.raw_dir)}
        save_json({"_meta": meta, **obj}, self.artifacts / name)


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def find_raw_dir(cfg: dict[str, Any]) -> Path | None:
    name = cfg["dataset"]["name"]
    for sub in cfg["dataset"]["raw_subdirs"]:
        p = ROOT / "data" / "raw" / sub
        if (p / KEY_FILE[name]).exists():
            return p
    return None


def make_context(mode: str, cfg: dict[str, Any] | None = None) -> RunContext:
    """full / dev 只接受 data/raw 下的真实数据；smoke 在缺真实数据时退回合成夹具。"""
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    name = cfg["dataset"]["name"]
    raw, source = find_raw_dir(cfg), "kaggle"
    if raw is not None and (raw / MARKER).exists():
        raise ValueError(f"{raw} 中存在合成夹具标记，禁止把合成数据当作真实数据使用")
    if raw is None:
        if mode != "smoke":
            raise FileNotFoundError(f"data/raw 下找不到 {KEY_FILE[name]}。{mode} 模式禁止使用合成数据，"
                                    "请按 scripts/download_instructions.md 放置真实数据。")
        raw, source = ROOT / "data" / "synthetic" / name, "synthetic"
        if not (raw / KEY_FILE[name]).exists():
            from scripts.make_synthetic_fixture import generate
            generate(name, raw, seed=cfg["seed"])
    sub = Path(".") if mode == "full" else Path(mode)
    ctx = RunContext(cfg, mode, raw, ROOT / "data" / "processed" / sub, ROOT / "artifacts" / sub, source)
    ctx.processed.mkdir(parents=True, exist_ok=True)
    ctx.artifacts.mkdir(parents=True, exist_ok=True)
    return ctx


def context_from_cli(description: str) -> RunContext:
    p = argparse.ArgumentParser(description=description)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--smoke", dest="mode", action="store_const", const="smoke", help="每周分层抽样合计 3 万行")
    g.add_argument("--dev", dest="mode", action="store_const", const="dev", help="每周分层抽样合计约 30 万行")
    g.add_argument("--full", dest="mode", action="store_const", const="full", help="全量（默认）")
    ctx = make_context(p.parse_args().mode or "full")
    print(f"[{description}] mode={ctx.mode} data_source={ctx.data_source}", flush=True)
    return ctx
