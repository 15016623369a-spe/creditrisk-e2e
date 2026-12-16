"""运行一个阶段，成功后立即登记它写出的 CSV 摘要（<产物目录>/manifest/outputs.json），供交付门禁核对。

用法：python scripts/run_stage.py 09_paired_uncertainty [--smoke | --dev | --full]
直接运行 experiments/*.py 也能得到结果，但 CSV 没有登记，交付门禁会报“内容与登记的摘要不一致”。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reporting.outputs import register_stage  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv or not (ROOT / "experiments" / f"{argv[0]}.py").is_file():
        print(__doc__)
        return 2
    stage, flags = f"experiments/{argv[0]}.py", argv[1:]
    mode = next((m for m in ("smoke", "dev") if f"--{m}" in flags), "full")
    since = time.time_ns()
    rc = subprocess.run([sys.executable, str(ROOT / stage), *flags], cwd=ROOT).returncode
    if rc == 0:                                             # 阶段失败时不登记，旧清单保持不变
        register_stage(ROOT / "artifacts" / ("" if mode == "full" else mode), stage, since)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
