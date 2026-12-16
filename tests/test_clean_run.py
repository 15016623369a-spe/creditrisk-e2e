"""从零复现：只用版本化代码（不含 artifacts、中间数据与任何本机备份）在隔离目录中跑通整条 smoke 流水线。

没有真实数据时 smoke 自动生成合成夹具；研究基准（R0/R1/R3）必须由流水线自行重建，不能依赖评审者电脑上的文件。
运行约 1–2 分钟。
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _versioned_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split("\n")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.fail("需要 git 来确定哪些文件属于版本化代码")
    return [f for f in out if f and not f.startswith(("artifacts/", "reports/", "data/")) and (ROOT / f).is_file()]


def test_clean_checkout_runs_end_to_end(tmp_path):
    work = tmp_path / "repo"
    for f in _versioned_files():
        dst = work / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    assert not (work / "data").exists() and not (work / "artifacts").exists()
    env = {**os.environ, "PYTHON": sys.executable}
    r = subprocess.run(["bash", "scripts/run_all.sh", "--smoke"], cwd=work, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    art = work / "artifacts" / "smoke"
    assert json.loads((art / "data_audit.json").read_text())["_meta"]["data_source"] == "synthetic"
    for v in ("R0", "R1", "R3"):                                       # 基准由流水线自行重建
        man = json.loads((art / "references" / v / "manifest.json").read_text())
        assert man["status_before_build"] == "missing" and (work / "data" / "processed" / "smoke" / "references" / v / "preds.parquet").exists()
    assert (art / "report_preview.md").exists() and "门禁结果： 通过" in r.stdout
    man = json.loads((art / "manifest" / "outputs.json").read_text())["files"]           # 每个 CSV 都在阶段结束时登记了摘要
    assert set(man) == {p.name for p in art.glob("*.csv")} and {e["basis"] for e in man.values()} == {"stage_run"}

    # 换掉一个报告没有引用的 CSV 数值：门禁必须失败，且不改写摘要清单与上一次通过的溯源清单
    kept = [art / "manifest" / "outputs.json", art / "report_provenance_preview.json"]
    before = [p.read_bytes() for p in kept]
    t = pd.read_csv(art / "rolling_metrics.csv")
    t.loc[0, "outer_ks"] += 0.001
    t.to_csv(art / "rolling_metrics.csv", index=False)
    g = subprocess.run([sys.executable, "scripts/verify_traceability.py", "--smoke"], cwd=work, env=env, capture_output=True, text=True, timeout=300)
    assert g.returncode == 1 and "rolling_metrics.csv 的内容与登记的摘要不一致" in g.stdout, g.stdout[-2000:] + g.stderr[-2000:]
    assert [p.read_bytes() for p in kept] == before
    audit = json.loads((art / "feature_audit.json").read_text())["availability"]["tables"]
    assert any(t["table"] == "applprev_1" and t["rows_excluded"] > 0 for t in audit)   # 合成数据中的未来记录确实被规则剔除
