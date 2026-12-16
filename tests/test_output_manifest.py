"""CSV 摘要清单：混入另一次运行的 CSV 时门禁必须失败；校验只读清单，不重新签发。

前两个用例对应二次验收中原门禁放行的反例，使用仓库中的正式产物副本。
"""
import json
import shutil
import subprocess
import time

import pandas as pd
import pytest

from src.reporting import outputs
from src.reporting.provenance import Claim, inputs_fingerprint
from src.utils.config import ROOT

LIN = {"config": "c", "availability_rules": "r", "raw_data": "d", "shared_code": "s"}
STAGE = "experiments/09_x.py"


@pytest.fixture()
def real(tmp_path):
    """正式产物的 CSV / JSON 与摘要清单副本。"""
    art = tmp_path / "artifacts"
    (art / "manifest").mkdir(parents=True)
    for p in [*(ROOT / "artifacts").glob("*.csv"), *(ROOT / "artifacts").glob("*.json")]:
        shutil.copy2(p, art / p.name)
    shutil.copy2(ROOT / "artifacts" / outputs.REL, art / outputs.REL)
    assert outputs.verify(art)[1] == [] and outputs.cross_check_dir(art)[1] == []
    return art


def _resign(art, name):
    """模拟“按当前文件重新签发清单”：摘要检查会放行，交叉核对仍须发现。"""
    man = outputs.load(art)
    man["files"][name]["sha256"] = outputs.sha256((art / name).read_bytes())
    (art / outputs.REL).write_text(json.dumps(man))


@pytest.mark.parametrize("a, b", [("V3", "V1"), ("V3", "V4_xgb"), ("V2@full", "V2@old")])     # 主比较、探索性对照、可用性对照
@pytest.mark.parametrize("method, col", [("delong", "estimate"), ("delong", "ci_low"), ("week_block_bootstrap", "ci_high")])
def test_paired_comparisons_from_another_run_is_rejected(real, a, b, method, col):
    p = real / "paired_comparisons.csv"
    d = pd.read_csv(p)
    m = (d["model_a"] == a) & (d["model_b"] == b) & (d["method"] == method) & (d["metric"] == "auc") & d["block_weeks"].isin([2, float("nan")])
    assert m.sum() == 1
    d.loc[m, col] += 0.0003
    d.to_csv(p, index=False)
    before = (real / outputs.REL).read_bytes()
    assert any("paired_comparisons.csv 的内容与登记的摘要不一致" in x for x in outputs.verify(real)[1])
    assert (real / outputs.REL).read_bytes() == before                                        # 校验不改写清单
    _resign(real, p.name)
    assert outputs.verify(real)[1] == []
    bad = outputs.cross_check_dir(real)[1]
    assert len(bad) == 1 and a in bad[0] and b in bad[0] and col in bad[0]


def test_single_rolling_value_not_quoted_in_report_is_rejected(real):
    """B 折、lag 0、V3 的 outer_ks 换成旧值：报告没有引用这个数，只有摘要能发现。"""
    p = real / "rolling_metrics.csv"
    d = pd.read_csv(p)
    m = (d["fold"] == "B") & (d["lag_weeks"] == 0) & (d["model"] == "V3")
    assert m.sum() == 1 and abs(d.loc[m, "outer_ks"].iloc[0] - 0.4977650236979936) > 1e-4
    d.loc[m, "outer_ks"] = 0.4977650236979936
    d.to_csv(p, index=False)
    assert [x for x in outputs.verify(real)[1] if "rolling_metrics.csv" in x]
    claims = [Claim("x", "report", {}, "rolling_metrics.csv", "fold=B#outer_ks", "decimal", 4)]
    man = outputs.load(real)
    fp = inputs_fingerprint(claims, real, "full", None, man)
    assert fp["inputs_sha256_16"]["rolling_metrics.csv"] == man["files"]["rolling_metrics.csv"]["sha256"][:16]   # 取登记值，不现算


@pytest.mark.parametrize("name, where, col, delta", [
    ("rolling_policy.csv", {"fold": "B", "lag_weeks": 0}, "delong_delta_auc", 0.001),
    ("rolling_metrics.csv", {"fold": "C", "lag_weeks": 8, "model": "V2"}, "outer_auc", 0.001),
    ("rolling_folds.csv", {"fold": "D", "lag_weeks": 4}, "train_end", 1)])
def test_rolling_tables_are_cross_checked_with_summary(real, name, where, col, delta):
    d = pd.read_csv(real / name)
    m = pd.Series(True, index=d.index)
    for k, v in where.items():
        m &= d[k] == v
    assert m.sum() == 1
    d.loc[m, col] += delta
    d.to_csv(real / name, index=False)
    _resign(real, name)
    assert outputs.verify(real)[1] == [] and outputs.cross_check_dir(real)[1]


def _run(art, code="k1", value=1.0, names=("a.csv",)):
    """模拟一次阶段运行：写 JSON（带输入清单）与 CSV，再登记。"""
    art.mkdir(exist_ok=True)
    t = time.time_ns()
    (art / "s.json").write_text(json.dumps({"_meta": {"lineage": LIN | {"stage": STAGE, "stage_code": code}}, "v": value}))
    for n in names:
        pd.DataFrame({"v": [value]}).to_csv(art / n, index=False)
    return outputs.register_stage(art, STAGE, t - 10_000_000)


def test_missing_manifest_digest_or_file_fails(tmp_path):
    art = tmp_path / "art"
    assert _run(art, names=("a.csv", "b.csv")) == ["a.csv", "b.csv"] and outputs.verify(art)[1] == []
    (art / "extra.csv").write_text("v\n1\n")
    assert any("extra.csv 没有登记摘要" in x for x in outputs.verify(art)[1])
    (art / "extra.csv").unlink()
    (art / "b.csv").unlink()
    assert outputs.verify(art)[1] == ["b.csv 已登记但文件不存在"]
    (art / outputs.REL).unlink()
    assert len(outputs.verify(art)[1]) == 1 and not (art / outputs.REL).exists()


def test_old_csv_is_not_attributed_to_a_new_run(tmp_path):
    art = tmp_path / "art"
    _run(art, names=("a.csv", "b.csv"))
    old = outputs.load(art)
    time.sleep(0.05)
    assert _run(art, code="k2", value=2.0, names=("a.csv",)) == ["a.csv"]                      # 新脚本没有重写 b.csv
    assert any("b.csv 没有登记摘要" in x for x in outputs.verify(art)[1])
    (art / outputs.REL).write_text(json.dumps(old))                                            # 旧清单配新 JSON
    assert sum("登记时的运行" in x for x in outputs.verify(art)[1]) == 2


def test_post_hoc_entries_come_from_the_commit_not_the_working_tree(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    art = root / "artifacts"
    root.mkdir()
    _run(art)
    (art / outputs.REL).unlink()
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=root, check=True,  # noqa: E731
                                    capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("add", "artifacts/a.csv", "artifacts/s.json")
    git("commit", "-q", "-m", "x")
    sha, good = git("rev-parse", "HEAD"), (art / "a.csv").read_bytes()
    (art / "a.csv").write_text("v\n9.0\n")                                                     # 当前目录的文件已被改动
    with monkeypatch.context() as mp:
        mp.setattr(outputs, "cross_check", lambda docs, tables: (0, ["不一致"]))
        with pytest.raises(ValueError, match="不登记"):
            outputs.register_commit(root, sha, {"a.csv": STAGE}, [])
        assert not (art / outputs.REL).exists()
        mp.setattr(outputs, "cross_check", lambda docs, tables: (1, []))
        e = outputs.register_commit(root, sha, {"a.csv": STAGE}, [])["a.csv"]
    assert e["sha256"] == outputs.sha256(good) and e["basis"] == "post_hoc" and e["commit"] == sha
    assert any("内容与登记的摘要不一致" in x for x in outputs.verify(art, root)[1])
    _resign(art, "a.csv")                                                                      # 连清单一起改，仍与登记的提交不符
    assert any(f"与提交 {sha[:7]} 中的文件不一致" in x for x in outputs.verify(art, root)[1])
