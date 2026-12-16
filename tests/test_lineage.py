"""产物输入清单：配置 / 规则 / 原始数据 / 代码改变而产物未重新生成时，验收必须失败；比对的是产物已记录的清单，不重新签发。"""
import json
import shutil

import pandas as pd
import yaml

from src.reporting.provenance import Claim, inputs_fingerprint
from src.utils import lineage
from src.utils.config import ROOT, RunContext, load_config


def _proj(tmp):
    """最小项目副本：配置、规则、一份原始数据、src 与 sql。"""
    root = tmp / "proj"
    (root / "configs").mkdir(parents=True)
    for f in ("config.yaml", "feature_availability.yaml"):
        shutil.copy2(ROOT / "configs" / f, root / "configs" / f)
    for d in ("src", "sql"):
        shutil.copytree(ROOT / d, root / d, ignore=shutil.ignore_patterns("__pycache__"))
    raw = root / "raw"
    raw.mkdir()
    pd.DataFrame({"case_id": [1, 2], "credamount_590A": [123.0, 50.0]}).to_parquet(raw / "train_base.parquet")
    return root, raw


def _artifacts(art, rec, names=("a.json", "b.json")):
    art.mkdir(exist_ok=True)
    meta = {"data_source": "kaggle", "mode": "full", "dataset": "home_credit_2024", "seed": 42}
    for n in names:
        (art / n).write_text(json.dumps({"_meta": meta | {"lineage": rec}, "x": {"v": 0.5}}))


def test_config_change_without_rerun_fails_the_check(tmp_path):
    """方案验收反例：只把 train_max_week 从 63 改成 62、保留全部旧产物，检查必须报出配置已改变。"""
    root, raw = _proj(tmp_path)
    art = tmp_path / "art"
    _artifacts(art, lineage.current_inputs(raw, root) | {"stage": None, "stage_code": None})
    claims = [Claim("x", "report", {}, "a.json", "x.v", "decimal", 4)]
    ok = inputs_fingerprint(claims, art, "full", lineage.current_inputs(raw, root))
    assert ok["problems"] == [] and ok["run_id"] is not None
    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text())
    assert cfg["split"]["train_max_week"] == 63
    cfg["split"]["train_max_week"] = 62
    (root / "configs" / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    bad = inputs_fingerprint(claims, art, "full", lineage.current_inputs(raw, root))
    assert len(bad["problems"]) == 2 and all("config" in x for x in bad["problems"])
    assert bad["run_id"] == ok["run_id"]                      # 运行编号来自产物已记录的清单，不按当前文件重新签发


def test_comment_only_config_edit_does_not_invalidate(tmp_path):
    root, raw = _proj(tmp_path)
    before = lineage.current_inputs(raw, root)
    p = root / "configs" / "config.yaml"
    p.write_text(p.read_text() + "\n# 只加一行注释\n")
    assert lineage.current_inputs(raw, root) == before


def test_raw_value_rules_and_code_changes_are_detected(tmp_path):
    root, raw = _proj(tmp_path)
    before = lineage.current_inputs(raw, root)
    pd.DataFrame({"case_id": [1, 2], "credamount_590A": [124.0, 50.0]}).to_parquet(raw / "train_base.parquet")   # 等长改值
    after_raw = lineage.current_inputs(raw, root)
    assert after_raw["raw_data"] != before["raw_data"]
    r = root / "configs" / "feature_availability.yaml"
    r.write_text(r.read_text().replace("pmts_month_158T", "pmts_month_XXXX"))
    assert lineage.current_inputs(raw, root)["availability_rules"] != after_raw["availability_rules"]
    (root / "sql" / "02_applprev_features.sql").write_text("-- changed\n")
    assert lineage.current_inputs(raw, root)["shared_code"] != after_raw["shared_code"]
    rep = root / "src" / "reporting" / "claims.py"                # 报告层代码不属于产物的上游
    code = lineage.current_inputs(raw, root)["shared_code"]
    rep.write_text(rep.read_text() + "\n# 报告措辞改动\n")
    assert lineage.current_inputs(raw, root)["shared_code"] == code


def test_old_artifacts_without_lineage_and_mixed_runs_are_flagged(tmp_path):
    root, raw = _proj(tmp_path)
    cur = lineage.current_inputs(raw, root)
    art = tmp_path / "art"
    _artifacts(art, cur | {"stage": None, "stage_code": None}, names=("a.json",))
    (art / "old.json").write_text(json.dumps({"_meta": {"data_source": "kaggle", "mode": "full"}, "v": 1}))
    (art / "other.json").write_text(json.dumps({"_meta": {"lineage": dict(cur, raw_data="0" * 16)}}))
    (art / "run_meta.json").write_text(json.dumps({"stages": {}}))              # 不带 _meta 的运行记录不参与
    probs = lineage.check({p.name: json.loads(p.read_text()).get("_meta") for p in art.glob("*.json") if "_meta" in json.loads(p.read_text())}, cur, root)
    assert any("old.json" in x and "旧产物" in x for x in probs)
    assert any("other.json" in x and "raw_data" in x for x in probs)
    assert any("彼此不一致" in x for x in probs)


def test_ctx_save_records_lineage(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"case_id": [1]}).to_parquet(raw / "train_base.parquet")
    ctx = RunContext(load_config(), "smoke", raw, tmp_path / "proc", tmp_path / "art", "kaggle")
    (tmp_path / "art").mkdir()
    ctx.save({"v": 1}, "x.json")
    lin = json.loads((tmp_path / "art" / "x.json").read_text())["_meta"]["lineage"]
    assert set(lineage.SHARED_KEYS) <= set(lin) and lin["raw_data"] == lineage.raw_digest(raw)
