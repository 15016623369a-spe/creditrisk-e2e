"""报告语义溯源：数字存在于产物中还不够，必须是该模型、该切分、该单位的值。

覆盖方案 P2 的三个故障注入：互换 V2 / V3 的 AUC、把 Valid 通过率填入 OOT 表、把相对下降 39.14% 写成 39.14 个百分点；
另测摘要短语按标签定位、CSV 来源、以及被引用产物运行信息不一致时报错。
"""
import json

import pandas as pd
import pytest

from src.reporting.provenance import Claim, inject, inputs_fingerprint, pick_injections, render, verify

META = {"data_source": "kaggle", "mode": "full", "dataset": "home_credit_2024", "seed": 42}


def _tbl(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


@pytest.fixture()
def case(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "models.json").write_text(json.dumps({"_meta": META, "rows": [
        {"version": "V2", "valid_auc": 0.8535, "oot_auc": 0.8651, "oot_ks": 0.5737},
        {"version": "V3", "valid_auc": 0.8588, "oot_auc": 0.8692, "oot_ks": 0.5837}]}))
    (art / "policy.json").write_text(json.dumps({"_meta": META, "frozen": {
        "valid": {"lr": {"approval_rate": 0.80}}, "oot": {"lr": {"approval_rate": 0.7868}, "gbdt": {"approval_rate": 0.9013}}},
        "bad_rate": {"abs_change": -0.0044, "rel_drop": 0.3914}}))
    pd.DataFrame({"fold": ["A", "A"], "model": ["V1", "V2"], "outer_auc": [0.7617, 0.8171]}).to_csv(art / "rolling.csv", index=False)
    md = "\n".join([
        "## 摘要", "",
        "- OOT 上，V2：AUC 0.8651、KS 0.5737；冠军 V3：AUC 0.8692、KS 0.5837。",
        "- 冻结阈值：坏账率变化 -0.44pp（相对下降 39.14%）。", "",
        _tbl(["版本", "Valid AUC", "OOT AUC"], [["V2", "0.8535", "0.8651"], ["V3", "0.8588", "0.8692"]]), "",
        _tbl(["模型", "OOT 通过率"], [["评分卡 V1", "78.68%"], ["冠军", "90.13%"]]), "",
        _tbl(["折", "V1 AUC", "V2 AUC"], [["A", "0.7617", "0.8171"]]), ""])
    tb = lambda row, col, head: {"kind": "table", "header_has": head, "row": row, "col": col}     # noqa: E731
    tx = lambda after, label: {"kind": "text", "anchor": "- OOT 上", "after": after, "label": label}  # noqa: E731
    claims = [
        Claim("ladder.V2.valid_auc", "report", tb("V2", "Valid AUC", ["版本", "OOT AUC"]), "models.json", "rows[version=V2].valid_auc", "decimal", 4, model="V2", split="valid"),
        Claim("ladder.V3.valid_auc", "report", tb("V3", "Valid AUC", ["版本", "OOT AUC"]), "models.json", "rows[version=V3].valid_auc", "decimal", 4, model="V3", split="valid"),
        Claim("ladder.V2.oot_auc", "report", tb("V2", "OOT AUC", ["版本", "OOT AUC"]), "models.json", "rows[version=V2].oot_auc", "decimal", 4, model="V2", split="oot"),
        Claim("ladder.V3.oot_auc", "report", tb("V3", "OOT AUC", ["版本", "OOT AUC"]), "models.json", "rows[version=V3].oot_auc", "decimal", 4, model="V3", split="oot"),
        Claim("frozen.V1.oot_approval_rate", "report", tb("评分卡 V1", "OOT 通过率", ["模型", "OOT 通过率"]), "policy.json",
              "frozen.oot.lr.approval_rate", "percent", 2, "x100", model="V1", split="oot", policy="frozen"),
        Claim("summary.V2.oot_ks", "report", tx("V2：", "KS "), "models.json", "rows[version=V2].oot_ks", "decimal", 4, model="V2", split="oot"),
        Claim("summary.V3.oot_ks", "report", tx("冠军 V3：", "KS "), "models.json", "rows[version=V3].oot_ks", "decimal", 4, model="V3", split="oot"),
        Claim("summary.bad_rate.abs", "report", {"kind": "text", "anchor": "- 冻结阈值", "after": "变化 ", "label": None}, "policy.json",
              "bad_rate.abs_change", "pp", 2, "x100", policy="frozen"),
        Claim("summary.bad_rate.rel", "report", {"kind": "text", "anchor": "- 冻结阈值", "after": "相对下降 ", "label": None}, "policy.json",
              "bad_rate.rel_drop", "relative_percent", 2, "x100", policy="frozen"),
        Claim("rolling.A.V2.outer_auc", "report", tb("A", "V2 AUC", ["折", "V2 AUC"]), "rolling.csv", "fold=A&model=V2#outer_auc", "decimal", 4, model="V2"),
    ]
    return art, md, claims


def _fails(claims, md, art):
    return {r.claim.metric_id: r for r in verify(claims, {"report": md}, art) if not r.ok}


def test_clean_report_passes_and_numbers_render_like_the_report(case):
    art, md, claims = case
    assert _fails(claims, md, art) == {}
    assert render(0.3914, "relative_percent", 2, "x100") == "39.14%"
    assert render(18259, "signed_count", 0) == "+18,259" and render(11.45, "pp_cn", 2) == "+11.45 个百分点"


def test_swapping_v2_and_v3_auc_fails_even_though_both_numbers_exist(case):
    art, md, claims = case
    bad = md.replace("| V2 | 0.8535 | 0.8651 |", "| V2 | 0.8535 | 0.8692 |").replace("| V3 | 0.8588 | 0.8692 |", "| V3 | 0.8588 | 0.8651 |")
    f = _fails(claims, bad, art)
    assert set(f) == {"ladder.V2.oot_auc", "ladder.V3.oot_auc"} and f["ladder.V2.oot_auc"].kind == "value_mismatch"


def test_valid_approval_rate_in_oot_table_fails(case):
    art, md, claims = case
    bad = md.replace("| 评分卡 V1 | 78.68% |", "| 评分卡 V1 | 80.00% |")          # Valid 上的通过率 80.00%
    f = _fails(claims, bad, art)
    assert set(f) == {"frozen.V1.oot_approval_rate"} and f["frozen.V1.oot_approval_rate"].actual == "80.00%"


def test_relative_drop_written_as_percentage_points_fails_on_unit(case):
    art, md, claims = case
    bad = md.replace("相对下降 39.14%", "相对下降 39.14 个百分点")
    f = _fails(claims, bad, art)
    assert set(f) == {"summary.bad_rate.rel"} and f["summary.bad_rate.rel"].kind == "unit_mismatch"


def test_text_label_is_bound_to_the_model_it_follows(case):
    art, md, claims = case
    bad = md.replace("KS 0.5737；", "KS 0.5837；", 1).replace("KS 0.5837。", "KS 0.5737。")   # 摘要里互换两个模型的 KS
    assert set(_fails(claims, bad, art)) == {"summary.V2.oot_ks", "summary.V3.oot_ks"}


def test_missing_location_and_source_are_reported(case):
    art, md, claims = case
    f = _fails(claims, md.replace("| A | 0.7617 | 0.8171 |", "| B | 0.7617 | 0.8171 |"), art)
    assert f["rolling.A.V2.outer_auc"].kind == "not_found"
    broken = [Claim("x", "report", claims[0].locator, "models.json", "rows[version=V9].oot_auc", "decimal", 4)]
    assert _fails(broken, md, art)["x"].kind == "source_error"


def test_self_injection_picks_all_three_faults_and_each_is_caught(case):
    art, md, claims = case
    res = verify(claims, {"report": md}, art)
    picks = pick_injections(res)
    assert set(picks) == {"swap_models", "wrong_split", "wrong_unit"}
    for kind, (_, rs) in picks.items():
        assert any(not r.ok for r in verify(claims, {"report": inject(md, kind, rs)}, art)), kind


def test_inputs_from_different_runs_are_flagged(case, tmp_path):
    art, md, claims = case
    fp = inputs_fingerprint(claims, art, {}, "full")
    assert fp["problems"] == [] and len(fp["run_id"]) == 12
    p = json.loads((art / "policy.json").read_text())
    p["_meta"]["mode"] = "smoke"
    (art / "policy.json").write_text(json.dumps(p))
    fp2 = inputs_fingerprint(claims, art, {}, "full")
    assert any("不一致" in x for x in fp2["problems"]) and fp2["run_id"] != fp["run_id"]
