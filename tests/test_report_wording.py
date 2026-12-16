"""报告措辞：修正口径后 GBDT 的 OOT AUC 变化方向，只在数据与两种配对区间都支持时才写成结论。"""
from __future__ import annotations

import pytest

from scripts.build_report import _av_direction, _av_summary_tail, _availability_reading


def _u(**ci: tuple[float, float]) -> dict:
    """ci：模型 → (区间下限, 上限)，DeLong 与分块区间取相同值。"""
    return {"config": {"main_block_weeks": 2}, "families": {"availability": {"comparisons": [
        {"model_a": f"{m}@full", "model_b": f"{m}@old", "delong": {"delta": (lo + hi) / 2, "ci_low": lo, "ci_high": hi},
         "block_bootstrap": {"auc": {"ci_low": lo, "ci_high": hi, "crosses_zero": lo <= 0 <= hi}}} for m, (lo, hi) in ci.items()]}}}


WIDE, NEG = (-0.002, 0.002), (-0.004, -0.001)


@pytest.mark.parametrize("deltas, u, want", [
    ({"V2": 0.0008, "V3": 0.0}, _u(V2=WIDE, V3=WIDE), "not_down"),
    ({"V2": 0.0008, "V3": -0.0005}, _u(V2=WIDE, V3=WIDE), "mixed"),
    ({"V2": -0.0008, "V3": -0.0005}, _u(V2=WIDE, V3=NEG), "weak_down"),
    ({"V2": -0.0008, "V3": -0.0005}, None, "weak_down"),
    ({"V2": -0.002, "V3": -0.003}, _u(V2=NEG, V3=NEG), "down")])
def test_direction(deltas, u, want):
    assert _av_direction(deltas, u) == want


@pytest.mark.parametrize("v2, v3, u, biased", [
    (0.8648, 0.8688, _u(V2=WIDE, V3=WIDE), False),        # V2 升、V3 降：不能写“旧口径偏乐观”
    (0.8600, 0.8650, _u(V2=NEG, V3=NEG), True)])
def test_optimism_claim_needs_both_models_and_intervals(v2, v3, u, biased):
    old = {"V2": 0.8640, "V3": 0.8693}
    res = [{"level": lv, "model": m, "oot_auc": x} for lv, d in (("old", old), ("full", {"V2": v2, "V3": v3})) for m, x in d.items()]
    AV = {"main_level": "full", "levels": ["old", "full"], "results": res, "post_decision_payments": {"by_split": {"train": {}}}}
    for text in (_availability_reading(AV, u)[-1], _av_summary_tail({(r["level"], r["model"]): r for r in res}, "full", u)):
        assert ("旧口径的数字偏乐观。" in text) == biased
        assert ("有升有降" in text) == (not biased)
