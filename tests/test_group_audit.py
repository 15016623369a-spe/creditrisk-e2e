"""阶段 10 的口径：误拒率 / 风险拦截率方向、单位经济、盈亏平衡分段、分群校准差距（以 experiments/10 的函数为准）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.metrics.uncertainty import block_multiplicities
from src.policy.threshold_policy import approve_top, loan_profit

_spec = importlib.util.spec_from_file_location("audit10", Path(__file__).resolve().parents[1] / "experiments" / "10_calibration_group_audit.py")
audit10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit10)


def _toy():
    #            0  1  2  3  4  5  6  7
    y = np.array([0, 0, 1, 1, 0, 0, 1, 0], dtype=float)
    grp = np.array(["F", "F", "F", "M", "M", "M", "M", "missing"], dtype=object)
    ap = np.array([1, 0, 0, 1, 1, 1, 0, 1], dtype=bool)
    week = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    return y, grp, ap, week


def test_error_rate_definitions_and_denominators():
    y, grp, ap, week = _toy()
    M = np.ones((1, 4))
    rows, gaps = audit10.error_rates(y, {("frozen", "m"): ap}, grp, week, M, {}, 0.8, 0.95)
    r = {x["group"]: x for x in rows}
    # F：好客 2 人（批准 1、拒绝 1），坏客 1 人（拒绝）
    assert (r["F"]["n_good"], r["F"]["n_bad"], r["F"]["approved"]) == (2, 1, 1)
    assert r["F"]["false_reject_rate"] == 0.5 and r["F"]["risk_capture_rate"] == 1.0
    # M：好客 2 人全部批准，坏客 2 人中拒绝 1 人
    assert r["M"]["false_reject_rate"] == 0.0 and r["M"]["risk_capture_rate"] == 0.5
    assert r["missing"]["n"] == 1 and r["all"]["n"] == 8
    g = {(x["metric"]): x for x in gaps}
    assert g["false_reject_rate"]["estimate"] == 0.5 and g["risk_capture_rate"]["estimate"] == 0.5
    assert abs(g["approval_rate"]["estimate"] - (1 / 3 - 3 / 4)) < 1e-12
    assert abs(g["disparate_impact_ratio"]["estimate"] - (1 / 3) / (3 / 4)) < 1e-12


def test_quota_gaps_rerank_equals_point_on_identity_weights():
    """全 1 的周抽样矩阵下，重采样内重新排名必须复现原样本的批准名单：区间上下限都等于点估计。"""
    r = np.random.default_rng(4)
    n = 400
    y = (r.random(n) < 0.1).astype(float)
    s = np.round(r.random(n) + y, 2)                                           # 含并列分
    grp = np.where(r.random(n) < 0.6, "F", "M").astype(object)
    week = np.sort(r.integers(0, 5, n))
    ap = approve_top(s, 0.8)
    _, gaps = audit10.error_rates(y, {("quota", "m"): ap}, grp, week, np.ones((7, 5)), {"m": s}, 0.8, 0.95)
    for g in gaps:
        if g["metric"] != "disparate_impact_ratio":
            assert abs(g["ci_low"] - g["estimate"]) < 1e-12 and abs(g["ci_high"] - g["estimate"]) < 1e-12, g["metric"]


def test_economics_and_breakeven_bands():
    y = np.array([0, 1, 0, 1, 0], dtype=float)
    amt = np.array([100, 200, 300, 400, 500], dtype=float)
    ap = np.array([1, 1, 0, 0, 1], dtype=bool)
    e = audit10.economics(y, amt, {("p", "m"): ap}, 0.1, 0.5, 1.0)[0]
    assert e["interest_income"] == pytest.approx((100 + 500) * 0.1)
    assert e["loss"] == pytest.approx(200 * 0.5)
    assert e["profit"] == pytest.approx(loan_profit(y, amt, 0.1, 0.5, 1.0)[ap].sum())
    assert e["profit_per_application"] == pytest.approx(e["profit"] / 5)
    p_star = 0.1 / (0.1 + 0.5)
    p = np.array([0.05, 0.15, 0.17, 0.30, 0.90])
    b = audit10.breakeven_bands(y, amt, p, p, p_star, [0.5, 1.0, 2.0], 0.1, 0.5, 1.0)
    assert sum(x["n"] for x in b) == 5
    assert all((x["ev_decision"] == "approve") == (x["p_high"] <= p_star + 1e-12) for x in b)
    assert sum(x["profit_if_approved"] for x in b) == pytest.approx(loan_profit(y, amt, 0.1, 0.5, 1.0).sum())


def test_group_calibration_gap_sign():
    r = np.random.default_rng(2)
    n = 4000
    grp = np.where(r.random(n) < 0.5, "F", "M").astype(object)
    p = np.full(n, 0.05)
    y = (r.random(n) < np.where(grp == "F", 0.03, 0.05)).astype(float)        # F 实际更低 → 同一预测下 F 被高估
    week = np.sort(r.integers(0, 6, n))
    rows, gaps = audit10.group_calibration(y, {"raw": p}, grp, week, block_multiplicities(6, 2, 100, 3), 0.95)
    g = {x["group"]: x for x in rows}
    assert g["F"]["gap"] > g["M"]["gap"]
    assert gaps[0]["estimate"] == pytest.approx(g["F"]["gap"] - g["M"]["gap"])
    assert g["all"]["n"] == n and g["F"]["n"] + g["M"]["n"] == n
