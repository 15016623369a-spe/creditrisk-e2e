"""冻结阈值策略：阈值只由拟合时段决定；执行时不接收评估时段标签；决定逐笔独立、与批次构成无关。"""
import numpy as np
import pandas as pd
import pytest

from src.policy.threshold_policy import apply_cut, approve_top, fit_frozen_pair, frozen_outcomes


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    n = 8000
    p = rng.uniform(0.0, 0.15, n)
    y = (rng.uniform(size=n) < p).astype(int)
    base = p + rng.normal(0, 0.05, n)                  # 较弱的排序
    chal = p + rng.normal(0, 0.01, n)                  # 较强的排序
    return y, base, chal


def test_fit_respects_quota_and_limit(data):
    y, b, c = data
    fit = slice(0, 4000)
    r = fit_frozen_pair(y[fit], b[fit], c[fit], 0.80, 1000)
    assert r["status"] == "ok" and r["base_fit_approved"] >= 3200
    approved = c[fit] <= r["challenger_cut"]
    assert y[fit][approved].mean() <= r["target_bad_rate"] + 1e-12
    assert approved.sum() == r["challenger_fit_approved"] >= r["base_fit_approved"]     # 更好的排序在同等坏账率下批准更多


def test_infeasible_is_reported_not_relaxed(data):
    y, b, _ = data
    worst = -b                                                                         # 与风险反向的分数
    with pytest.raises(ValueError, match="基线批准样本不足"):                           # 最少批准数超过基线配额：直接拒绝
        fit_frozen_pair(y[:4000], b[:4000], worst[:4000], 0.80, 3500)
    r = fit_frozen_pair(y[:4000], b[:4000], worst[:4000], 0.80, 3000)
    assert r["status"] == "infeasible" and r["challenger_cut"] is None
    with pytest.raises(ValueError):
        apply_cut(worst, r["challenger_cut"])


def test_decisions_ignore_eval_labels_order_and_batch(data):
    y, b, c = data
    r = fit_frozen_pair(y[:4000], b[:4000], c[:4000], 0.80, 1000)
    ids = np.arange(4000, 8000)
    ev = pd.DataFrame({"id": ids, "score": c[4000:], "y": y[4000:]})
    dec = pd.Series(apply_cut(ev["score"], r["challenger_cut"]), index=ev["id"])
    shuffled = ev.assign(y=np.random.default_rng(1).permutation(ev["y"]))            # 打乱评估标签
    assert (pd.Series(apply_cut(shuffled["score"], r["challenger_cut"]), index=shuffled["id"]) == dec).all()
    perm = ev.sample(frac=1, random_state=3)                                          # 打乱输入顺序
    assert (pd.Series(apply_cut(perm["score"], r["challenger_cut"]), index=perm["id"]).reindex(ids) == dec).all()
    extra = pd.concat([ev, pd.DataFrame({"id": [-1, -2], "score": [0.0, 1.0], "y": [0, 1]})])   # 新增样本
    assert (pd.Series(apply_cut(extra["score"], r["challenger_cut"]), index=extra["id"]).reindex(ids) == dec).all()
    # 对照：固定配额依赖批次构成，加入新样本后原样本的决定可以改变
    quota = pd.Series(approve_top(ev["score"].to_numpy(), 0.8), index=ids)
    quota2 = pd.Series(approve_top(extra["score"].to_numpy(), 0.8), index=extra["id"]).reindex(ids)
    assert len(ev) == len(quota) and quota2.dtype == bool


def test_complete_tie_groups(data):
    y = data[0][:1000]
    flat = np.full(1000, 0.05)
    r = fit_frozen_pair(y, np.linspace(0, 1, 1000), flat, 0.80, 1)
    assert r["challenger_cut"] in (None, 0.05)
    if r["challenger_cut"] is not None:
        assert apply_cut(flat, r["challenger_cut"]).all()                                # 同分同批准


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        fit_frozen_pair([0, 1], [0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        fit_frozen_pair([0, 2], [0.1, 0.2], [0.1, 0.2])
    with pytest.raises(ValueError):
        apply_cut([0.1, np.nan], 0.5)


def test_outcomes_pool_numerators_and_denominators():
    t = frozen_outcomes(np.array([1, 1, 0, 1], bool), np.array([1, 0, 1, 0]), np.array([10.0, 20.0, 30.0, 40.0]), np.array([1, 1, 2, 2]))
    w1, w2 = t.set_index("g").loc[1], t.set_index("g").loc[2]
    assert w1["approved"] == 2 and w1["bads"] == 1 and w1["bad_rate"] == 0.5 and w1["default_amount"] == 10.0
    assert w2["approved"] == 1 and w2["bad_rate"] == 0.0 and w2["approved_amount"] == 40.0
