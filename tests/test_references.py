"""研究基准的缓存判定与校验加载：缺失要明确报错，输入变化必须使缓存失效，预测被改动或与本次切分不一致必须拒绝。"""
import copy

import numpy as np
import pandas as pd
import pytest

from src.data import references as refs
from src.utils.config import RunContext, load_config

CFG = load_config()


def _ctx(tmp, cfg=None) -> RunContext:
    raw = tmp / "raw"
    raw.mkdir(exist_ok=True)
    pd.DataFrame({"case_id": [1, 2, 3]}).to_parquet(raw / "train_base.parquet")
    return RunContext(cfg or copy.deepcopy(CFG), "smoke", raw, tmp / "proc", tmp / "art", "kaggle")


def _sp(order=(1, 2, 3)) -> pd.DataFrame:
    sp = pd.DataFrame({"case_id": [1, 2, 3], "WEEK_NUM": [0, 70, 80], "target": [0, 1, 0], "split": ["train", "valid", "oot"],
                       "date_decision": ["2020-01-01"] * 3})
    return sp.set_index("case_id").loc[list(order)].reset_index()


def _save(ctx, sp, variant="R0"):
    inputs = refs.expected_inputs(ctx, variant, sp, False)
    preds = pd.DataFrame({"id": [3, 1, 2], "split": ["oot", "train", "valid"], "week": [80, 0, 70], "y": [0, 0, 1],
                          "V1": [0.3, 0.1, 0.2], "V4_xgb": [0.6, 0.4, 0.5]})
    refs.save(ctx, variant, preds, {"models": {}}, inputs, {})
    return inputs


def test_missing_reference_fails_clearly(tmp_path):
    ctx = _ctx(tmp_path)
    assert refs.status(ctx, "R0", refs.expected_inputs(ctx, "R0", _sp(), False))[0] == "missing"
    with pytest.raises(refs.ReferenceError, match="缺少研究基准"):
        refs.load_reference(ctx, "R0", _sp())


def test_cache_reused_only_when_all_inputs_match(tmp_path):
    ctx, sp = _ctx(tmp_path), _sp()
    _save(ctx, sp)
    assert refs.status(ctx, "R0", refs.expected_inputs(ctx, "R0", sp, False)) == ("reuse", [])
    cfg2 = copy.deepcopy(CFG)
    cfg2["seed"] = 7                                                              # 改种子
    st, diff = refs.status(_ctx(tmp_path, cfg2), "R0", refs.expected_inputs(_ctx(tmp_path, cfg2), "R0", sp, False))
    assert st == "stale" and "seed" in diff
    moved = sp.assign(split=["train", "train", "oot"])                            # 改时间边界
    assert "split_hash" in refs.status(ctx, "R0", refs.expected_inputs(ctx, "R0", moved, False))[1]
    cfg3 = copy.deepcopy(CFG)
    cfg3["compliance"]["protected_attributes_dropped"] = cfg3["compliance"]["protected_attributes_dropped"][:-1]   # 改特征规则
    assert "feature_rules_hash" in refs.status(_ctx(tmp_path, cfg3), "R0", refs.expected_inputs(_ctx(tmp_path, cfg3), "R0", sp, False))[1]
    assert "depth2_used" in refs.status(ctx, "R0", refs.expected_inputs(ctx, "R0", sp, True))[1]
    with pytest.raises(refs.ReferenceError, match="已过期"):
        refs.load_reference(ctx, "R0", moved, refs.expected_inputs(ctx, "R0", moved, False))


def test_load_aligns_by_id_and_rejects_tampering(tmp_path):
    ctx, sp = _ctx(tmp_path), _sp()
    inputs = _save(ctx, sp)
    got = refs.load_reference(ctx, "R0", _sp(order=(2, 3, 1)), inputs)
    assert got["id"].tolist() == [2, 3, 1] and np.allclose(got["V1"], [0.2, 0.3, 0.1])     # 按 ID 对齐，与行序无关
    with pytest.raises(refs.ReferenceError, match="标签或切分"):
        refs.load_reference(ctx, "R0", sp.assign(target=[1, 1, 0]))
    p = tmp_path / "proc" / "references" / "R0" / "preds.parquet"
    pd.read_parquet(p).assign(V1=[0.9, 0.1, 0.2]).to_parquet(p, index=False)
    with pytest.raises(refs.ReferenceError, match="哈希"):
        refs.load_reference(ctx, "R0", sp, inputs)


def test_equal_length_raw_value_change_invalidates_cache(tmp_path):
    """两份同名、字节数相同的有效 Parquet，只把一个金额从 123 改成 124：原始数据清单必须不同，缓存判定为过期。"""
    ctx = _ctx(tmp_path)
    sp = _sp()
    f = ctx.raw_dir / "train_applprev_1_0.parquet"
    pd.DataFrame({"case_id": [1, 2], "credamount_590A": [123.0, 50.0]}).to_parquet(f)
    size_a, inputs = f.stat().st_size, _save(ctx, sp)
    h_a = refs.raw_manifest_hash(ctx.raw_dir)
    pd.DataFrame({"case_id": [1, 2], "credamount_590A": [124.0, 50.0]}).to_parquet(f)
    assert f.stat().st_size == size_a                                # 等长改值
    assert refs.raw_manifest_hash(ctx.raw_dir) != h_a
    st, diff = refs.status(ctx, "R0", refs.expected_inputs(ctx, "R0", sp, False))
    assert st == "stale" and "raw_manifest_hash" in diff and inputs["raw_manifest_hash"] == h_a


def test_availability_rules_are_part_of_the_code_inputs():
    assert "configs/feature_availability.yaml" in refs.CODE_GLOBS
