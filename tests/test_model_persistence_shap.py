"""模型落盘/加载往返一致性，以及原生 TreeSHAP 贡献的可加性（贡献和 + 基准值 = 预测 log-odds）。"""
import numpy as np
import pandas as pd
import pytest

from src.models.explain import tree_contributions
from src.models.gbdt_trainer import CategoryEncoder, load_fitted, save_fitted, train_cat, train_lgb, train_xgb
from src.utils.config import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.uniform(size=n),
                       "k": pd.Categorical(rng.choice(list("xyz"), n))})
    logit = -3 + 1.2 * df["a"] - 0.8 * df["b"] + (df["k"] == "x") * 0.9
    df["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    tr, va = df.iloc[:3000], df.iloc[3000:]
    enc = CategoryEncoder(CFG["gbdt"]["max_cat_levels"]).fit(tr, ["a", "b", "c", "k"])
    return enc, enc.transform(tr, ["a", "b", "c", "k"]), tr["y"], enc.transform(va, ["a", "b", "c", "k"]), va["y"]


@pytest.mark.parametrize("trainer", ["lgb", "xgb", "cat"])
def test_save_load_roundtrip_and_shap_additivity(tmp_path, data, trainer):
    enc, xtr, ytr, xva, yva = data
    if trainer == "lgb":
        f = train_lgb(xtr, ytr, xva, yva, enc.cats, CFG, 200)
    elif trainer == "xgb":
        f = train_xgb(xtr, ytr, xva, yva, CFG, 200)
    else:
        f = train_cat(xtr, ytr, xva, yva, enc.cats, CFG, 200)
    save_fitted(f, tmp_path, "m")
    g = load_fitted(tmp_path, "m")
    assert g.features == f.features and g.best_iter == f.best_iter
    assert np.max(np.abs(g.predict(xva) - f.predict(xva))) < 1e-6
    sv, base = tree_contributions(g, xva)                    # 内部已断言可加性
    assert sv.shape == (len(xva), len(f.features))
    assert np.abs(sv).mean(axis=0)[f.features.index("a")] > np.abs(sv).mean(axis=0)[f.features.index("c")]


def test_encoder_json_roundtrip(tmp_path, data):
    enc, xtr, *_ = data
    enc.to_json(tmp_path / "enc.json")
    enc2 = CategoryEncoder.from_json(tmp_path / "enc.json")
    df = pd.DataFrame({"a": [0.1], "b": [0.2], "c": [0.3], "k": pd.Categorical(["never_seen"])})
    pd.testing.assert_frame_equal(enc.transform(df, ["a", "b", "c", "k"]), enc2.transform(df, ["a", "b", "c", "k"]))
