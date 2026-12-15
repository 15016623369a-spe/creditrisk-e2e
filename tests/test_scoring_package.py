"""离线评分包：导出 → 只从目录加载 → 与训练对象逐值一致；单行字典输入与批量一致；打乱批次不变；
未见类别与缺失值按训练时的规则处理；缺列 / 类型错误报错；冻结阈值不可行时不给批准决策。"""
import numpy as np
import pandas as pd
import pytest

from src.models.calibration import PlattCalibrator
from src.models.gbdt_trainer import CategoryEncoder, save_fitted, train_lgb
from src.models.scorecard_lr import ScorecardModel, scale_params
from src.scoring.package import ScoringPackage, export_package, scorecard_to_dict
from src.utils.config import load_config

CFG = load_config()
FEATS = ["a", "b", "c", "k"]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 8000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.uniform(size=n),
                       "k": pd.Categorical(rng.choice(list("xyzw"), n, p=[0.4, 0.3, 0.2, 0.1]))})
    df.loc[rng.uniform(size=n) < 0.1, "a"] = np.nan
    logit = -2.5 + 1.1 * df["a"].fillna(0) - 0.9 * df["b"] + (df["k"] == "x") * 0.8 - (df["k"] == "w") * 0.6
    df["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    tr, va, te = df.iloc[:5000], df.iloc[5000:6500], df.iloc[6500:]
    sc = ScorecardModel(CFG, 42).fit(tr, tr["y"], FEATS)
    enc = CategoryEncoder(CFG["gbdt"]["max_cat_levels"]).fit(tr, FEATS)
    fit = train_lgb(enc.transform(tr, FEATS), tr["y"], enc.transform(va, FEATS), va["y"], enc.cats, CFG, 150)
    mdir = tmp_path_factory.mktemp("models")
    save_fitted(fit, mdir, "V3")
    enc.to_json(mdir / "category_encoder.json")
    pl = PlattCalibrator().fit(fit.predict(enc.transform(va, FEATS)), va["y"])
    th = {"base_cut": 0.06, "challenger_cut": 0.08, "rate": 0.8, "target_bad_rate": 0.02, "fit_split": "valid", "fit_weeks": [0, 1],
          "score_scale": "raw", "tie_policy": "groups", "models": {"baseline": "V1", "challenger": "V3"}}
    s = CFG["scorecard"]
    out = tmp_path_factory.mktemp("pkg") / "scoring_package"
    export_package(out, scorecard=scorecard_to_dict(sc, scale_params(s["base_score"], s["base_odds"], s["pdo"])), champion_key="V3",
                   model_dir=mdir, platt=(pl.slope, pl.intercept), thresholds=th,
                   input_schema={"a": "numeric", "b": "numeric", "c": "numeric", "k": "categorical"}, provenance={"test": True})
    return out, sc, enc, fit, pl, th, te


def _ref(sc, enc, fit, pl, x):
    raw = fit.predict(enc.transform(x, fit.features))
    return pd.DataFrame({"v1_pd": sc.predict_proba(x), "v1_points": sc.score(x), "champion_pd_raw": raw, "champion_pd_platt": pl.predict(raw)},
                        index=x.index)


def _diff(a, b):
    return max(float(np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ("v1_pd", "v1_points", "champion_pd_raw", "champion_pd_platt"))


def test_package_reproduces_training_objects_and_frozen_decisions(built):
    out, sc, enc, fit, pl, th, te = built
    pkg = ScoringPackage(out)
    s, r = pkg.score(te[FEATS]), _ref(sc, enc, fit, pl, te)
    assert len(sc.features) >= 2 and _diff(s, r) < 1e-9
    assert (s["v1_approve"] == (r["v1_pd"] <= th["base_cut"])).all() and (s["champion_approve"] == (r["champion_pd_raw"] <= th["challenger_cut"])).all()


def test_single_row_dict_input_and_shuffled_batch_match_batch_scoring(built):
    out, *_ , te = built
    pkg = ScoringPackage(out)
    x = te[FEATS].head(40)
    batch = pkg.score(x)
    rows = [pd.DataFrame([{f: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for f, v in r.items()}], index=[i])
            for i, r in x.iterrows()]
    single = pd.concat([pkg.score(r) for r in rows])
    assert _diff(single, batch) == 0.0
    assert _diff(pkg.score(x.sample(frac=1.0, random_state=1)).loc[x.index], batch) == 0.0


def test_unseen_categories_and_missing_values_follow_training_rules(built):
    out, sc, enc, fit, pl, th, te = built
    x = te[FEATS].head(60).copy()
    x["k"] = x["k"].astype(object)
    x.loc[x.index[:20], "k"] = "never-seen"
    x.loc[x.index[20:40], ["a", "b"]] = np.nan
    assert _diff(ScoringPackage(out).score(x), _ref(sc, enc, fit, pl, x)) < 1e-9


def test_missing_column_and_wrong_type_raise(built):
    out, *_, te = built
    pkg = ScoringPackage(out)
    with pytest.raises(KeyError):
        pkg.score(te[["a", "b", "k"]].head(3))
    bad = te[FEATS].head(3).astype({"b": object})
    bad.loc[bad.index[0], "b"] = "abc"
    with pytest.raises(ValueError):
        pkg.score(bad)


def test_no_decisions_when_frozen_threshold_is_infeasible(built, tmp_path):
    out, sc, enc, fit, pl, th, te = built
    import json
    import shutil
    cp = tmp_path / "pkg"
    shutil.copytree(out, cp)
    m = json.loads((cp / "manifest.json").read_text())
    m["thresholds"]["challenger_cut"] = None
    (cp / "manifest.json").write_text(json.dumps(m))
    s = ScoringPackage(cp).score(te[FEATS].head(5))
    assert "champion_approve" not in s and "v1_approve" not in s
