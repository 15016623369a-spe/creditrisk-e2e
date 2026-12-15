"""离线评分包：导出 → 只从目录加载 → 与训练对象逐值一致；单行字典输入与批量一致；打乱批次不变；
未见类别与缺失值按训练时的规则处理；缺列 / 类型错误报错；冻结阈值不可行时不给批准决策。"""
import numpy as np
import pandas as pd
import pytest

from src.models.calibration import PlattCalibrator
from src.models.gbdt_trainer import CategoryEncoder, save_fitted, train_lgb
from src.models.scorecard_lr import ScorecardModel, scale_params
from src.scoring.package import PackageIntegrityError, ScoringPackage, export_package, platt_transform, scorecard_to_dict, sha256
from src.utils.config import load_config

CFG = load_config()
FEATS = ["a", "b", "c", "k"]
DIGEST: dict[str, str] = {}             # 导出方登记的交付清单摘要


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
    _, digest = export_package(out, scorecard=scorecard_to_dict(sc, scale_params(s["base_score"], s["base_odds"], s["pdo"])), champion_key="V3",
                               model_dir=mdir, platt=(pl.slope, pl.intercept), thresholds=th,
                               input_schema={"a": "numeric", "b": "numeric", "c": "numeric", "k": "categorical"}, provenance={"test": True})
    DIGEST[str(out)] = digest
    return out, sc, enc, fit, pl, th, te


def _load(out, digest=None):
    return ScoringPackage(out, digest or DIGEST[str(out)])


def _ref(sc, enc, fit, pl, x):
    raw = fit.predict(enc.transform(x, fit.features))
    return pd.DataFrame({"v1_pd": sc.predict_proba(x), "v1_points": sc.score(x), "champion_pd_raw": raw, "champion_pd_platt": pl.predict(raw)},
                        index=x.index)


def _diff(a, b):
    return max(float(np.max(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) for c in ("v1_pd", "v1_points", "champion_pd_raw", "champion_pd_platt"))


def test_package_reproduces_training_objects_and_frozen_decisions(built):
    out, sc, enc, fit, pl, th, te = built
    pkg = _load(out)
    s, r = pkg.score(te[FEATS]), _ref(sc, enc, fit, pl, te)
    assert len(sc.features) >= 2 and _diff(s, r) < 1e-9
    assert (s["v1_approve"] == (r["v1_pd"] <= th["base_cut"])).all() and (s["champion_approve"] == (r["champion_pd_raw"] <= th["challenger_cut"])).all()


def test_single_row_dict_input_and_shuffled_batch_match_batch_scoring(built):
    out, *_ , te = built
    pkg = _load(out)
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
    assert _diff(_load(out).score(x), _ref(sc, enc, fit, pl, x)) < 1e-9


def test_missing_column_and_wrong_type_raise(built):
    out, *_, te = built
    pkg = _load(out)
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
    d = json.loads((cp / "delivery.json").read_text())
    d["thresholds"]["challenger_cut"] = None
    (cp / "delivery.json").write_text(json.dumps(d))                  # 合法交付：重新登记交付清单摘要
    s = ScoringPackage(cp, sha256(cp / "delivery.json")).score(te[FEATS].head(5))
    assert "champion_approve" not in s and "v1_approve" not in s


@pytest.mark.parametrize("target", ["scorecard", "model", "meta", "encoder", "threshold", "calibration", "manifest_version"])
def test_tampered_package_is_rejected_before_scoring(built, tmp_path, target):
    """篡改评分卡（截距 +0.1）、树模型、模型元数据、编码字典、阈值、校准或清单版本：加载即被拒绝，不进入打分。"""
    import json
    import shutil
    out, *_ = built
    cp = tmp_path / "pkg"
    shutil.copytree(out, cp)

    def edit(name, fn):
        d = json.loads((cp / name).read_text())
        fn(d)
        (cp / name).write_text(json.dumps(d))
    if target == "scorecard":
        edit("scorecard.json", lambda d: d.update(intercept=d["intercept"] + 0.1))
    elif target == "model":
        (cp / "V3.lgb.txt").write_bytes((cp / "V3.lgb.txt").read_bytes() + b"\n")
    elif target == "meta":
        edit("V3.meta.json", lambda d: d.update(best_iter=d["best_iter"] - 1))
    elif target == "encoder":
        edit("category_encoder.json", lambda d: d["maps"]["k"].update({"x": 9}))
    elif target == "threshold":
        edit("delivery.json", lambda d: d["thresholds"].update(base_cut=0.07))
    elif target == "calibration":
        edit("delivery.json", lambda d: d["calibration"].update(intercept=d["calibration"]["intercept"] + 0.1))
    else:
        edit("manifest.json", lambda d: d.update(package_version=1))
    with pytest.raises(PackageIntegrityError):
        ScoringPackage(cp, DIGEST[str(out)])


def test_loading_requires_the_registered_digest(built):
    out, *_ = built
    with pytest.raises(PackageIntegrityError):
        ScoringPackage(out, "")
    with pytest.raises(PackageIntegrityError):
        ScoringPackage(out, "0" * 64)


def test_platt_matches_training_calibrator_for_float32_scores():
    """XGBoost 输出 float32：评分包的 Platt 必须先转 float64，与训练时的校准器逐值一致（曾在 float32 下相差约 1e-8）。"""
    rng = np.random.default_rng(5)
    p32 = rng.uniform(0.001, 0.4, 5000).astype("float32")
    y = (rng.uniform(size=5000) < p32).astype(int)
    pl = PlattCalibrator().fit(p32, y)
    assert np.max(np.abs(platt_transform(p32, pl.slope, pl.intercept) - pl.predict(p32))) < 1e-15
