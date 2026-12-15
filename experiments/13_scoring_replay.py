"""阶段 13（P2）：离线评分包与端到端评分回放。

1. 用与 03 相同的代码在 Train 上重拟合评分卡 V1，逐值核对 03 的预测与分数（不一致即中止）；读取 04 落盘的冠军模型与编码器，
   核对 OOT 预测；用与 06 相同的方式在 Valid 上拟合 Platt，核对 06 的 OOT 校准后平均概率。
2. 导出评分包（data/processed/scoring_package，不入库）：评分卡分箱与系数、冠军模型、编码器、Platt 参数、冻结阈值与内容哈希。
3. 只从评分包目录重新加载，在 OOT 全部申请上重放冻结阈值决策，核对 06 的批准数；在固定样本上比较
   训练流水线预测 / 批量打分 / 逐行单独打分（字典输入），并检查打乱批次顺序、未见类别与缺失值、缺列与类型错误。
4. 演示批次内百分位秩平均（V4_rank_avg）依赖批次构成：同一批申请放进不同批次，秩平均与配额决策会变，评分包的逐行打分不变。
产物只含聚合结果（无客户级数据）：artifacts/scoring_replay.json。
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.data.dataset import assert_fresh, load_model_data
from src.models.calibration import PlattCalibrator
from src.models.gbdt_trainer import CategoryEncoder, load_fitted, rank_average
from src.models.scorecard_lr import ScorecardModel, scale_params
from src.scoring.package import PackageIntegrityError, ScoringPackage, export_package, scorecard_to_dict, sha16
from src.utils.config import ROOT, context_from_cli
from src.utils.reproducibility import load_json, track_stage

OUT_COLS = ("v1_pd", "v1_points", "champion_pd_raw", "champion_pd_platt")


def _py(v: Any) -> Any:
    """模拟一条 JSON 请求：空值为 None，numpy 标量转 Python 标量，类别取字符串。"""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def _maxdiff(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    return {c: float(np.max(np.abs(a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float)))) for c in OUT_COLS if c in a and c in b}


def _agree(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, int]:
    return {c: int((a[c].to_numpy() != b[c].to_numpy()).sum()) for c in ("v1_approve", "champion_approve") if c in a and c in b}


def main() -> None:
    ctx = context_from_cli("13 scoring replay")
    with track_stage("13_scoring_replay", ctx.run_meta):
        cfg, rc, seed = ctx.cfg, ctx.cfg["scoring_replay"], ctx.cfg["seed"]
        tol = float(rc["tolerance"])
        art, mdir = ctx.artifacts, ctx.processed / "models"
        for f in ("scorecard_metrics.json", "gbdt_metrics.json", "policy_summary.json", "policy_thresholds.json"):
            assert_fresh(art / f, ctx.processed / "features.parquet")
        d = load_model_data(ctx)
        df, idc = d.df, ctx.schema["id"]
        ps, pg = pd.read_parquet(ctx.processed / "preds_scorecard.parquet"), pd.read_parquet(ctx.processed / "preds_gbdt.parquet")
        if not (np.array_equal(ps["id"].to_numpy(), df[idc].to_numpy()) and np.array_equal(pg["id"].to_numpy(), df[idc].to_numpy())):
            raise ValueError("预测文件与特征表的申请顺序不一致")
        s4, po, thr = load_json(art / "gbdt_metrics.json"), load_json(art / "policy_summary.json"), load_json(art / "policy_thresholds.json")
        champ = s4["champion"]
        checks: dict[str, Any] = {}

        # 1. 重拟合 / 读取训练对象并逐值核对
        t0 = time.perf_counter()
        tr = d.part("train")
        sc = ScorecardModel(cfg, seed).fit(tr, tr["y"], d.full)
        p1, s1 = sc.predict_proba(df), sc.score(df)
        checks["V1_refit_max_abs_diff_pd"] = float(np.max(np.abs(p1 - ps["V1"].to_numpy())))
        checks["V1_refit_max_abs_diff_points"] = float(np.max(np.abs(s1 - ps["V1_score"].to_numpy())))
        if checks["V1_refit_max_abs_diff_pd"] > 1e-12 or checks["V1_refit_max_abs_diff_points"] > 1e-9:
            raise ValueError(f"评分卡重拟合与 03 阶段不一致：{checks}")
        refit_seconds = time.perf_counter() - t0
        fit = load_fitted(mdir, champ)
        enc = CategoryEncoder.from_json(mdir / "category_encoder.json")
        o = d.mask("oot")
        p_ch = fit.predict(enc.transform(df[o], fit.features))
        checks["champion_saved_model_max_abs_diff_oot"] = float(np.max(np.abs(p_ch - pg[champ].to_numpy()[o])))
        if checks["champion_saved_model_max_abs_diff_oot"] > tol:
            raise ValueError(f"落盘冠军模型与 04 阶段预测不一致：{checks}")
        va = d.mask("valid")
        platt = PlattCalibrator().fit(pg[champ].to_numpy()[va], df["y"].to_numpy()[va])
        ref_platt = next(r for r in po["calibration"]["metrics"] if r["model"] == "gbdt" and r["calibrator"] == "platt")["oot_mean_pred"]
        checks["platt_oot_mean_diff_vs_06"] = float(abs(platt.predict(pg[champ].to_numpy()[o]).mean() - ref_platt))
        if checks["platt_oot_mean_diff_vs_06"] > 1e-12:
            raise ValueError(f"Platt 与 06 阶段不一致：{checks}")

        # 2. 导出评分包
        types = {c: ("numeric" if pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype) else "categorical")
                 for c in d.full + d.groups["depth2"]}
        rules = yaml.safe_load((ROOT / "configs" / "feature_availability.yaml").read_text(encoding="utf-8"))
        prov = {"availability_level": rules.get("level"), "seed": seed, "mode": ctx.mode, "data_source": ctx.data_source,
                "sha256_16": {k: sha16(p) for k, p in {"config.yaml": ROOT / "configs" / "config.yaml",
                                                         "feature_availability.yaml": ROOT / "configs" / "feature_availability.yaml",
                                                         "feature_groups.json": ctx.processed / "feature_groups.json",
                                                         "policy_thresholds.json": art / "policy_thresholds.json",
                                                         "gbdt_metrics.json": art / "gbdt_metrics.json",
                                                         "scorecard_metrics.json": art / "scorecard_metrics.json"}.items()}}
        th = {k: thr.get(k) for k in ("base_cut", "challenger_cut", "rate", "target_bad_rate", "fit_split", "fit_weeks", "score_scale", "tie_policy", "models")}
        a_b = scale_params(cfg["scorecard"]["base_score"], cfg["scorecard"]["base_odds"], cfg["scorecard"]["pdo"])
        pkg_dir = ctx.processed / "scoring_package"
        man, delivery_sha = export_package(pkg_dir, scorecard=scorecard_to_dict(sc, a_b), champion_key=champ, model_dir=mdir,
                                           platt=(platt.slope, platt.intercept), thresholds=th, input_schema=types, provenance=prov)

        # 完整性：篡改任一模型文件、阈值、校准或清单版本后，加载必须在解析前被拒绝
        def _edit_json(path: Path, fn) -> None:
            d = json.loads(path.read_text(encoding="utf-8"))
            fn(d)
            path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        probes = {"scorecard_intercept_plus_0.1": lambda r: _edit_json(r / "scorecard.json", lambda d: d.update(intercept=d["intercept"] + 0.1)),
                  "threshold_changed": lambda r: _edit_json(r / "delivery.json", lambda d: d["thresholds"].update(rate=0.81)),
                  "calibration_changed": lambda r: _edit_json(r / "delivery.json", lambda d: d["calibration"].update(slope=d["calibration"]["slope"] + 0.01)),
                  "encoder_changed": lambda r: _edit_json(r / "category_encoder.json", lambda d: d.update(max_levels=d["max_levels"] + 1)),
                  "model_file_changed": lambda r: (r / man["champion"]["file"]).write_bytes((r / man["champion"]["file"]).read_bytes() + b"\n"),
                  "model_meta_changed": lambda r: _edit_json(r / f"{champ}.meta.json", lambda d: d.update(best_iter=d["best_iter"] - 1)),
                  "manifest_version_changed": lambda r: _edit_json(r / "manifest.json", lambda d: d.update(package_version=1))}
        tamper = {}
        tmpd = ctx.processed / "scoring_package_tamper_check"
        for name, fn in probes.items():
            shutil.rmtree(tmpd, ignore_errors=True)
            shutil.copytree(pkg_dir, tmpd)
            fn(tmpd)
            try:
                ScoringPackage(tmpd, delivery_sha)
                tamper[name] = False
            except PackageIntegrityError:
                tamper[name] = True
        shutil.rmtree(tmpd, ignore_errors=True)
        try:
            ScoringPackage(pkg_dir, "0" * 64)
            tamper["wrong_expected_digest"] = False
        except PackageIntegrityError:
            tamper["wrong_expected_digest"] = True
        if not all(tamper.values()):
            raise ValueError(f"评分包完整性校验未拦截篡改：{tamper}")

        # 3. 只从评分包目录加载并回放（按登记的交付清单摘要校验后才解析）
        pkg = ScoringPackage(pkg_dir, delivery_sha)
        need = man["input"]["features"]
        t0 = time.perf_counter()
        full_oot = pkg.score(df.loc[o, need])
        oot_seconds = time.perf_counter() - t0
        fz = po.get("frozen_threshold") or {}
        decision = {"n_oot": int(o.sum())}
        if fz.get("status") == "ok" and "v1_approve" in full_oot:
            for k, col in (("lr", "v1_approve"), ("gbdt", "champion_approve")):
                decision[f"{k}_approved_package"] = int(full_oot[col].sum())
                decision[f"{k}_approved_06"] = int(fz["oot_overall"][k]["approved"])
            decision["equal"] = all(decision[f"{k}_approved_package"] == decision[f"{k}_approved_06"] for k in ("lr", "gbdt"))
            if not decision["equal"]:
                raise ValueError(f"评分包冻结阈值决策与 06 阶段不一致：{decision}")
        ref_full = pd.DataFrame({"v1_pd": ps["V1"].to_numpy()[o], "v1_points": ps["V1_score"].to_numpy()[o],
                                 "champion_pd_raw": pg[champ].to_numpy()[o], "champion_pd_platt": platt.predict(pg[champ].to_numpy()[o])},
                                index=full_oot.index)
        decision["max_abs_diff_vs_pipeline"] = _maxdiff(full_oot, ref_full)

        # 固定样本：OOT 内按周等量抽样
        oot = df.loc[o]
        k = int(np.ceil(rc["sample_rows"][ctx.mode] / oot["week"].nunique()))
        samp = pd.concat([g.sample(min(len(g), k), random_state=seed) for _, g in oot.groupby("week", sort=True)]).head(rc["sample_rows"][ctx.mode])
        pos = df.index.get_indexer(samp.index)
        ref = pd.DataFrame({"v1_pd": ps["V1"].to_numpy()[pos], "v1_points": ps["V1_score"].to_numpy()[pos],
                            "champion_pd_raw": pg[champ].to_numpy()[pos], "champion_pd_platt": platt.predict(pg[champ].to_numpy()[pos])},
                           index=samp.index)
        if "v1_approve" in full_oot:
            ref["v1_approve"], ref["champion_approve"] = ref["v1_pd"] <= th["base_cut"], ref["champion_pd_raw"] <= th["challenger_cut"]
        t0 = time.perf_counter()
        batch = pkg.score(samp[need])
        batch_seconds = time.perf_counter() - t0
        n1 = int(rc["single_rows"][ctx.mode])
        t0 = time.perf_counter()
        single = pd.concat([pkg.score(pd.DataFrame([{f: _py(r[f]) for f in need}], index=[i])) for i, r in samp.head(n1).iterrows()])
        single_seconds = time.perf_counter() - t0
        shuf = pkg.score(samp[need].sample(frac=1.0, random_state=seed + 1)).loc[samp.index]
        replay = {"sample_rows": len(samp), "weeks": int(samp["week"].nunique()), "single_rows": len(single),
                  "batch_vs_pipeline": {"max_abs_diff": _maxdiff(batch, ref), "decision_disagreements": _agree(batch, ref)},
                  "single_vs_batch": {"max_abs_diff": _maxdiff(single, batch.loc[single.index]), "decision_disagreements": _agree(single, batch.loc[single.index])},
                  "shuffled_vs_batch": {"max_abs_diff": _maxdiff(shuf, batch), "decision_disagreements": _agree(shuf, batch)},
                  "batch_rows_per_second": len(samp) / batch_seconds, "single_row_ms": 1000 * single_seconds / max(len(single), 1),
                  "full_oot_seconds": oot_seconds}
        worst = max(v for blk in ("batch_vs_pipeline", "single_vs_batch", "shuffled_vs_batch") for v in replay[blk]["max_abs_diff"].values())
        flips = sum(v for blk in ("batch_vs_pipeline", "single_vs_batch", "shuffled_vs_batch") for v in replay[blk]["decision_disagreements"].values())
        if worst > tol or flips:
            raise ValueError(f"评分回放不一致：最大差 {worst}，决策不一致 {flips}")

        # 边界样本：未见类别、部分数值缺失 —— 评分包 vs 训练对象
        rng = np.random.default_rng(seed)
        pert = samp.head(int(rc["perturbed_rows"]))[need].copy()
        cats = [f for f in need if types[f] == "categorical"]
        nums = [f for f in need if types[f] == "numeric"]
        for f in cats:
            pert[f] = pert[f].astype(object)
            pert.loc[pert.index[: len(pert) // 2], f] = "__UNSEEN_LEVEL__"
        mask = rng.uniform(size=(len(pert), len(nums))) < 0.3
        pert[nums] = pert[nums].mask(mask)
        pp_ = pkg.score(pert)
        p_ref = pd.DataFrame({"v1_pd": sc.predict_proba(pert), "v1_points": sc.score(pert),
                              "champion_pd_raw": fit.predict(enc.transform(pert, fit.features))}, index=pert.index)
        p_ref["champion_pd_platt"] = platt.predict(p_ref["champion_pd_raw"].to_numpy())
        robust = {"rows": len(pert), "categorical_features_set_unseen": len(cats), "numeric_cells_set_missing": int(mask.sum()),
                  "max_abs_diff_vs_training_objects": _maxdiff(pp_, p_ref)}
        try:
            pkg.score(samp[need].drop(columns=[nums[0]]).head(3))
            robust["missing_column_raises"] = False
        except KeyError:
            robust["missing_column_raises"] = True
        bad = samp[need].head(3).astype({nums[0]: object})
        bad.loc[bad.index[0], nums[0]] = "not-a-number"
        try:
            pkg.score(bad)
            robust["non_numeric_value_raises"] = False
        except (ValueError, TypeError):
            robust["non_numeric_value_raises"] = True
        if max(robust["max_abs_diff_vs_training_objects"].values()) > tol or not (robust["missing_column_raises"] and robust["non_numeric_value_raises"]):
            raise ValueError(f"边界样本检查不通过：{robust}")

        # 4. 批次内百分位秩平均依赖批次构成
        ra: dict[str, Any] = {}
        members = [c for c in (champ, "V4_xgb", "V4_cat") if c in pg]
        if len(members) == 3:
            half = samp.index[: len(samp) // 2]
            others = oot.drop(index=samp.index).sample(len(samp) - len(half), random_state=seed + 2).index
            def ravg(ix: pd.Index) -> pd.Series:
                p = df.index.get_indexer(ix)
                return pd.Series(rank_average([pg[m].to_numpy()[p] for m in members]), index=ix)
            r1, r2 = ravg(samp.index), ravg(half.append(others))
            q = float(rc["rank_avg_quota"])
            a1, a2 = r1 <= r1.quantile(q), r2 <= r2.quantile(q)                              # 秩平均越高风险越高，批准低风险的 q
            pk2 = pkg.score(df.loc[half.append(others), need])
            ra = {"members": members, "quota": q, "shared_rows": len(half), "batch_rows": len(samp),
                  "rank_avg_max_abs_diff_shared": float((r1.loc[half] - r2.loc[half]).abs().max()),
                  "quota_decision_flips_shared": int((a1.loc[half] != a2.loc[half]).sum()),
                  "package_max_abs_diff_shared": _maxdiff(batch.loc[half], pk2.loc[half])}

        files = {p.name: {"bytes": p.stat().st_size, "sha256_16": sha16(p)} for p in sorted(pkg_dir.iterdir())}
        ctx.save({"package": {"version": man["package_version"], "dir": str(pkg_dir.relative_to(ROOT)), "files": files,
                              "n_input_features": len(need), "n_numeric": len(nums), "n_categorical": len(cats),
                              "scorecard_features": man["scorecard"]["n_features"], "champion": man["champion"],
                              "calibration": man["calibration"], "thresholds": man["thresholds"], "provenance": prov,
                              "input_boundary": man["input"]["note"]},
                  "integrity": {"delivery_sha256": delivery_sha, "files_sha256_16": {k: v[:16] for k, v in man["files_sha256"].items()},
                                "tamper_rejected": tamper},
                  "checks": checks | {"V1_refit_seconds": refit_seconds}, "decision_replay_full_oot": decision, "replay": replay,
                  "robustness": robust, "rank_average_batch_dependence": ra,
                  "notes": ["评分包只含训练流水线已拟合的对象，导出前逐值核对 03 / 04 / 06 的结果",
                            "评分包输入为特征表的一行（DuckDB 特征层之后），不重放原始多表 SQL",
                            "批次内百分位秩平均依赖批次构成，只适合作批次排序对照，不放进逐行评分包",
                            "评分包与模型文件只保存在本地 data/processed，不入库"]}, "scoring_replay.json")
        print("checks", {k: (f"{v:.1e}" if isinstance(v, float) else v) for k, v in checks.items()})
        print("decision replay", decision)
        print("replay worst diff", worst, "single-row ms", round(replay["single_row_ms"], 1), "rank-avg", ra.get("rank_avg_max_abs_diff_shared"),
              "flips", ra.get("quota_decision_flips_shared"))


if __name__ == "__main__":
    main()
