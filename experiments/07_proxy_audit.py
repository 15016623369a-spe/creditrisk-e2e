"""阶段7（合规扩展）：性别代理变量检测。

用 Tier 1 合规特征集合（已剔除性别/婚姻/家庭状况）训练一个“预测性别”的审计模型，量化特征集合与冠军模型分中残留的性别信息，
并逐特征给出单变量预测力与审计模型 SHAP，和冠军风险模型的 SHAP 交叉比对，定位“既是强代理、又对风险模型重要”的复核优先项。

性别标签只在本审计中从原始 person_1 事后读取；审计模型不落盘、不参与任何风控模型或决策。
时间协议同主流程：Train 拟合（含分箱/编码）、Valid 早停、OOT 评估。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.dataset import assert_fresh, load_model_data
from src.data.leakage_guard import protected_features
from src.data.loader import load_audit_group
from src.metrics.risk_metrics import compute_auc, univariate_proxy_auc
from src.models.explain import tree_contributions
from src.models.gbdt_trainer import CategoryEncoder, train_lgb
from src.utils.config import context_from_cli
from src.utils.plotting import plot_hbar
from src.utils.reproducibility import load_json, track_stage


def _income_table(t: np.ndarray, sx: np.ndarray, yy: np.ndarray, m0: np.ndarray) -> list[dict]:
    known = np.array([isinstance(v, str) for v in sx])
    rows = []
    for v in pd.Series(t[m0]).value_counts().index:
        m = m0 & (t == v)
        rows.append({"income_type": v, "n": int(m.sum()), "share": float(m.sum() / m0.sum()),
                     "female_share": float((sx[m & known] == "F").mean()) if (m & known).any() else None,
                     "bad_rate": float(yy[m].mean())})
    return rows


def income_type_audit(raw_income: np.ndarray, model_income: pd.Series, sex: np.ndarray, y: pd.Series, split: pd.Series,
                      cfg: dict) -> dict:
    """收入类型审计（只用 Train 描述统计，不建模）：归并前（原始 person_1）与归并后（入模特征）的各收入类型样本数、占比、
    女性占比与违约率；残障枚举值在全样本中的数量；归并后入模特征中残留的被归并取值（应为空）。"""
    cp = cfg["compliance"]
    rule = next(r for r in cp["enum_value_remediation"] if r["column"] == "incometype_1044T")
    pre = rule["merge_values_prefix"]
    as_t = lambda a: pd.Series(a, dtype=object).where(pd.notna(pd.Series(a, dtype=object)), "__MISSING__").astype(str).to_numpy()  # noqa: E731
    raw_t, mod_t = as_t(raw_income), as_t(model_income.to_numpy(dtype=object))
    sx, yy, sp = np.asarray(sex, dtype=object), y.to_numpy(), split.to_numpy()
    tr = sp == "train"
    known = np.array([isinstance(v, str) for v in sx])
    hc = np.char.startswith(raw_t.astype(str), pre)
    raw_rows, mod_rows = _income_table(raw_t, sx, yy, tr), _income_table(mod_t, sx, yy, tr)
    get = lambda rows, k: next((r for r in rows if r["income_type"] == k), None)  # noqa: E731
    return {"feature": cp["income_type_audit_feature"], "split": "train", "rule": rule,
            "by_income_type_before": raw_rows, "by_income_type_after": mod_rows,
            "merge_into_before": get(raw_rows, rule["merge_into"]), "merge_into_after": get(mod_rows, rule["merge_into"]),
            "train_female_share": float((sx[tr & known] == "F").mean()), "train_bad_rate": float(yy[tr].mean()),
            "disability_values": sorted(set(raw_t[hc])),
            "disability_train": {"n": int((hc & tr).sum()), "share": float((hc & tr).sum() / tr.sum()),
                                 "bad_rate": float(yy[hc & tr].mean()) if (hc & tr).any() else None},
            "disability_all": {"n": int(hc.sum()), "share": float(hc.sum() / len(raw_t)),
                               "by_split": {s: int((hc & (sp == s)).sum()) for s in ("train", "valid", "oot")}},
            "residual_in_model_feature": sorted({v for v in set(mod_t) if v.startswith(pre)})}


def main() -> None:
    ctx = context_from_cli("07 proxy audit")
    cfg, cp = ctx.cfg, ctx.cfg["compliance"]
    if ctx.dataset != "home_credit_2024":
        print("07 仅适用于 home_credit_2024，跳过")
        return
    with track_stage("07_proxy_audit", ctx.run_meta):
        d = load_model_data(ctx)                                             # 内含合规硬拦截：特征中不可能有性别列
        for f in ("gbdt_metrics.json", "shap_importance.csv"):
            assert_fresh(ctx.artifacts / f, ctx.processed / "features.parquet")
        assert_fresh(ctx.processed / "preds_gbdt.parquet", ctx.processed / "features.parquet")
        s4 = load_json(ctx.artifacts / "gbdt_metrics.json")
        champ = s4["champion"]
        feats = d.full + (d.groups["depth2"] if s4["depth2_decision"]["used"] else [])
        ids = d.df[ctx.schema["id"]]
        sex = load_audit_group(ctx, ids)
        known = np.array([isinstance(v, str) for v in sex])
        z = pd.Series((sex == "M").astype(int), index=d.df.index)          # 1 = 男（M），0 = 女（F）
        tr, va, oo = (d.mask(s) & known for s in ("train", "valid", "oot"))

        # 1) 审计模型：合规特征整体能在多大程度上还原性别
        enc = CategoryEncoder(cfg["gbdt"]["max_cat_levels"]).fit(d.df[tr], feats)
        x = enc.transform(d.df, feats)
        f = train_lgb(x[tr], z[tr], x[va], z[va], enc.cats, cfg, ctx.mcfg["num_boost_round"], name="sex_proxy_audit_lgb")
        p = f.predict(x)
        model = {"train_auc": compute_auc(z[tr], p[tr]), "valid_auc": compute_auc(z[va], p[va]), "oot_auc": compute_auc(z[oo], p[oo]),
                 "best_iter": f.best_iter, "n_features": len(feats), "seconds": f.seconds}
        rng = np.random.default_rng(cfg["seed"])
        ix = rng.choice(np.flatnonzero(oo), min(ctx.mcfg["shap_rows"], int(oo.sum())), replace=False)
        sv, _ = tree_contributions(f, x.iloc[ix])
        sex_shap = pd.Series(np.abs(sv).mean(axis=0), index=f.features)

        # 2) 冠军风险模型的分数本身区分性别的程度
        pr = pd.read_parquet(ctx.processed / "preds_gbdt.parquet")[["id", champ]].set_index("id").reindex(ids)[champ].to_numpy()
        score_auc = compute_auc(z[oo], pr[oo])

        # 3) 逐特征：单变量预测力（Train 定箱，OOT 评估）+ 审计模型 SHAP + 冠军风险模型 SHAP
        risk = pd.read_csv(ctx.artifacts / "shap_importance.csv").set_index("feature")["mean_abs_shap"]
        grp = {c: g for g, cs in d.groups.items() for c in cs}
        zo = z[oo].reset_index(drop=True)
        rows = [{"feature": c, "group": grp.get(c, "-"),
                 "univariate_sex_auc": univariate_proxy_auc(d.df.loc[tr, c], z[tr], d.df.loc[oo, c].reset_index(drop=True), zo,
                                                            rare=cfg["binning"]["rare_level"]),
                 "sex_model_shap": float(sex_shap[c]), "risk_model_shap": float(risk.get(c, np.nan)), "in_champion": c in risk.index}
                for c in feats]
        tab = pd.DataFrame(rows)
        tab["sex_shap_rank"] = tab["sex_model_shap"].rank(ascending=False, method="first").astype(int)
        tab["risk_shap_rank"] = tab["risk_model_shap"].rank(ascending=False, method="first")
        tab = tab.sort_values("sex_shap_rank").reset_index(drop=True)
        tab.to_csv(ctx.artifacts / "proxy_audit_features.csv", index=False)
        top = tab.head(15)
        plot_hbar(top["feature"].tolist(), top["sex_model_shap"].tolist(), ctx.artifacts / "proxy_sex_shap_top15.png",
                  "Top 15 sex proxies (audit model, OOT)", "mean |SHAP| (log-odds)")

        k, flag = cp["proxy_top_k"], cp["proxy_auc_flag"]
        strong = tab[tab["univariate_sex_auc"] >= flag].sort_values("univariate_sex_auc", ascending=False)
        both = tab[(tab["sex_shap_rank"] <= k) & (tab["risk_shap_rank"] <= k)].sort_values("sex_shap_rank")
        review = {}
        for raw, why in cp["protected_attributes_review"].items():
            fs = protected_features(feats, [raw])
            sub = tab[tab["feature"].isin(fs)]
            review[raw] = {"reason": why, "features_in_candidate_set": fs,
                           "max_univariate_sex_auc": float(sub["univariate_sex_auc"].max()) if len(sub) else None,
                           "best_sex_shap_rank": int(sub["sex_shap_rank"].min()) if len(sub) else None,
                           "in_champion": sorted(sub.loc[sub["in_champion"], "feature"])}
        cols = ["feature", "group", "univariate_sex_auc", "sex_model_shap", "sex_shap_rank", "risk_model_shap", "risk_shap_rank", "in_champion"]
        ctx.save({
            "label": f"{cp['fairness_audit_column']}（1 = M，0 = F），person_1 申请人行，仅用于本审计",
            "n": {s: int(m.sum()) for s, m in (("train", tr), ("valid", va), ("oot", oo))}, "n_label_missing": int((~known).sum()),
            "oot_male_share": float(z[oo].mean()),
            "candidate_features": len(feats), "champion": champ,
            "sex_audit_model": model, "champion_score_sex_auc": score_auc,
            "proxy_auc_flag": flag, "top_k": k,
            "n_strong_univariate": int(len(strong)),
            "strong_univariate": strong[cols].to_dict("records"),
            "top_by_sex_shap": tab.head(15)[cols].to_dict("records"),
            "proxy_and_risk_topk": both[cols].to_dict("records"),
            "review_columns": review,
            "income_type_audit": income_type_audit(load_audit_group(ctx, ids, cp["enum_value_remediation"][0]["column"]),
                                                   d.df[cp["income_type_audit_feature"]], sex, d.df["y"], d.df["split"], cfg),
            "note": "审计模型不落盘、不参与风控模型；单变量 AUC 的分箱与映射只在 Train 上拟合，OOT 评估。",
        }, "proxy_audit.json")
    print("sex audit model", {k2: round(v, 4) for k2, v in model.items() if k2.endswith("auc")}, "| champion score sex AUC", round(score_auc, 4),
          "| strong proxies", len(strong), "| proxy & risk top", len(both))


if __name__ == "__main__":
    main()
