"""由 artifacts/*.json 生成复盘报告：报告中所有数字均从产物读取，不手写。

--full（默认）：reports/risk_modeling_report.md，拒绝合成数据或非全量产物。
--smoke / --dev：artifacts/<mode>/report_preview.md，带醒目横幅，仅用于验证模板。
"""
from __future__ import annotations

import argparse
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.dataset import assert_fresh
from src.metrics.risk_metrics import slope_standard_error
from src.models.scorecard_lr import scale_params
from src.utils.config import ROOT, load_config
from src.utils.reproducibility import load_json

FILES = ["data_audit", "feature_audit", "scorecard_metrics", "gbdt_metrics", "ablation_summary", "policy_summary"]
SUPPLEMENT = "report_supplement.json"     # scripts/derive_report_supplement.py 由已落盘产物派生（不训练模型）


def f4(x: Any) -> str:
    return "-" if x is None else f"{x:.4f}"


def sg(x: Any) -> str:
    return "-" if x is None else f"{x:+.4f}"


def pct(x: Any, d: int = 2) -> str:
    return "-" if x is None else f"{x * 100:.{d}f}%"


def pp(x: Any) -> str:
    return "-" if x is None else f"{x * 100:+.2f}pp"


def table(head: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def arm_rows(name: str, block: dict[str, Any]) -> list[list[Any]]:
    w, r, dl = block["wrong"]["oot"], block["right"]["oot"], block["inflation"]["oot"]
    return [[name, k, f4(w[k]), f4(r[k]), sg(dl[k])] for k in ("auc", "ks", "stability", "slope_a", "psi_vs_train")]


def arm_note(note: str) -> str:
    """消融 A 的 note 以“错误做法：”开头；去掉前缀与句末标点，句内分号改逗号，便于两条拼成一句并标明所属实验。"""
    return re.sub(r"^错误做法[：:]\s*", "", note).rstrip("。；; ").replace("；", "，")


def shap_model(shap_csv: pd.DataFrame, ld: dict[str, Any], s4: dict[str, Any]) -> str:
    """SHAP 对应的模型：优先用 gbdt_metrics.json 记录的模型名（并核对特征数）；旧产物未记录时按特征数唯一匹配，
    匹配不唯一即拒绝生成，避免把一个模型的 SHAP 安到另一个模型名下。"""
    declared = (s4.get("shap") or {}).get("model")
    if declared:
        if ld[declared]["n_input_features"] != len(shap_csv):
            raise SystemExit(f"shap_importance.csv 特征数 {len(shap_csv)} 与 {declared} 不一致")
        return declared
    cands = [k for k in ("V2", "V3", "V4_xgb", "V4_cat") if k in ld and ld[k]["n_input_features"] == len(shap_csv)]
    if len(cands) != 1:
        raise SystemExit(f"无法确定 shap_importance.csv 对应的模型（特征数 {len(shap_csv)}，候选 {cands}）")
    return cands[0]


def check_rendered(md: str, cfg: dict[str, Any]) -> None:
    """渲染后自检：代码片段之外不得残留 {...} 占位符或配置项变量名。"""
    body = re.sub(r"`[^`]*`", "", md)
    keys: set[str] = set()

    def walk(d: Any, parent: str = "") -> None:
        if isinstance(d, dict):
            for k, v in d.items():
                if parent not in ("future_date_whitelist", "iv_review_whitelist", "protected_attributes_review") and "_" in str(k):
                    keys.add(str(k))
                walk(v, str(k))
    walk(cfg)
    left = sorted(set(re.findall(r"\{[^{}\n]*\}", body)) | {k for k in keys if re.search(rf"(?<![\w]){re.escape(k)}(?![\w])", body)})
    if left:
        raise SystemExit(f"报告中残留未渲染的占位符/变量名：{left}")


GROUP_NAME = {"F": "女（F）", "M": "男（M）"}
TIER_NAME = {"tier0": "Tier 0 原版", "tier1": "Tier 1 主流程", "tier2": "Tier 2 严格"}


def section_e(E: dict[str, Any], sup: dict[str, Any]) -> list[str]:
    """对照 E：受保护属性合规与公平性治理（三档）。数值全部来自 ablation_summary.json。"""
    L = ["### E. 受保护属性合规与公平性治理", ""]
    if "skipped" in E:
        return L + [f"未执行：{E['skipped']}。", ""]
    fr = E["fairness"]
    L += [f"- **Tier 1（主流程）** 在 02 阶段、构建业务特征与初筛之前剔除 {len(E['tier1_features_dropped'])} 个性别/婚姻/家庭状况相关特征："
          + "、".join(f"`{f}`" for f in E["tier1_features_dropped"]) + "；`leakage_guard` 在训练前对其做硬拦截。",
          f"- **Tier 2（严格合规消融）** 在 Tier 1 基础上再剔除 {len(E['tier2_age_features_dropped'])} 个出生日期/年龄类特征："
          + "、".join(f"`{f}`" for f in E["tier2_age_features_dropped"]) + f"。{E['note']}",
          f"- Tier 1 冠军为 {E['tier1_champion']}；三档统一比较 " + "、".join(f"{k}（{v}）" for k, v in E["models"].items()) + "。", "",
          table(["档位", "模型", "入模特征数", "OOT AUC", "OOT KS", "OOT Gini Stability", "OOT 斜率", "模型分 PSI"],
                [[TIER_NAME[t], k, v["n_features"], f4(v["oot_auc"]), f4(v["oot_ks"]), f4(v["oot_stability"]), sg(v["oot_slope_a"]),
                  f4(v["oot_psi_vs_train"])] for t, b in E["tiers"].items() for k, v in b["models"].items()]), ""]
    groups = list(fr["oot_base_by_group"])
    L += [f"**公平性审计**：OOT 固定通过率 {pct(fr['approval_rate'], 0)}，按 `{fr['audit_column']}`（{fr['source']}）分组。"
          "Disparate Impact Ratio（DIR）= 低通过率组通过率 / 高通过率组通过率，"
          f"四五规则参考线 {fr['di_reference']}。OOT 实际违约率："
          + "、".join(f"{GROUP_NAME.get(g, g)} {pct(v['bad_rate'])}（{v['n']:,} 人）" for g, v in fr["oot_base_by_group"].items()) + "。", "",
          table(["档位", "模型", *[f"{GROUP_NAME.get(g, g)} 通过率" for g in groups], "通过率差（pp）", "DIR",
                 *[f"{GROUP_NAME.get(g, g)} 通过客群坏账率" for g in groups]],
                [[TIER_NAME[t], k, *[pct(r["groups"][g]["approval_rate"]) for g in groups], f"{r['gap_pp']:.2f}", f"{r['disparate_impact_ratio']:.4f}",
                  *[pct(r["groups"][g]["approved_bad_rate"]) for g in groups]]
                 for key, r in fr["results"].items() for t, k in [key.split("/")]]), ""]
    cf = sup.get("champion_fairness") or {}
    if "tier1" in cf:
        L += [f"**生产冠军模型的公平性**（`report_supplement.json`，由已落盘预测计算，未重训）：Tier 0 冠军 {cf['tier0']['champion']}"
              f"（{cf['tier0']['model']}）DIR {cf['tier0']['disparate_impact_ratio']:.4f}、通过率差 {cf['tier0']['gap_pp']:.2f}pp；"
              f"Tier 1 冠军 {cf['tier1']['champion']}（{cf['tier1']['model']}）DIR {cf['tier1']['disparate_impact_ratio']:.4f}、"
              f"通过率差 {cf['tier1']['gap_pp']:.2f}pp（低通过率组："
              + ("均为 " + GROUP_NAME.get(cf['tier1']['low_group'], cf['tier1']['low_group']) if cf['tier0']['low_group'] == cf['tier1']['low_group']
                 else f"Tier 0 {GROUP_NAME.get(cf['tier0']['low_group'], cf['tier0']['low_group'])}、Tier 1 {GROUP_NAME.get(cf['tier1']['low_group'], cf['tier1']['low_group'])}")
              + "）。", ""]
    t0, t1, t2 = (E["tiers"][t]["models"] for t in ("tier0", "tier1", "tier2"))
    di = {key: r["disparate_impact_ratio"] for key, r in fr["results"].items()}
    lines = []
    for k in E["models"]:
        lines.append(f"{k}：OOT AUC {f4(t0[k]['oot_auc'])} → {f4(t1[k]['oot_auc'])} → {f4(t2[k]['oot_auc'])}"
                     f"（Tier 0→1 {sg(t1[k]['oot_auc'] - t0[k]['oot_auc'])}，Tier 1→2 {sg(t2[k]['oot_auc'] - t1[k]['oot_auc'])}），"
                     f"DIR {di[f'tier0/{k}']:.4f} → {di[f'tier1/{k}']:.4f} → {di[f'tier2/{k}']:.4f}")
    chk = (sup.get("scorecard_protected_check") or {}).get("V1")
    same_v1 = all(abs(E["tiers"][t]["models"]["V1"][m] - t1["V1"][m]) < 1e-12 for t in ("tier0", "tier2") for m in ("oot_auc", "oot_ks"))
    if chk and same_v1 and not chk["protected_in_features"] and not chk["age_in_features"]:
        lines.append(f"V1 三档完全相同，因为其 {chk['n_final']} 个入模变量本就不含性别/婚姻/家庭状况或年龄类特征，剔除候选后筛选结果不变")
    L += ["- 三档变化：" + "；".join(lines) + "。",
          "- 剔除受保护属性后模型仍可能通过相关变量间接反映性别（代理效应），DIR 是否改善需以上表为准；"
          "`protected_attributes_review` 中的相关/代理变量未剔除，需人工复核。", ""]
    return L


def _rank(v: Any) -> str:
    return "未入模" if v is None or (isinstance(v, float) and v != v) else str(int(v))


SPLIT_NAME = {"train": "Train", "valid": "Valid", "oot": "OOT"}
D1_CAT = {"system_timestamp": "系统/采集时间戳字段", "drift_coverage_switch": "漂移 + Train→Valid 缺失率突变（数据源覆盖切换）",
          "drift_low_importance": "漂移 + 低重要度", "drift_high_importance_kept": "漂移但高重要度（保留）"}


def section_d_schemes(D: dict[str, Any]) -> list[str]:
    """对照 D 升级：基准 / 一刀切 / D1 分级治理 / D2 时间衰减加权的统一对比与 OOT 帕累托权衡。"""
    S = D.get("schemes")
    if not S:
        return []
    d1, d2 = D["d1"], D["d2"]
    L = ["**分级稳定性治理与时间衰减加权**（统一 LightGBM 默认参数；规则只用 Train→Valid，OOT 只做事后评估）：", "",
         f"- D1 CSI × SHAP 分级治理：{d1['rule']}。重要度 = {d1['importance']}，排名后 {pct(d1['low_importance_share'], 0)} 为低重要度。"
         "分类结果：" + "、".join(f"{D1_CAT[k]} {v} 个" for k, v in d1["counts"].items()) + f"，共剔除 {d1['n_dropped']} 个"
         + ("；保留的高重要度漂移特征：" + "、".join(f"`{x}`" for x in d1["kept_high_importance"]) if d1["kept_high_importance"] else "") + "。",
         f"- D2 时间衰减加权：{d2['weight_formula']}；候选 gamma 的 Valid 指标："
         + "；".join(f"{g}：AUC {f4(v['valid_auc'])}、Gini Stability {f4(v['valid_stability'])}" for g, v in d2["candidates"].items())
         + f"，按{d2['selection']}选中 gamma = {d2['selected_gamma']}。", "",
         table(["方案", "特征数", "Valid AUC", "OOT AUC", "OOT KS", "OOT Gini Stability", "OOT 斜率", "OOT 模型分 PSI", "OOT 帕累托前沿"],
               [[v["label"], v["n_features"], f4(v["valid"]["auc"]), f4(v["oot"]["auc"]), f4(v["oot"]["ks"]), f4(v["oot"]["stability"]),
                 sg(v["oot"]["slope_a"]), f4(v["oot"]["psi_vs_train"]), "是" if v["pareto_oot"] else "否"] for v in S.values()]), "",
         "> 帕累托前沿：在 OOT AUC、OOT Gini Stability（越高越好）与 OOT 模型分 PSI（越低越好）三者上未被其他方案全面占优；仅作事后评估，不用于选择方案。"
         " 明细见 `drift_governance_comparison.csv` 与 `drift_d1_quadrant.csv`。", ""]
    return L


def section_profile(SP: dict[str, Any]) -> list[str]:
    """跨周期数据形态（split_profile_audit.json）。"""
    if not SP:
        return []
    sp, cov = SP["splits"], SP["table_coverage"]
    L = ["**跨周期数据形态**（`split_profile_audit.json`；覆盖率 = 该段客户中在副表有至少一条记录的占比）：", "",
         table(["切分", "周次", "样本数", "违约率", "复借客群占比", f"平均 `{SP['amount_column']}`", "中位数", *[f"`{t}` 覆盖率" for t in cov]],
               [[SPLIT_NAME[s], f"{v['weeks'][0]}–{v['weeks'][1]}", f"{v['n']:,}", pct(v["bad_rate"]), pct(v["repeat_borrower_share"], 1),
                 f"{v['credamount_mean']:,.0f}", f"{v['credamount_median']:,.0f}", *[pct(cov[t][s], 1) for t in cov]] for s, v in sp.items()]), "",
         f"冠军 {SP['champion']} 的 SHAP 前 5 特征（单变量 AUC：Train 上定箱、以箱内违约率为分，Train 为样本内）：", "",
         table(["特征", "缺失率 Train / Valid / OOT", "单变量 AUC Train / Valid / OOT"],
               [[f"`{r['feature']}`", " / ".join(pct(r["missing_rate"][s], 1) for s in sp), " / ".join(f4(r["univariate_auc"][s]) for s in sp)]
                for r in SP["champion_top5"]]), ""]
    moved = [(t, v["train"], v["oot"]) for t, v in cov.items() if abs(v["oot"] - v["train"]) >= 0.10]
    if moved:
        L += ["- 覆盖率变化 ≥ 10 个百分点的副表（Train → OOT）：" + "；".join(f"`{t}` {pct(a, 1)} → {pct(b, 1)}" for t, a, b in moved)
              + "。数据源覆盖在时间上切换，是 Train→Valid/OOT 特征漂移的主要来源之一。", ""]
    return L


def remediation_lines(P: dict[str, Any], cfg: dict[str, Any], sup: dict[str, Any]) -> list[str]:
    """收入类型合规审计与残障枚举值归并闭环：发现 → 归并 → 全量重训复核（数值来自 proxy_audit.json 与 report_supplement.json）。"""
    ia = P.get("income_type_audit")
    if not ia:
        return []
    rule = ia["rule"]
    before = {r["income_type"]: r for r in ia["by_income_type_before"]}
    after = {r["income_type"]: r for r in ia["by_income_type_after"]}
    big = [r for r in ia["by_income_type_after"] if r["share"] >= 0.05]          # 主要类别（Train 占比 ≥ 5%）
    hi, lo = max(big, key=lambda r: r["female_share"]), min(big, key=lambda r: r["female_share"])
    dt, da = ia["disability_train"], ia["disability_all"]
    cats = list(dict.fromkeys([*before, *after]))
    cell = lambda r, k, f: f(r[k]) if r and r.get(k) is not None else "-"  # noqa: E731
    L = [f"**收入类型（`{ia['feature']}`）合规审计与残障枚举值归并**（Train 申请人行描述统计；整体女性占比 {pct(ia['train_female_share'], 1)}、"
         f"违约率 {pct(ia['train_bad_rate'])}）：", "",
         table(["收入类型", "归并前样本数", "归并后样本数", "归并前女性占比", "归并后女性占比", "归并前违约率", "归并后违约率"],
               [[f"`{c}`", cell(before.get(c), "n", lambda v: f"{v:,}"), cell(after.get(c), "n", lambda v: f"{v:,}"),
                 cell(before.get(c), "female_share", lambda v: pct(v, 1)), cell(after.get(c), "female_share", lambda v: pct(v, 1)),
                 cell(before.get(c), "bad_rate", pct), cell(after.get(c), "bad_rate", pct)] for c in cats]), "",
         f"- **发现 1（性别代理，同时是合法风险信号，保留）**：主要收入类型间女性占比从 {pct(lo['female_share'], 1)}（`{lo['income_type']}`）"
         f"到 {pct(hi['female_share'], 1)}（`{hi['income_type']}`），违约率从 {pct(min(r['bad_rate'] for r in big))} 到 "
         f"{pct(max(r['bad_rate'] for r in big))}；该特征是性别代理排名第 1 的特征，保留并持续监控性别 DIR。",
         f"- **发现 2（残障状态 → 已归并）**：原始收入类型含残障枚举值 " + "、".join(f"`{v}`" for v in ia["disability_values"])
         + f"，全样本 {da['n']:,} 人（{pct(da['share'])}；Train {dt['n']:,}、Valid {da['by_split']['valid']:,}、OOT {da['by_split']['oot']:,}）。"
         f"已在原始视图层归并至 `{rule['merge_into']}`（状态 `{rule['status']}`），归并后入模特征中残留的残障取值："
         + ("、".join(f"`{v}`" for v in ia["residual_in_model_feature"]) if ia["residual_in_model_feature"] else "无") + "。"]
    mi, ma = ia.get("merge_into_before"), ia.get("merge_into_after")
    if mi and ma:
        L += [f"- `{rule['merge_into']}` 的构成随之改变：Train 样本数 {mi['n']:,} → {ma['n']:,}，女性占比 {pct(mi['female_share'], 1)} → "
              f"{pct(ma['female_share'], 1)}，违约率 {pct(mi['bad_rate'])} → {pct(ma['bad_rate'])}。"]
    re_ = (sup.get("remediation_effect") or {})
    if "after" in re_:
        b0, b1 = re_["before"], re_["after"]
        L += ["", "**归并后全量重训复核**（归并前基准 = 剔除性别/婚姻后、归并前的 Tier 1 全量结果；OOT，80% 通过率下的性别 DIR）：", "",
              table(["对象", "归并前", "归并后", "变化"],
                    [[f"冠军（归并前 {b0['champion']} → 归并后 {b1['champion']}）OOT AUC", f4(b0["champion_oot_auc"]), f4(b1["champion_oot_auc"]),
                      sg(b1["champion_oot_auc"] - b0["champion_oot_auc"])],
                     ["冠军 OOT Gini Stability", f4(b0["champion_oot_stability"]), f4(b1["champion_oot_stability"]),
                      sg(b1["champion_oot_stability"] - b0["champion_oot_stability"])],
                     ["冠军性别 DIR", f4(b0["champion_dir"]), f4(b1["champion_dir"]), sg(b1["champion_dir"] - b0["champion_dir"])],
                     ["冠军性别通过率差（pp）", f"{b0['champion_gap_pp']:.2f}", f"{b1['champion_gap_pp']:.2f}", f"{b1['champion_gap_pp'] - b0['champion_gap_pp']:+.2f}"],
                     ["XGBoost OOT AUC", f4(b0["xgb_oot_auc"]), f4(b1["xgb_oot_auc"]), sg(b1["xgb_oot_auc"] - b0["xgb_oot_auc"])],
                     ["XGBoost OOT Gini Stability", f4(b0["xgb_oot_stability"]), f4(b1["xgb_oot_stability"]),
                      sg(b1["xgb_oot_stability"] - b0["xgb_oot_stability"])],
                     ["XGBoost 性别 DIR", f4(b0["xgb_dir"]), f4(b1["xgb_dir"]), sg(b1["xgb_dir"] - b0["xgb_dir"])]]), "",
              f"- 闭环结论：发现 {pct(da['share'])} 的残障枚举值 → 归并至 `{rule['merge_into']}` → 全量重训复核：冠军 OOT AUC "
              f"{sg(b1['champion_oot_auc'] - b0['champion_oot_auc'])}、Gini Stability {sg(b1['champion_oot_stability'] - b0['champion_oot_stability'])}、"
              f"性别 DIR {f4(b0['champion_dir'])} → {f4(b1['champion_dir'])}"
              + ("；XGBoost 的 OOT 指标与性别 DIR 归并前后完全一致，归并的影响集中在原生类别分裂的 LightGBM 上" if
                 abs(b1["xgb_oot_auc"] - b0["xgb_oot_auc"]) < 1e-12 and abs(b1["xgb_dir"] - b0["xgb_dir"]) < 1e-12 else "") + "。"]
    return L + [""]


def section_f(P: dict[str, Any], cfg: dict[str, Any], sup: dict[str, Any]) -> list[str]:
    """性别代理变量检测（07）。数值全部来自 proxy_audit.json。"""
    if not P:
        return []
    m = P["sex_audit_model"]
    L = ["### F. 性别代理变量检测（07）", "",
         f"用 {P['candidate_features']} 个 Tier 1 合规特征训练审计模型预测性别（{P['label']}；Train 拟合、Valid 早停、OOT 评估）。"
         f"AUC 0.5 表示不含性别信息。", "",
         table(["对象", "Train AUC", "Valid AUC", "OOT AUC"],
               [["审计模型：合规特征整体 → 性别", f4(m["train_auc"]), f4(m["valid_auc"]), f4(m["oot_auc"])],
                [f"冠军 {P['champion']} 的模型分 → 性别", "-", "-", f4(P["champion_score_sex_auc"])]]), "",
         f"- 单变量 OOT AUC ≥ {P['proxy_auc_flag']} 的强代理 {P['n_strong_univariate']} 个"
         + ("：" + "、".join(f"`{r['feature']}`（{f4(r['univariate_sex_auc'])}，风险模型 SHAP 排名 {_rank(r['risk_shap_rank'])}）"
                            for r in P["strong_univariate"]) if P["strong_univariate"] else "") + "。",
         f"- 既在审计模型 SHAP 前 {P['top_k']}、又在冠军风险模型 SHAP 前 {P['top_k']} 的复核优先项 {len(P['proxy_and_risk_topk'])} 个"
         + ("：" + "、".join(f"`{r['feature']}`（代理排名 {r['sex_shap_rank']}，风险排名 {_rank(r['risk_shap_rank'])}）"
                            for r in P["proxy_and_risk_topk"]) if P["proxy_and_risk_topk"] else "") + "。", "",
         "审计模型 SHAP 前 15 的性别代理（完整表见 `proxy_audit_features.csv`）：", "",
         table(["代理排名", "特征", "分组", "审计模型平均绝对 SHAP", "单变量 OOT AUC", "冠军风险模型 SHAP 排名"],
               [[r["sex_shap_rank"], f"`{r['feature']}`", r["group"], f4(r["sex_model_shap"]), f4(r["univariate_sex_auc"]),
                 _rank(r["risk_shap_rank"])] for r in P["top_by_sex_shap"]]), "",
         "人工复核清单中相关/代理变量的检测结果：", "",
         table(["原始列", "复核理由", "候选特征数", "最大单变量 OOT AUC", "最佳代理排名", "进入冠军的特征"],
               [[f"`{k}`", v["reason"], len(v["features_in_candidate_set"]), f4(v["max_univariate_sex_auc"]),
                 v["best_sex_shap_rank"] if v["best_sex_shap_rank"] is not None else "-",
                 "、".join(f"`{x}`" for x in v["in_champion"]) or "-"] for k, v in P["review_columns"].items()]), ""]
    L += remediation_lines(P, cfg, sup)
    gap = m["oot_auc"] - P["champion_score_sex_auc"]
    L += [f"- 解读：合规特征整体仍可在 OOT 上以 AUC {f4(m['oot_auc'])} 还原性别，即性别信息并未随直接剔除而消失；"
          f"但冠军模型分区分性别的 AUC 只有 {f4(P['champion_score_sex_auc'])}（比审计模型低 {gap:.4f}），"
          "说明风险分数只携带了其中很少一部分。该检测只做识别、不自动剔除；是否进一步剔除或约束上述复核优先项，需结合业务必要性与合规意见决定。", ""]
    return L


def build(art: Path, mode: str) -> str:
    j = {f: load_json(art / f"{f}.json") for f in FILES}
    metas = {f: j[f]["_meta"] for f in FILES}
    if mode == "full" and any(m["data_source"] != "kaggle" or m["mode"] != "full" for m in metas.values()):
        raise SystemExit(f"拒绝生成正式报告：存在非真实全量产物 {metas}")
    da, fa, s3, s4, ab, po = (j[f] for f in FILES)
    if not (art / SUPPLEMENT).exists():
        raise SystemExit(f"缺少 {SUPPLEMENT}：先运行 python scripts/derive_report_supplement.py --{mode}")
    assert_fresh(art / SUPPLEMENT, *(art / f"{f}.json" for f in FILES), art / "shap_importance.csv")
    sup = load_json(art / SUPPLEMENT)
    cfg = load_config()
    grp = sup["feature_group"]
    SP = {}
    if (art / "split_profile_audit.json").exists():
        assert_fresh(art / "split_profile_audit.json", art / "gbdt_metrics.json", art / "shap_importance.csv")
        SP = load_json(art / "split_profile_audit.json")
    P = {}
    if (art / "proxy_audit.json").exists():
        assert_fresh(art / "proxy_audit.json", art / "gbdt_metrics.json", art / "shap_importance.csv")
        P = load_json(art / "proxy_audit.json")
    meta = load_json(art / "run_meta.json") if (art / "run_meta.json").exists() else {}
    champ = s4["champion"]
    ld = {r["version"]: r for r in ab["C_ladder"]["rows"]}
    c, v1 = ld[champ], ld["V1"]
    L: list[str] = ["# 跨周期消费信贷违约风险建模与稳定性治理复盘报告", ""]
    if mode != "full":
        L += [f"> ⚠️ **{mode} 预览，不是正式结果**。data_source = `{metas['data_audit']['data_source']}`，仅用于验证报告模板。", ""]

    L += ["## 1. 结论摘要", "",
          f"- OOT（WEEK_NUM ≥ {da['split_protocol']['valid_max_week'] + 1}）上，LR 评分卡 V1：AUC {f4(v1['oot_auc'])}、KS {f4(v1['oot_ks'])}、"
          f"Gini Stability {f4(v1['oot_stability'])}；冠军 GBDT {champ}（{c['model']}，{s4['champion_rule']}）：AUC {f4(c['oot_auc'])}、"
          f"KS {f4(c['oot_ks'])}、Gini Stability {f4(c['oot_stability'])}，逐周 Gini 斜率 {sg(c['oot_slope_a'])}。",
          f"- 多表 SQL 特征使评分卡 OOT Gini Stability 从 {f4(ld['V0']['oot_stability'])}（V0）变为 {f4(v1['oot_stability'])}（V1）。"]
    L += [f"- 通过率固定 {pct(s['approval_rate'], 0)}：坏账率 {pct(s['same_approval']['base_bad_rate'])} → {pct(s['same_approval']['challenger_bad_rate'])}"
          f"（{pp(s['same_approval']['abs_change'])}）；坏账率锚定评分卡水平时，通过率 {pct(s['same_bad_rate']['base_approval'])} → "
          f"{pct(s['same_bad_rate']['challenger_approval'])}（{pp(s['same_bad_rate']['abs_change'])}）。" for s in po["swap"]]
    E = ab.get("E_compliance_fairness") or {}
    if E and "skipped" not in E:
        k = "V4_xgb"
        r0, r1 = E["fairness"]["results"][f"tier0/{k}"], E["fairness"]["results"][f"tier1/{k}"]
        L += [f"- 合规：主流程已剔除 {len(E['tier1_features_dropped'])} 个性别/婚姻/家庭状况相关特征（见第 6 节对照 E）；"
              f"XGBoost OOT AUC {f4(E['tiers']['tier0']['models'][k]['oot_auc'])} → {f4(E['tiers']['tier1']['models'][k]['oot_auc'])}，"
              f"OOT {pct(E['fairness']['approval_rate'], 0)} 通过率下性别 DIR {r0['disparate_impact_ratio']:.4f} → {r1['disparate_impact_ratio']:.4f}"
              + (f"；生产冠军 {sup['champion_fairness']['tier1']['champion']} 的 DIR 为 {sup['champion_fairness']['tier1']['disparate_impact_ratio']:.4f}"
                 if "tier1" in (sup.get("champion_fairness") or {}) else "") + "。"]
    re_ = sup.get("remediation_effect") or {}
    if "after" in re_:
        L += [f"- 合规闭环：收入类型中的残障枚举值已归并至 `OTHER` 并全量重训；冠军 OOT AUC {f4(re_['before']['champion_oot_auc'])} → "
              f"{f4(re_['after']['champion_oot_auc'])}，性别 DIR {f4(re_['before']['champion_dir'])} → {f4(re_['after']['champion_dir'])}（见第 6 节 F）。"]
    S = ab["D_drift_governance"].get("schemes")
    if S:
        L += ["- 稳定性治理（第 6 节 D，OOT 事后评估）：" + "；".join(
            f"{v['label']} Gini Stability {f4(v['oot']['stability'])}、PSI {f4(v['oot']['psi_vs_train'])}" for v in S.values()) + "。"]
    cal = po.get("calibration")
    if cal:
        rows = {(r["model"], r["calibrator"]): r for r in cal["metrics"]}
        L += [f"- 校准（第 7 节）：冠军原始概率 OOT 平均 {pct(rows[('gbdt', 'raw')]['oot_mean_pred'])}、实际 {pct(rows[('gbdt', 'raw')]['oot_actual'])}；"
              f"Valid 上拟合的 Platt / Isotonic 校准后 OOT 平均 {pct(rows[('gbdt', 'platt')]['oot_mean_pred'])} / {pct(rows[('gbdt', 'isotonic')]['oot_mean_pred'])}。"]
    L += ["- 利润数字依赖第 7 节的人工假设，只能做相对比较，不是财务预测。", ""]

    sp = da["split_protocol"]
    L += ["## 2. 数据与真时间切分", "",
          f"- 样本：{da['sample']['rows']:,} 行，{da['sample']['weeks']} 周（{da['sample']['sampling']}），整体违约率 {pct(da['base']['bad_rate'])}，"
          f"单周违约率区间 {pct(da['base']['weekly_bad_rate_min'])}–{pct(da['base']['weekly_bad_rate_max'])}。",
          f"- 切分：{sp['type']}；`WEEK_NUM`、`MONTH`、`date_decision` 只用于切分、日期差与逐周评估，不入模。", "",
          table(["切分", "周次", "样本数", "违约率"], [[k, f"{v['weeks'][0]}–{v['weeks'][1]}", f"{v['n']:,}", pct(v["bad_rate"])]
                                                  for k, v in da["splits"].items()]), ""]
    if da["table_coverage"]:
        L += ["多层表覆盖（当前样本内）：", "",
              table(["表", "Depth", "分片数", "记录数", "覆盖客户数"],
                    [[k, v["depth"], len(v["files"]), f"{v['rows_in_cohort']:,}", f"{v['customers']:,}"] for k, v in da["table_coverage"].items()]), ""]
    if da["future_date_audit"]:
        wl = da.get("future_date_whitelist", {})
        wl_cols = set(wl.get("columns", {}))
        L += [f"**未来日期治理**：非白名单 D 日期列中晚于审批日的值与白名单列中的哨兵占位值合计 {da['future_date_total_nulled']:,} 个，"
              f"已在 SQL 标准化时置为缺失；晚于审批日超过 {wl.get('sentinel_future_years', '-')} 年的极端占位值（所有列）共 "
              f"{da.get('sentinel_values_total', 0):,} 个。", "",
              table(["表", "D 日期列数", "置空值数", "涉及列（未来值数 / 最远天数）"],
                    [[k, v["date_columns"], f"{v['future_values_nulled']:,}",
                      ", ".join(f"{cc}{'（白名单）' if x.get('whitelisted') else ''}: {x['future']:,} / {x.get('max_days_after_decision', '-')}"
                                for cc, x in v["columns_with_future"].items()) or "-"]
                     for k, v in da["future_date_audit"].items()]), ""]
        if wl_cols:
            L += [f"**未来日期白名单**（经业务语义核查登记的未来日期白名单例外）：非白名单 D 列晚于审批日一律置空；"
                  f"白名单列为审批时已知的合同计划到期日，保留为带符号天数（负值 = 距计划到期的剩余天数），晚于审批日超过 "
                  f"{wl['sentinel_future_years']} 年的哨兵占位值置空。白名单列共保留未来值 {wl.get('future_values_kept', 0):,} 个。", "",
                  table(["列", "业务含义", "未来值数", "哨兵置空数", "最远天数"],
                        [[c, wl["columns"][c],
                          f"{x['future']:,}", f"{x['sentinel']:,}", x.get("max_days_after_decision", "-")]
                         for t, v in da["future_date_audit"].items() for c, x in v["columns_with_future"].items() if c in wl_cols]), ""]
        lag = [(c, x["max_days_after_decision"]) for v in da["future_date_audit"].values()
               for c, x in v["columns_with_future"].items() if c not in wl_cols and x.get("max_days_after_decision") is not None]
        if lag:
            mx = max(d for _, d in lag)
            L += [f"- 非白名单列中，晚于审批日的值最远为 {mx} 天（共 {len(lag)} 列），全部已置空。", ""]
    L += section_profile(SP)

    pre, iv = fa["prescreen"], fa["high_iv_audit"]
    L += ["## 3. DuckDB 多表特征与防穿越审计", "",
          table(["SQL", "分组", "特征数", "覆盖率", "耗时(s)"],
                [[x["sql"], x.get("group", "-"), x.get("n_features", "跳过"), pct(x.get("coverage")), f"{x['seconds']:.1f}" if "seconds" in x else "-"]
                 for x in fa["sql_log"]]), "",
          f"- 初筛（仅 Train，不用标签）：{pre['n_in']} → {pre['n_out']}；常量 {len(pre['constant'])}、缺失率 > 阈值 {len(pre['high_missing'])}、"
          f"高相关 {len(pre['high_corr'])}。最终分组：" + "、".join(f"{k} {v}" for k, v in fa["n_features"].items()) + "。",
          f"- 高 IV 拦截（阈值 {iv['threshold']}，基于 {iv['rows_used']:,} 行 Train 抽样）：" +
          ("无特征触发。" if not iv["flagged"] else ""), ""]
    if iv["flagged"]:
        L += [table(["特征", "IV", "处置", "理由"], [[x["feature"], f4(x["iv"]), x["action"], x["review_reason"]] for x in iv["flagged"]]), ""]
    L += [f"- Train→Valid 缺失率突变告警 {len(fa['missing_rate_jump_valid'])} 个（仅告警）。"]
    pa = fa.get("protected_attribute_audit")
    if pa:
        L += [f"- 受保护属性合规：按 `protected_attributes_dropped` 的 {len(pa['raw_columns_dropped'])} 个原始列，在构建业务特征与初筛之前剔除 "
              f"{len(pa['features_dropped'])} 个特征（明细见第 6 节对照 E）；年龄类特征保留 {len(pa['age_features_in_model'])} 个，"
              f"仅在 Tier 2 消融中剔除；{len(pa['review_not_dropped'])} 个相关/代理变量未剔除，列入人工复核：", "",
              table(["原始列", "复核理由"], [[f"`{k}`", v] for k, v in pa["review_not_dropped"].items()])]
    for r in (cfg.get("compliance") or {}).get("enum_value_remediation") or []:
        L += ["", f"- 合规枚举值归并：原始列 `{r['column']}` 中以 `{r['merge_values_prefix']}` 开头的取值在原始视图层统一归并为 "
                  f"`{r['merge_into']}`（{r['reason']}），所有下游聚合与入模数据口径一致；`leakage_guard` 在 02 与训练前断言任何字符串特征中都不再出现这些取值。"]
    L += [""]

    lg = s3["V1"]["selection_log"]
    L += ["## 4. 评分卡（V1）", "",
          f"筛选漏斗：候选 {lg['n_candidates'] + lg['n_dropped_high_missing']} → 去高缺失 {lg['n_candidates']} → 可分箱 {lg['n_binned']} → "
          f"IV 达标 {lg['n_iv_pass']} → 相关性筛选 {lg['n_corr_pass']} → 入模 {lg['n_final']}。最大 VIF {lg['max_vif']:.2f}；系数全部为正：{lg['all_coef_positive']}；"
          f"因系数反号剔除 {len(lg['dropped_sign_reversal'])} 个。打分明细见 `artifacts/scorecard_table.csv`。", ""]
    scc = cfg["scorecard"]
    a_, b_ = scale_params(scc["base_score"], scc["base_odds"], scc["pdo"])
    fr = Fraction(scc["base_odds"]).limit_denominator(1000)
    dist = sup["scorecard_oot_score_distribution"]
    L += [f"**刻度**：Base Score {scc['base_score']}、Base Odds {fr.numerator}/{fr.denominator}（bad:good）、PDO {scc['pdo']}；"
          f"分数 = A − B·ln(bad:good odds)，B = PDO/ln2 = {b_:.4f}，A = {a_:.4f}。分数越高风险越低，每高 {scc['pdo']} 分 bad:good 赔率减半。", "",
          "OOT 分数分布：", "",
          table(["模型", "样本数", "min", "P5", "P25", "P50", "P75", "P95", "max"],
                [[v, f"{d['n']:,}", *(f"{d[k]:.1f}" for k in ("min", "p5", "p25", "p50", "p75", "p95", "max"))] for v, d in dist.items()]), ""]
    st = pd.read_csv(art / "scorecard_table.csv")
    st = st[st["feature"] != "BASE"]
    if set(st["feature"]) != set(s3["V1"]["features"]):
        raise SystemExit("scorecard_table.csv 与 scorecard_metrics.json 的 V1 入模特征不一致")
    var = (st.groupby("feature", sort=False)
             .agg(iv=("iv", "first"), coef=("coef", "first"), n_bins=("bin", "size"), pmax=("points", "max"), pmin=("points", "min"))
             .sort_values("iv", ascending=False))
    L += [f"**评分卡 V1 核心入模变量摘要表**（全部 {len(var)} 个，按 IV 降序；分值跨度 = 该变量各箱分值的 max − min）：", "",
          table(["排名", "特征", "分组", "IV", "LR 系数", "箱数", "分值跨度"],
                [[i, f"`{f}`", grp.get(f, "-"), f4(r.iv), f4(r.coef), int(r.n_bins), f"{r.pmax - r.pmin:.2f}"]
                 for i, (f, r) in enumerate(var.iterrows(), 1)]), ""]

    L += ["## 5. 模型演进阶梯（对照 C）", "",
          table(["版本", "模型", "特征数²", "Train AUC", "Valid AUC", "OOT AUC", "OOT KS", "OOT Lift@10%", "Valid Stability", "OOT Stability",
                 "OOT 斜率", "OOT PSI", "训练耗时(s)"],
                [[r["version"], r["model"],
                  f"{s3[r['version']]['selection_log']['n_final']}（候选 {r['n_input_features']}）" if r["version"] in s3 and r["version"] != "_meta"
                  else (r["n_input_features"] or "-"), f4(r["train_auc"]), f4(r["valid_auc"]), f4(r["oot_auc"]), f4(r["oot_ks"]),
                  f"{r['oot_lift_top10']:.2f}", f4(r["valid_stability"]), f4(r["oot_stability"]), sg(r["oot_slope_a"]),
                  "n/a¹" if r["version"] == "V4_rank_avg" else f4(r["oot_psi_vs_train"]),
                  f"{r['train_seconds']:.1f}"] for r in ab["C_ladder"]["rows"]]), ""]
    dd = s4["depth2_decision"]
    if dd.get("valid_stability_with") is not None:
        L += [f"- Depth=2 特征（{dd['n_features']} 个）：Valid Gini Stability {f4(dd['valid_stability_without'])} → {f4(dd['valid_stability_with'])}，"
              f"{'采用' if dd['used'] else '未采用（回退）'}。"]
    tu, ra = s4["tuning"], s4["rank_avg_gain"]
    L += [f"- V3：Optuna {tu['n_trials']} 轮（目标 {tu['objective']}），搜索 {tu['total_seconds']:.0f} 秒，特征 {tu['n_features_in']} → {tu['n_features_kept']}。",
          f"- Rank Averaging 相对冠军：OOT AUC {sg(ra['oot']['auc'])}，OOT Gini Stability {sg(ra['oot']['stability'])}。",
          "- Valid 用于早停、调参与冠军选择，其指标对 GBDT 偏乐观，以 OOT 为准。",
          "- ¹ Rank Averaging 的分数是各切分内部的百分位秩，分布按构造恒为均匀，模型分 PSI 不可比，故不列出；"
          "它也不参与冠军选择（冠军只在单模型中选）。",
          f"- ² 评分卡 V0/V1 的特征数为最终实际入模数，括号内为进入评分卡筛选的候选数；筛选依次为 Train 缺失率 > {pct(scc['max_missing'], 0)} 剔除、"
          f"单调分箱、IV ≥ {scc['iv_min']}、|r| > {scc['corr_max']} 的特征对保留高 IV 者、VIF < {scc['vif_max']:g} 与系数反号剔除（见第 4 节）。"
          "GBDT 各行为输入特征数。", ""]
    shap = pd.read_csv(art / "shap_importance.csv")
    sm = shap_model(shap, ld, s4)
    si = s4.get("shap") or {}
    L += [f"**{'冠军模型 ' if sm == champ else ''}{sm}（{ld[sm]['model']}）Top 10 SHAP 特征贡献表**：", "",
          table(["排名", "特征", "分组", "平均绝对 SHAP 值"],
                [[i, f"`{r.feature}`", grp.get(r.feature, "-"), f4(r.mean_abs_shap)] for i, r in enumerate(shap.head(10).itertuples(), 1)]), ""]
    if si:
        L += [f"> 计算口径：{si['sample']} {si['rows']:,} 行；{si['method']}；SHAP 值为 log-odds 尺度，"
              f"可加性校验（贡献和 + 基准值 = 预测 log-odds）最大误差 {si['additivity_max_abs_err']:.1e}。", ""]
    if sm != champ:
        L += [f"> SHAP 产物（`shap_importance.csv` 与 `shap_*.png`）是在 {sm} 上计算的，不是冠军 {champ}。冠军模型对象未落盘，"
              f"计算其 SHAP 需要重训，本次按“禁止重训”约束未做。{sm} 的 OOT AUC {f4(ld[sm]['oot_auc'])}、OOT Gini Stability "
              f"{f4(ld[sm]['oot_stability'])}，冠军分别为 {f4(c['oot_auc'])}、{f4(c['oot_stability'])}。", ""]

    A, B, D = ab["A_leakage"], ab["B_random_vs_oot"], ab["D_drift_governance"]
    L += ["## 6. 消融实验", "", f"参照模型：{ab['reference_model']}。", "",
          "### A. 日期 / WOE 穿越危害（沙盒）", "", "差值 = 错误做法 − 正确做法（OOT）。", "",
          table(["实验", "指标", "错误做法", "正确做法", "差值"], arm_rows("保留绝对日历日期", A["raw_calendar_dates"]) + arm_rows("全量先拟合 WOE", A["woe_fit_on_all_rows"])), "",
          f"> 保留绝对日历日期（错误做法）：{arm_note(A['raw_calendar_dates']['note'])}；全量先拟合 WOE（错误做法）："
          f"{arm_note(A['woe_fit_on_all_rows']['note'])}（{A['woe_fit_on_all_rows']['rows']:,} 行）。", "",
          "### B. 随机切分 vs 真时间 OOT", "",
          table(["指标", "随机分层留出集", "WEEK_NUM OOT", "随机 − 真时间"],
                [[k, f4(B["stratified_random"]["oot"][k]), f4(B["week_num_oot"]["oot"][k]), sg(B["random_minus_time"]["oot"][k])]
                 for k in ("auc", "ks", "stability", "slope_a", "psi_vs_train")]), "", f"> {B['note']}", "",
          "### D. Train→Valid 漂移特征剔除治理", "",
          f"识别规则：Train→Valid CSI > {D['csi_threshold']} 或单周 PSI > {D['weekly_psi_threshold']}（单周样本 ≥ {D['weekly_psi_min_rows']:,} 才计，"
          f"本次计入 {D['weekly_psi_weeks_used']} 周）。剔除 {D['n_dropped']} 个，前 15 个："
          f"{', '.join(f'`{x}`' for x in D['dropped'][:15]) or '无'}{' 等' if D['n_dropped'] > 15 else ''}"
          f"（完整列表见 `ablation_summary.json` 与 `drift_train_vs_valid.csv`）。OOT 只用于事后评估。", ""]
    if D["delta"]:
        L += [table(["切分", "指标", "剔除前", "剔除后", "变化"],
                    [[s, k, f4(D["before"][s][k]), f4(D["after"][s][k]), sg(D["delta"][s][k])]
                     for s in ("valid", "oot") for k in ("auc", "ks", "stability", "slope_a", "residual_std", "psi_vs_train")]), ""]
    L += section_d_schemes(D)
    om = D["oot_monitor"]
    csi_top = pd.read_csv(art / "csi_train_vs_oot_monitor.csv").head(3)
    L += [f"- 监控（不参与决策）：Train→OOT 最大 CSI {f4(om['max_csi'])}，超过阈值 {om['n_gt_threshold']} 个；前 3 位："
          + "、".join(f"`{r.feature}`（{r.csi:.2f}）" for r in csi_top.itertuples()) + "（见 `csi_train_vs_oot_monitor.csv`）。", ""]
    L += section_e(ab.get("E_compliance_fairness") or {"skipped": "ablation_summary.json 中无对照 E"}, sup)
    L += section_f(P, cfg, sup)

    b = po["profit_base_case"]
    L += ["## 7. 策略仿真（OOT）", "", f"冠军模型：{champ}；放款额字段：`{po['assumptions']['amount_column']}`。", "",
          table(["通过率", "Swap-in 人数", "Swap-in 坏账率", "Swap-out 人数", "Swap-out 坏账率", "LR 坏账率", "GBDT 坏账率", "同坏账率通过率提升"],
                [[pct(s["approval_rate"], 0), f"{s['matrix']['swap_in']['n']:,}", pct(s["matrix"]["swap_in"]["bad_rate"]),
                  f"{s['matrix']['swap_out']['n']:,}", pct(s["matrix"]["swap_out"]["bad_rate"]), pct(s["same_approval"]["base_bad_rate"]),
                  pct(s["same_approval"]["challenger_bad_rate"]), f"{pp(s['same_bad_rate']['abs_change'])}（相对 {pct(s['same_bad_rate']['rel_change'])}）"]
                 for s in po["swap"]]), "",
          "**假设**：" + "；".join(po["assumptions"]["notes"]) + "。", "",
          table(["模型", "OOT 通过率", "坏账率", "利润", "全批利润"],
                [[k, pct(v["oot_approval"]), pct(v["oot_bad_rate"]), f"{v['oot_profit']:,.0f}", f"{v['approve_all_profit']:,.0f}"] for k, v in b.items()]), "",
          table(["净利率", "LGD", "LR 利润", "GBDT 利润", "提升", "相对提升"],
                [[pct(x["interest_rate"], 0), pct(x["lgd"], 0), f"{x['lr_profit']:,.0f}", f"{x['gbdt_profit']:,.0f}", f"{x['uplift']:,.0f}", pct(x["uplift_pct"])]
                 for x in po["profit_uplift_grid"]]), ""]

    L += section_calibration(po, s4, champ)
    neg = _negatives(da, fa, s4, ab, ld, c, champ, art, sup, P, SP, po)
    L += ["## 8. 负结果、权衡与局限", "", *[f"{i}. {t}" for i, t in enumerate(neg, 1)], ""]

    if meta:
        hw = meta["hardware"]
        L += ["## 9. 运行环境", "", f"{hw['platform']}，{hw['cpu_count']} 核，内存 {hw['memory_gb']:.0f} GB，Python {hw['python']}。", "",
              table(["阶段", "耗时(s)", "峰值内存(GB)"], [[k, f"{v['seconds']:.0f}", f"{v['peak_rss_gb']:.1f}"] for k, v in meta["stages"].items()]), ""]
    L += ["## 10. 图表", "", *[f"- `{p.name}`" + (f"（{sm} {ld[sm]['model']}）" if p.name.startswith("shap_") else "")
                               for p in sorted(art.glob("*.png"))], ""]
    return "\n".join(L)


CAL_NAME = {"raw": "未校准", "platt": "Platt", "isotonic": "Isotonic"}
STRAT_NAME = {"A_uniform_cutoff": "A 统一分数阈值（Valid 寻优）", "B_ev_raw": "B 单笔 EV（未校准概率）",
              "B_ev_platt": "B 单笔 EV（Platt 校准）", "B_ev_isotonic": "B 单笔 EV（Isotonic 校准）"}


def ev_notes(ev: dict[str, Any], mn: dict[str, str]) -> list[str]:
    """基准假设下的两条数据解读：统一阈值与盈亏平衡概率的关系、未校准概率做 EV 决策的利润损失。"""
    out = []
    rows = {(r["model"], r["strategy"]): r for r in ev["base_case"]}
    v = ev["valid_cutoff_vs_p_star"]["gbdt"]
    d = v["valid_cutoff_as_platt_prob"] - ev["p_star_base"]
    if abs(d) < 0.005:
        out.append(f"- {mn['gbdt']} 的 Valid 寻优统一阈值折算为 Platt 概率 {f4(v['valid_cutoff_as_platt_prob'])}，与盈亏平衡概率 p* {f4(ev['p_star_base'])} "
                   f"仅差 {sg(d)}：校准后按单笔 EV 决策与按利润寻优的统一阈值几乎等价（OOT 利润 {rows[('gbdt', 'B_ev_platt')]['oot_profit']:,.0f} vs "
                   f"{rows[('gbdt', 'A_uniform_cutoff')]['oot_profit']:,.0f}），而 EV 规则不需要在 Valid 上寻优、可随利率与 LGD 直接换算。")
    a, r_ = rows[("gbdt", "A_uniform_cutoff")], rows[("gbdt", "B_ev_raw")]
    if r_["oot_profit"] < a["oot_profit"]:
        out.append(f"- 概率未校准的代价：直接用未校准概率做单笔 EV 决策，{mn['gbdt']} 的 OOT 通过率 {pct(r_['oot_approval'])}（比 A 少 "
                   f"{(a['oot_approval'] - r_['oot_approval']) * 100:.2f} 个百分点），OOT 利润少 {a['oot_profit'] - r_['oot_profit']:,.0f}"
                   f"（{pct((a['oot_profit'] - r_['oot_profit']) / abs(a['oot_profit']))}）：高估的违约概率使阈值过严，多拒的这部分客户整体是盈利的。")
    return out


def section_calibration(po: dict[str, Any], s4: dict[str, Any], champ: str) -> list[str]:
    """概率校准（先验漂移审计）与单笔期望利润决策。"""
    cal, ev = po.get("calibration"), po.get("ev_decision")
    if not cal or not ev:
        return []
    mn = {"gbdt": f"冠军 {champ}", "lr": "评分卡 V1"}
    pr = cal["prior_shift"]
    L = ["### 概率校准与先验漂移审计", "",
         f"校准器（Platt Scaling、Isotonic Regression）只在 Valid 上拟合，固定后在 OOT 上评估；ECE 按 10 箱等频 / 等宽两种分箱计算。", "",
         table(["模型", "Train 平均预测 / 实际", "Valid 平均预测 / 实际", "OOT 平均预测 / 实际"],
               [[mn[k], f"{pct(v['train_mean_pred'])} / {pct(v['train_actual'])}", f"{pct(v['valid_mean_pred'])} / {pct(v['valid_actual'])}",
                 f"{pct(v['oot_mean_pred'])} / {pct(v['oot_actual'])}"] for k, v in pr.items()]), "",
         table(["模型", "校准", "OOT Brier", "OOT ECE（等频）", "OOT ECE（等宽）", "OOT 平均预测", "OOT 实际违约率"],
               [[mn[r["model"]], CAL_NAME[r["calibrator"]], f"{r['oot_brier']:.5f}", f4(r["oot_ece_quantile"]), f4(r["oot_ece_uniform"]),
                 pct(r["oot_mean_pred"]), pct(r["oot_actual"])] for r in cal["metrics"]]), ""]
    spw = (s4.get("tuning") or {}).get("best_params", {}).get("scale_pos_weight")
    g = pr["gbdt"]
    L += [f"- {mn['gbdt']} 在 Train 上平均预测 {pct(g['train_mean_pred'])}、实际 {pct(g['train_actual'])}（高估 {g['train_mean_pred'] / g['train_actual']:.2f} 倍），"
          f"OOT 上平均预测 {pct(g['oot_mean_pred'])}、实际 {pct(g['oot_actual'])}（高估 {g['oot_mean_pred'] / g['oot_actual']:.2f} 倍）。"
          + (f"V3 的 Optuna 最优参数含类别加权 `scale_pos_weight` = {spw:.2f}，训练集上的高估主要来自类别加权；" if champ == "V3" and spw else "")
          + "Train→OOT 的先验漂移（违约率下降）在此基础上进一步放大高估。校准曲线见 `calibration_curve.png`。", ""]
    L += ["### 单笔期望利润（EV）决策 vs 统一分数阈值", "",
          f"{ev['rule']}。基准假设下盈亏平衡概率 p* = {f4(ev['p_star_base'])}。", "",
          table(["模型", "策略", "决策阈值", "OOT 通过率", "OOT 坏账率", "OOT 利润"],
                [[mn[r["model"]], STRAT_NAME[r["strategy"]],
                  f"原始分 ≤ {f4(r['threshold_raw_prob'])}" if r["strategy"] == "A_uniform_cutoff" else f"p < {f4(r['p_star'])}",
                  pct(r["oot_approval"]), pct(r["oot_bad_rate"]), f"{r['oot_profit']:,.0f}"] for r in ev["base_case"]]), "",
          "- Valid 寻优的统一阈值折算到校准概率：" + "；".join(
              f"{mn[k]} 原始分 {f4(v['valid_cutoff_raw_prob'])} ≈ Platt {f4(v['valid_cutoff_as_platt_prob'])} / Isotonic {f4(v['valid_cutoff_as_isotonic_prob'])}"
              for k, v in ev["valid_cutoff_vs_p_star"].items()) + f"，对比 p* = {f4(ev['p_star_base'])}。",
          *ev_notes(ev, mn),
          "- 利率 × LGD 全网格（`ev_decision.csv`）上 OOT 利润最高的策略次数（事后比较）：" + "；".join(
              f"{mn[k]}：" + "、".join(f"{STRAT_NAME[s_]} {n} 次" for s_, n in v.items()) for k, v in ev["best_strategy_by_grid"].items()) + "。", ""]
    return L


def _negatives(da: dict[str, Any], fa: dict[str, Any], s4: dict[str, Any], ab: dict[str, Any], ld: dict[str, Any],
               c: dict[str, Any], champ: str, art: Path, sup: dict[str, Any], P: dict[str, Any], SP: dict[str, Any],
               po: dict[str, Any]) -> list[str]:
    """负结果与权衡：每条按产物数值的方向选择措辞，不预设结论。"""
    A, B, D = ab["A_leakage"], ab["B_random_vs_oot"], ab["D_drift_governance"]
    dd, ra = s4["depth2_decision"], s4["rank_avg_gain"]
    neg: list[str] = []

    S = D.get("schemes")
    if S:
        best_st = max(S, key=lambda k: S[k]["oot"]["stability"])
        best_psi = min(S, key=lambda k: S[k]["oot"]["psi_vs_train"])
        cnt = D["d1"]["counts"]
        neg.append(f"对照 D（分级治理）：OOT Gini Stability 最高的是{S[best_st]['label']}（{f4(S[best_st]['oot']['stability'])}），"
                   f"模型分 PSI 最低的是{S[best_psi]['label']}（{f4(S[best_psi]['oot']['psi_vs_train'])}）；OOT 帕累托前沿："
                   + "、".join(S[k]["label"] for k in S if S[k]["pareto_oot"]) + "。"
                   f"漂移特征共 {D['n_dropped']} 个，其中伴随 Train→Valid 缺失率突变（数据源覆盖切换）的 {cnt['drift_coverage_switch']} 个"
                   f"（{pct(cnt['drift_coverage_switch'] / max(D['n_dropped'], 1), 0)}）；D1 保留 {cnt['drift_high_importance_kept']} 个高重要度漂移特征、"
                   f"剔除 {D['d1']['n_dropped']} 个（一刀切 {D['n_dropped']} 个），相对一刀切 OOT AUC "
                   f"{sg(S['d1_tiered']['oot']['auc'] - S['one_cut']['oot']['auc'])}、Gini Stability {sg(S['d1_tiered']['oot']['stability'] - S['one_cut']['oot']['stability'])}、"
                   f"模型分 PSI {sg(S['d1_tiered']['oot']['psi_vs_train'] - S['one_cut']['oot']['psi_vs_train'])}"
                   + ("，三项全面占优" if (S['d1_tiered']['oot']['auc'] >= S['one_cut']['oot']['auc'] and S['d1_tiered']['oot']['stability'] >= S['one_cut']['oot']['stability']
                                         and S['d1_tiered']['oot']['psi_vs_train'] <= S['one_cut']['oot']['psi_vs_train']) else "")
                   + ("；但所有剔除方案的 OOT Gini Stability 都没有超过全特征基准"
                      if max(S["one_cut"]["oot"]["stability"], S["d1_tiered"]["oot"]["stability"]) < S["baseline"]["oot"]["stability"] else "")
                   + f"；D2 选中 gamma = {D['d2']['selected_gamma']}。"
                   "排序能力（AUC / Stability）与分布稳定性（PSI）之间的取舍见第 6 节 D 表。")
    if D["delta"]:
        bo, ao, do, dv = D["before"]["oot"], D["after"]["oot"], D["delta"]["oot"], D["delta"]["valid"]
        if do["stability"] <= 0:
            neg.append(f"对照 D 负结果：按 Train→Valid 规则剔除 {D['n_dropped']} 个漂移特征后，OOT Gini Stability {f4(bo['stability'])} → "
                       f"{f4(ao['stability'])}（{sg(do['stability'])}），OOT KS {sg(do['ks'])}，Valid AUC {sg(dv['auc'])}；只有模型分 PSI "
                       f"{f4(bo['psi_vs_train'])} → {f4(ao['psi_vs_train'])} 明显下降。剔除漂移特征换来的是分数分布稳定，"
                       f"而不是跨周排序能力的稳定。")
        else:
            neg.append(f"对照 D 权衡：剔除 {D['n_dropped']} 个漂移特征后 OOT Gini Stability {sg(do['stability'])}，"
                       f"代价是 Valid AUC {sg(dv['auc'])}、OOT AUC {sg(do['auc'])}。")

    raw, woe = A["raw_calendar_dates"]["inflation"]["oot"], A["woe_fit_on_all_rows"]["inflation"]["oot"]
    if abs(raw["auc"]) < 0.005:
        neg.append(f"对照 A：保留绝对日历日期使 OOT AUC 仅变化 {sg(raw['auc'])}，没有出现“虚高后崩塌”；代价主要体现在模型分 PSI "
                   f"（{sg(raw['psi_vs_train'])}）。全量先拟合 WOE 的 OOT AUC 变化 {sg(woe['auc'])}，同样很小。"
                   f"日期治理在本数据上的价值主要是合规与分数分布稳定，而不是 AUC。")

    rt = B["random_minus_time"]["oot"]
    if rt["auc"] < 0:
        sp = da["splits"]
        neg.append(f"对照 B：随机切分没有高估上线表现（随机留出 AUC {f4(B['stratified_random']['oot']['auc'])} 低于真时间 OOT "
                   f"{f4(B['week_num_oot']['oot']['auc'])}）。OOT 期违约率 {pct(sp['oot']['bad_rate'])} 低于 Train {pct(sp['train']['bad_rate'])}"
                   + ("（可分性变化的数据形态见本条末尾）" if SP else "，客群构成变化可能使 OOT 更容易区分") + "；真时间切分暴露的是分布漂移（模型分 PSI "
                   f"{f4(B['week_num_oot']['oot']['psi_vs_train'])} vs 随机 {f4(B['stratified_random']['oot']['psi_vs_train'])}），而不是 AUC 落差。")
        gbdt = [k for k in ("V2", "V3", "V4_xgb", "V4_cat") if k in ld]
        gap = {k: (ld[k]["train_auc"] - ld[k]["oot_auc"]) * 100 for k in gbdt}
        txt = (f"佐证：GBDT（{'/'.join(gbdt)}）的 Train→OOT AUC 落差为 {min(gap.values()):.1f}–{max(gap.values()):.1f} 个百分点（"
               + "、".join(f"{k} {v:.1f}" for k, v in gap.items()) + f"），真时间 OOT 的模型分 PSI（{f4(B['week_num_oot']['oot']['psi_vs_train'])}）"
               f"明显高于随机留出集（{f4(B['stratified_random']['oot']['psi_vs_train'])}）。")
        flat = [k for k, v in gap.items() if v <= 0]
        txt += ("这与时间穿越的典型表现（OOT 普遍接近甚至超过 Train、分数分布无漂移）不一致，可作为未发生时间穿越的旁证（不构成证明）"
                + (f"；例外是 {'、'.join(flat)}，其 Train AUC（" + "、".join(f4(ld[k]['train_auc']) for k in flat)
                   + "）在 GBDT 中偏低，Train 与 OOT 基本持平" if flat else "") + "。")
        lr_up = [k for k in ("V0", "V1") if k in ld and ld[k]["oot_auc"] > ld[k]["train_auc"]]
        if lr_up:
            txt += "评分卡 " + "、".join(f"{k} 的 OOT AUC 高于 Train（{f4(ld[k]['oot_auc'])} vs {f4(ld[k]['train_auc'])}）" for k in lr_up) + "，"
        if all(r["oot_auc"] > r["valid_auc"] for r in ld.values()):
            txt += "且所有模型的 OOT AUC 都高于 Valid；"
        if SP:
            ss, cov = SP["splits"], SP["table_coverage"]
            up = [r for r in SP["champion_top5"] if r["univariate_auc"]["oot"] > r["univariate_auc"]["train"]]
            moved = [(t, v) for t, v in cov.items() if abs(v["oot"] - v["train"]) >= 0.10]
            txt += (f"数据形态审计（`split_profile_audit.json`）的客观证据：违约率 {pct(ss['train']['bad_rate'])} → {pct(ss['valid']['bad_rate'])} → "
                    f"{pct(ss['oot']['bad_rate'])}；复借客群占比 {pct(ss['train']['repeat_borrower_share'], 1)} → {pct(ss['valid']['repeat_borrower_share'], 1)} → "
                    f"{pct(ss['oot']['repeat_borrower_share'], 1)}"
                    + ("；副表覆盖率显著变化：" + "、".join(f"`{t}` {pct(v['train'], 1)} → {pct(v['oot'], 1)}" for t, v in moved) if moved else "")
                    + f"；冠军 Top 5 特征中 {len(up)} 个在 OOT 上的单变量 AUC 高于 Train"
                    + ("（" + "、".join(f"`{r['feature']}` {f4(r['univariate_auc']['train'])} → {f4(r['univariate_auc']['oot'])}" for r in up) + "）" if up else ""))
            dm = [r for r in SP["champion_top5"] if r["missing_rate"]["train"] - r["missing_rate"]["oot"] >= 0.05]
            txt += (("；缺失率下降 ≥ 5 个百分点的有 " + "、".join(f"`{r['feature']}` {pct(r['missing_rate']['train'], 1)} → {pct(r['missing_rate']['oot'], 1)}" for r in dm))
                    if dm else "") + "。"
            if len(up) >= 3:
                txt += "即后期客群的征信与历史申请信息覆盖更完整、核心特征单变量区分度更高，这是 OOT 绝对指标高于 Train/Valid 的直接数据形态。"
        else:
            txt += (f"OOT 绝对指标偏高可能与后期违约率下降（{pct(sp['train']['bad_rate'])} → {pct(sp['oot']['bad_rate'])}）及客群/字段覆盖变化"
                    f"（Train→Valid 缺失率突变告警 {len(fa['missing_rate_jump_valid'])} 个）有关。")
        neg[-1] += txt

    singles = {k: ld[k]["oot_stability"] for k in ("V2", "V3", "V4_xgb", "V4_cat") if k in ld}
    wg = s4["models"][champ]["oot"]["stability"]["weekly_gini"]
    se = slope_standard_error(wg)
    best = max(singles, key=singles.get)
    spread = max(singles.values()) - min(singles.values())
    slopes = {k: ld[k]["oot_slope_a"] for k in singles}
    txt = (f"Gini Stability 对周次噪声敏感：冠军 {len(wg)} 个 OOT 周的斜率标准误约 {se:.4f}（由 `gbdt_metrics.json` 中 weekly_gini 计算），"
           f"与斜率本身（{sg(c['oot_slope_a'])}）同量级。")
    if all(v >= 0 for v in slopes.values()):
        txt += "本次各单模型 OOT 斜率均为正，88·min(0, a) 惩罚项未触发；"
    txt += (f"但只要噪声让斜率转负，每 1 个标准误的负斜率就对应约 {88 * se:.3f} 的扣分，远大于 4 个单模型 OOT Stability 的极差 "
            f"{spread:.4f}，因此该指标下的模型排序对周次噪声不稳健。")
    if best != champ:
        txt += f"按 Valid 选出的冠军 {champ} 在 OOT 上并非最优单模型（{best} 为 {f4(singles[best])}，冠军 {f4(singles[champ])}），模型排序不应过度解读。"
    neg.append(txt)

    if dd.get("valid_stability_with") is not None:
        gain = dd["valid_stability_with"] - dd["valid_stability_without"]
        if not dd.get("used"):
            neg.append(f"Depth=2 聚合特征在 Valid 上未提升稳定性（{f4(dd['valid_stability_without'])} → {f4(dd['valid_stability_with'])}），已回退。")
        elif gain < 0.001:
            neg.append(f"Depth=2 聚合特征（{dd['n_features']} 个）使 Valid Gini Stability 只变化 {sg(gain)}，按规则采用，但提升在噪声范围内。")

    cost = ld["V4_rank_avg"]["train_seconds"] / max(ld["V3"]["train_seconds"], 1e-9)
    if ra["oot"]["stability"] <= 0:
        neg.append(f"Rank Averaging 融合未提升 OOT Gini Stability（{sg(ra['oot']['stability'])}），训练成本约为 V3 的 {cost:.1f} 倍。")
    else:
        neg.append(f"Rank Averaging 相对冠军 OOT Gini Stability {sg(ra['oot']['stability'])}、AUC {sg(ra['oot']['auc'])}，"
                   f"但训练成本约为 V3 的 {cost:.1f} 倍（主要来自 CatBoost）。")
    neg.append(f"训练耗时：CatBoost {ld['V4_cat']['train_seconds']:.1f} 秒，XGBoost {ld['V4_xgb']['train_seconds']:.1f} 秒，"
               f"LightGBM 默认 {ld['V2']['train_seconds']:.1f} 秒；CatBoost 的 OOT 指标没有相应优势。")
    if c["oot_slope_a"] < 0:
        neg.append(f"冠军 OOT 逐周 Gini 仍呈下降趋势（斜率 {sg(c['oot_slope_a'])}），概念漂移没有被完全消除。")

    wk = pd.read_csv(art / "weekly_bad_rate.csv")
    va = wk[wk["split"] == "valid"]
    small = va[va["n"] < 5000]
    neg.append(f"Valid 只有 {int(va['n'].sum()):,} 行（占 {pct(va['n'].sum() / wk['n'].sum())}），其中 {len(small)} 周样本 < 5,000 行"
               f"（最少 {int(va['n'].min()):,} 行，原始数据周次分布如此），早停、调参与冠军选择的统计功效有限。")

    wl = da.get("future_date_whitelist") or {}
    fut = [(cc, x) for v in da["future_date_audit"].values() for cc, x in v["columns_with_future"].items()]
    if wl.get("columns"):
        others = [x for cc, x in fut if cc not in wl["columns"]]
        le14 = sum(1 for x in others if (x.get("max_days_after_decision") or 0) <= 14)
        neg.append(f"未来日期：{len(wl['columns'])} 个合同计划到期日列经业务语义核查登记为白名单例外，保留为负天数（保留 {wl['future_values_kept']:,} 个未来值，"
                   f"超过 {wl['sentinel_future_years']} 年的哨兵值置空）；其余 {len(others)} 个含未来值的列一律置空，其中 {le14} 列最远不超过审批后 14 天，"
                   f"更像数据拉取/处理时间戳，而非真实事件日期。")
    else:
        neg.append("征信合同的计划到期日等“未来日期”按规范统一置空，可能损失部分合法信息，需结合字段含义复核。")
    E = ab.get("E_compliance_fairness") or {}
    if E and "skipped" not in E:
        t = {k: E["tiers"][k]["models"]["V4_xgb"] for k in ("tier0", "tier1", "tier2")}
        fr = E["fairness"]["results"]
        base = E["fairness"]["oot_base_by_group"]
        lo = fr["tier1/V4_xgb"]["low_group"]
        hi = fr["tier1/V4_xgb"]["high_group"]
        neg.append(f"合规权衡（对照 E，XGBoost）：剔除性别/婚姻/家庭状况使 OOT AUC {sg(t['tier1']['oot_auc'] - t['tier0']['oot_auc'])}、"
                   f"再剔除年龄类特征 {sg(t['tier2']['oot_auc'] - t['tier1']['oot_auc'])}；80% 通过率下性别通过率差 "
                   f"{fr['tier0/V4_xgb']['gap_pp']:.2f} → {fr['tier1/V4_xgb']['gap_pp']:.2f} → {fr['tier2/V4_xgb']['gap_pp']:.2f} 个百分点。"
                   f"剔除后仍有差距，方向与 OOT 实际违约率一致（{GROUP_NAME.get(lo, lo)} {pct(base[lo]['bad_rate'])}、"
                   f"{GROUP_NAME.get(hi, hi)} {pct(base[hi]['bad_rate'])}）"
                   + (f"；代理检测（第 6 节 F）显示合规特征整体仍能以 OOT AUC {f4(P['sex_audit_model']['oot_auc'])} 还原性别，"
                      f"冠军模型分区分性别的 AUC 为 {f4(P['champion_score_sex_auc'])}，复核优先项 {len(P['proxy_and_risk_topk'])} 个。"
                      if P else "，但这不能排除其他变量充当性别代理的可能，代理变量需单独复核。"))
    ia = (P or {}).get("income_type_audit")
    re_ = sup.get("remediation_effect") or {}
    if ia and "after" in re_:
        big = [r for r in ia["by_income_type_after"] if r["share"] >= 0.05]
        b0, b1 = re_["before"], re_["after"]
        neg.append(f"合规审计闭环（第 6 节 F）：①收入类型 `{ia['feature']}` 是性别代理排名第 1 的特征，主要类别女性占比 "
                   f"{pct(min(r['female_share'] for r in big), 1)}–{pct(max(r['female_share'] for r in big), 1)}，同时承载真实风险差异"
                   f"（违约率 {pct(min(r['bad_rate'] for r in big))}–{pct(max(r['bad_rate'] for r in big))}），予以保留并持续监控性别 DIR；"
                   f"②其中残障枚举值 " + "、".join(f"`{v}`" for v in ia["disability_values"])
                   + f" 共 {ia['disability_all']['n']:,} 人（全样本 {pct(ia['disability_all']['share'])}），已归并至 `{ia['rule']['merge_into']}` 并全量重训："
                   f"冠军 OOT AUC {sg(b1['champion_oot_auc'] - b0['champion_oot_auc'])}、Gini Stability "
                   f"{sg(b1['champion_oot_stability'] - b0['champion_oot_stability'])}、性别 DIR {f4(b0['champion_dir'])} → {f4(b1['champion_dir'])}。")
    cal = po.get("calibration")
    if cal:
        g = cal["prior_shift"]["gbdt"]
        rows = {(r["model"], r["calibrator"]): r for r in cal["metrics"]}
        best = min(("platt", "isotonic"), key=lambda n: rows[("gbdt", n)]["oot_ece_quantile"])
        neg.append(f"概率校准：冠军原始概率在 Train 上已高估（{pct(g['train_mean_pred'])} vs {pct(g['train_actual'])}），OOT 上更甚（{pct(g['oot_mean_pred'])} vs "
                   f"{pct(g['oot_actual'])}），不能直接当违约概率用于定价或 EV 决策；Valid 上拟合的 {CAL_NAME[best]} 校准使 OOT ECE（等频）"
                   f"{f4(rows[('gbdt', 'raw')]['oot_ece_quantile'])} → {f4(rows[('gbdt', best)]['oot_ece_quantile'])}。"
                   f"但 Valid 违约率 {pct(g['valid_actual'])} 与 OOT {pct(g['oot_actual'])} 仍不同，校准器本身也会随先验继续漂移，上线后需定期重校准。")
    neg.append("样本均为已放款客户，Swap-in 坏账率是在已放款人群内模拟得到的，存在拒绝推断偏差，上线前需小流量验证。")

    iv = fa["high_iv_audit"]
    if any(x["action"] != "blocked" for x in iv["flagged"]):
        neg.append("高 IV 放行理由由自动化开发流程初审，正式使用前需风控负责人复核。")
    elif iv["flagged"]:
        rv = sup.get("high_iv_blocked_review", {})
        txt = (f"高 IV 拦截的 {len(iv['flagged'])} 个特征（{', '.join(x['feature'] for x in iv['flagged'])}）按规则自动剔除（未经人工核查）；"
               f"如需放行，须在 `iv_review_whitelist` 中写明理由。")
        ok = [x["feature"] for x in iv["flagged"] if "train_nunique" in rv.get(x["feature"], {})]
        if ok:
            r = [rv[f] for f in ok]
            txt += (f"数据复核（`{SUPPLEMENT}`）：Train 唯一取值分别为 " + "、".join(f"{x['train_nunique']:,}" for x in r) + " 个，其中单值占比 < "
                    f"{pct(r[0]['rare_level_threshold'], 0)} 的长尾取值 " + "、".join(f"{x['n_rare_levels']:,}" for x in r) + " 个，合计覆盖 "
                    + "、".join(pct(x["rare_levels_row_share"], 1) for x in r) + f" 的样本。在与审计同规模的 {r[0]['sample_rows']:,} 行 Train 抽样上，"
                    "真实标签 IV 为 " + "、".join(f4(x["iv_recomputed"]) for x in r) + "（审计值 " + "、".join(f4(x["audit_iv"]) for x in r)
                    + f"，抽样不同略有差异）；随机打乱标签后 IV 仍有 " + "、".join(f4(x["iv_shuffled_labels_mean"]) for x in r)
                    + f"（{r[0]['n_permutations']} 次均值）；长尾合并后 IV 降至 " + "、".join(f4(x["iv_rare_merged"]) for x in r) + "。")
            noise = all(x["iv_shuffled_labels_mean"] >= 0.5 * x["iv_recomputed"] and x["iv_rare_merged"] < iv["threshold"] for x in r)
            if noise:
                txt += ("高 IV 源于高基数类别未合并长尾分箱导致的有限样本 IV 过拟合虚高（打乱标签后 IV 几乎不变），而非目标穿越；"
                        "自动拦截起到了防过拟合作用。")
        neg.append(txt)
    return neg


README_START, README_END = "<!-- KEY_RESULTS_START -->", "<!-- KEY_RESULTS_END -->"


def readme_block(art: Path) -> str:
    """README 顶部的流程图 + 4 条核心结论 + 3 张核心图表；数值全部来自 artifacts。"""
    j = {f: load_json(art / f"{f}.json") for f in FILES}
    da, fa, s4, ab, po = j["data_audit"], j["feature_audit"], j["gbdt_metrics"], j["ablation_summary"], j["policy_summary"]
    sup = load_json(art / SUPPLEMENT)
    ld = {r["version"]: r for r in ab["C_ladder"]["rows"]}
    champ = s4["champion"]
    big = max(da["table_coverage"].items(), key=lambda kv: kv[1]["rows_in_cohort"])
    nfeat = sum(fa["n_features"].values())
    sw = next(s_ for s_ in po["swap"] if abs(s_["approval_rate"] - 0.8) < 1e-9)
    E, D = ab.get("E_compliance_fairness") or {}, ab["D_drift_governance"]
    S, cf, P = D.get("schemes") or {}, sup.get("champion_fairness") or {}, (load_json(art / "proxy_audit.json") if (art / "proxy_audit.json").exists() else {})
    rows = {(r["model"], r["calibrator"]): r for r in (po.get("calibration") or {}).get("metrics", [])}
    yi = lambda n: f"{n / 1e8:.2f} 亿" if n >= 1e8 else f"{n / 1e4:.1f} 万"  # noqa: E731  （单位后直接接量词）
    L = ["## 全链路流程", "", "```mermaid", "flowchart LR",
         f'  A["多层级 Parquet 关系数仓<br/>{yi(da["sample"]["rows"])}笔申请 · {da["sample"]["weeks"]} 周<br/>最大副表 {big[0]} {yi(big[1]["rows_in_cohort"])}行"]'
         f' --> B["DuckDB SQL 聚合<br/>Depth 0/1/2 · 日期转相对天数<br/>入模候选 {nfeat} 个特征"]',
         '  B --> C["硬门禁<br/>时间列 / 原始日期 / 受保护属性<br/>残障枚举值归并"]',
         f'  C --> D["真时间切分<br/>Train ≤{da["split_protocol"]["train_max_week"]} · Valid ≤{da["split_protocol"]["valid_max_week"]} · OOT"]',
         '  D --> E["V0–V4 模型演进<br/>WOE 评分卡 → LightGBM / XGBoost / CatBoost"]',
         '  E --> F["稳定性治理<br/>Gini Stability · PSI/CSI<br/>CSI×SHAP 分级 · 时间衰减加权"]',
         '  E --> G["Fair Lending 与代理审计<br/>三档对照 · 性别 DIR · 代理检测"]',
         '  E --> H["概率校准与策略仿真<br/>Platt / Isotonic · 单笔 EV · Swap-in/out"]', "```", "",
         "## 核心结论（OOT = WEEK_NUM ≥ 77 的盲测期）", "",
         f"1. **模型演进**：OOT AUC 评分卡 V0 {f4(ld['V0']['oot_auc'])} → 多表评分卡 V1 {f4(ld['V1']['oot_auc'])} → 冠军 {champ}（{ld[champ]['model']}）"
         f"{f4(ld[champ]['oot_auc'])}；OOT Gini Stability {f4(ld['V1']['oot_stability'])} → {f4(ld[champ]['oot_stability'])}。",
         f"2. **业务价值**：固定 80% 通过率，坏账率 {pct(sw['same_approval']['base_bad_rate'])}（评分卡）→ {pct(sw['same_approval']['challenger_bad_rate'])}（GBDT）；"
         f"坏账率持平时通过率 +{sw['same_bad_rate']['abs_change'] * 100:.2f} 个百分点"
         + (f"。冠军原始概率 OOT 平均 {pct(rows[('gbdt', 'raw')]['oot_mean_pred'])}、实际 {pct(rows[('gbdt', 'raw')]['oot_actual'])}，"
            f"Valid 上 Platt 校准后 {pct(rows[('gbdt', 'platt')]['oot_mean_pred'])}，再用于单笔 EV 决策。" if rows else "。")]
    if S:
        best = max(S.values(), key=lambda v: v["oot"]["stability"])
        cs = D["d1"]["counts"]["drift_coverage_switch"]
        L += [f"3. **稳定性治理**：{D['n_dropped']} 个漂移特征中 {cs} 个伴随 Train→Valid 缺失率突变（数据源覆盖切换）"
              + ("，漂移以覆盖切换为主" if cs > D["n_dropped"] / 2 else "") + "；"
              f"四种方案中 OOT Gini Stability 最高的是{best['label']}（{f4(best['oot']['stability'])}），模型分 PSI 由基准 "
              f"{f4(S['baseline']['oot']['psi_vs_train'])} 降至最低 {f4(min(v['oot']['psi_vs_train'] for v in S.values()))}"
              + (f"；CSI×SHAP 分级治理在 OOT AUC、Gini Stability 与 PSI 三项上全面优于一刀切剔除（{f4(S['d1_tiered']['oot']['stability'])} vs "
                 f"{f4(S['one_cut']['oot']['stability'])}）" if (S['d1_tiered']['oot']['auc'] >= S['one_cut']['oot']['auc']
                                                                and S['d1_tiered']['oot']['stability'] >= S['one_cut']['oot']['stability']
                                                                and S['d1_tiered']['oot']['psi_vs_train'] <= S['one_cut']['oot']['psi_vs_train']) else "") + "。"]
    if E and "skipped" not in E and "tier1" in cf:
        r0, r1 = E["fairness"]["results"]["tier0/V4_xgb"], E["fairness"]["results"]["tier1/V4_xgb"]
        L += [f"4. **合规与公平**：剔除性别/婚姻/家庭状况并归并残障枚举值后，XGBoost 的性别 DIR（80% 通过率）{r0['disparate_impact_ratio']:.4f} → "
              f"{r1['disparate_impact_ratio']:.4f}，OOT AUC 变化 {sg(E['tiers']['tier1']['models']['V4_xgb']['oot_auc'] - E['tiers']['tier0']['models']['V4_xgb']['oot_auc'])}；"
              f"冠军 {cf['tier1']['champion']} 的 DIR {cf['tier1']['disparate_impact_ratio']:.4f}"
              + (f"；代理检测显示合规特征仍能以 AUC {f4(P['sex_audit_model']['oot_auc'])} 还原性别，但冠军模型分对性别的 AUC 仅 {f4(P['champion_score_sex_auc'])}。" if P else "。")]
    L += ["", "| OOT 逐周 Gini | 冠军 SHAP | Swap-in / Swap-out |", "|---|---|---|",
          "| ![OOT weekly Gini](artifacts/oot_weekly_gini.png) | ![SHAP beeswarm](artifacts/shap_beeswarm.png) | ![Swap heat table](artifacts/swap_heat_table.png) |"]
    return "\n".join(L)


def write_readme_block(block: str, readme: Path) -> None:
    t = readme.read_text(encoding="utf-8")
    a, b = t.index(README_START) + len(README_START), t.index(README_END)
    readme.write_text(t[:a] + "\n" + block + "\n" + t[b:], encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for m in ("smoke", "dev", "full"):
        g.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    mode = ap.parse_args().mode or "full"
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    out = ROOT / "reports" / "risk_modeling_report.md" if mode == "full" else art / "report_preview.md"
    md = build(art, mode)
    check_rendered(md, load_config())
    out.write_text(md, encoding="utf-8")
    print("written", out)
    block = readme_block(art)
    check_rendered(block, load_config())
    if mode == "full":
        write_readme_block(block, ROOT / "README.md")
        print("written", ROOT / "README.md")
    else:
        (art / "readme_block_preview.md").write_text(block, encoding="utf-8")
