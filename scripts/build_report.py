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
from src.reporting.outputs import load as load_outputs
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
TIER_NAME = {"R0": "R0 原版（隔离审计）", "R1": "R1 剔除性别/婚姻", "R2": "R2 主流程", "R3": "R3 再剔除年龄"}
TIER_RULES = {"R0": ("保留（仅隔离审计）", "关闭", "保留"), "R1": ("剔除", "关闭", "保留"), "R2": ("剔除", "开启", "保留"),
              "R3": ("剔除", "开启", "剔除")}
STEP_NAME = {("R0", "R1"): "属性剔除", ("R1", "R2"): "枚举归并", ("R2", "R3"): "年龄剔除"}


def section_e(E: dict[str, Any], sup: dict[str, Any]) -> list[str]:
    """对照 E：受保护属性合规与公平性治理（R0–R3）。数值全部来自 ablation_summary.json 与 report_supplement.json。"""
    L = ["### E. 受保护属性合规与公平性治理（R0–R3 四组对照）", ""]
    if "skipped" in E:
        return L + [f"未执行：{E['skipped']}。", ""]
    fr, order, main = E["fairness"], E["order"], E["main"]
    L += [table(["组别", "性别/婚姻/家庭状况", "残障枚举归并", "年龄类字段", "说明"],
                [[TIER_NAME[t], *TIER_RULES[t], E["tiers"][t]["description"]] for t in order]), "",
          f"- 主流程 {main} 在构建业务特征与初筛之前剔除 {len(E['main_features_dropped'])} 个性别/婚姻/家庭状况相关特征："
          + "、".join(f"`{f}`" for f in E["main_features_dropped"]) + "；`leakage_guard` 在训练前对其做硬拦截。",
          f"- R3 再剔除 {len(E['r3_age_features_dropped'])} 个出生日期/年龄类特征：" + "、".join(f"`{f}`" for f in E["r3_age_features_dropped"]) + "。"
          + (f" R0 的特征表中保留了 " + "、".join(f"`{f}`" for f in E["r0_protected_features_present"]) + "（只在隔离目录中用于审计）。"
             if E["r0_protected_features_present"] else ""),
          f"- {E['note']}主流程冠军为 {E['main_champion']}；四组统一比较 " + "、".join(f"{k}（{v}）" for k, v in E["models"].items()) + "。",
          "- 研究基准的来源：" + _ref_provenance(E["references"])
          + "。完整输入清单见 `artifacts/references/<组别>/manifest.json`；客户级预测只保存在本地，未入库。", "",
          table(["组别", "模型", "入模特征数", "OOT AUC", "OOT KS", "OOT Gini Stability", "OOT 斜率", "模型分 PSI"],
                [[TIER_NAME[t], k, v["n_features"], f4(v["oot_auc"]), f4(v["oot_ks"]), f4(v["oot_stability"]), sg(v["oot_slope_a"]),
                  f4(v["oot_psi_vs_train"])] for t in order for k, v in E["tiers"][t]["models"].items()]), ""]
    groups = list(fr["oot_base_by_group"])
    L += [f"**公平性审计**：OOT 固定通过率 {pct(fr['approval_rate'], 0)}，按 `{fr['audit_column']}`（{fr['source']}）分组。"
          "Disparate Impact Ratio（DIR）= 低通过率组通过率 / 高通过率组通过率，"
          f"四五规则参考线 {fr['di_reference']}。OOT 实际违约率："
          + "、".join(f"{GROUP_NAME.get(g, g)} {pct(v['bad_rate'])}（{v['n']:,} 人）" for g, v in fr["oot_base_by_group"].items()) + "。", "",
          table(["组别", "模型", *[f"{GROUP_NAME.get(g, g)} 通过率" for g in groups], "通过率差（pp）", "DIR",
                 *[f"{GROUP_NAME.get(g, g)} 通过客群坏账率" for g in groups]],
                [[TIER_NAME[t], k, *[pct(r["groups"][g]["approval_rate"]) for g in groups], f"{r['gap_pp']:.2f}", f"{r['disparate_impact_ratio']:.4f}",
                  *[pct(r["groups"][g]["approved_bad_rate"]) for g in groups]]
                 for t in order for k in E["models"] for r in [fr["results"][f"{t}/{k}"]]]), ""]
    cf = (sup.get("champion_fairness") or {}).get("main")
    if cf:
        L += [f"**主流程冠军的公平性**（`report_supplement.json`，由已落盘预测计算，未重训）：{cf['champion']}（{cf['model']}）"
              f"DIR {cf['disparate_impact_ratio']:.4f}、通过率差 {cf['gap_pp']:.2f}pp，低通过率组为 {GROUP_NAME.get(cf['low_group'], cf['low_group'])}。"
              "各组冠军不是同一候选集，因此不做冠军对冠军的跨组比较。", ""]
    di = {key: r["disparate_impact_ratio"] for key, r in fr["results"].items()}
    lines = []
    for k in E["models"]:
        m = {t: E["tiers"][t]["models"][k] for t in order}
        steps = "，".join(f"{STEP_NAME[(a_, b_)]} {sg(m[b_]['oot_auc'] - m[a_]['oot_auc'])}" for a_, b_ in zip(order, order[1:]))
        lines.append(f"{k}：OOT AUC " + " → ".join(f4(m[t]["oot_auc"]) for t in order) + f"（{steps}），DIR "
                     + " → ".join(f"{di[f'{t}/{k}']:.4f}" for t in order))
    chk = (sup.get("scorecard_protected_check") or {}).get("V1")
    same_v1 = all(abs(E["tiers"][t]["models"]["V1"][x] - E["tiers"][main]["models"]["V1"][x]) < 1e-12 for t in order for x in ("oot_auc", "oot_ks"))
    if chk and same_v1 and not chk["protected_in_features"] and not chk["age_in_features"]:
        lines.append(f"V1 四组完全相同，因为其 {chk['n_final']} 个入模变量本就不含性别/婚姻/家庭状况或年龄类特征，剔除候选后筛选结果不变")
    L += ["- 逐步变化（每一步只改变一项规则，组间差异是整条流程的净变化）：" + "；".join(lines) + "。",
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
         table(["切分", "周次", "样本数", "违约率", "有历史申请记录的客户占比", f"平均 `{SP['amount_column']}`", "中位数", *[f"`{t}` 覆盖率" for t in cov]],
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
        rows_ = []
        for k, name in (("V1", "评分卡 V1"), ("V4_xgb", "XGBoost")):
            rows_ += [[f"{name} OOT AUC", f4(b0[f"{k}_auc"]), f4(b1[f"{k}_auc"]), sg(b1[f"{k}_auc"] - b0[f"{k}_auc"])],
                      [f"{name} OOT Gini Stability", f4(b0[f"{k}_stability"]), f4(b1[f"{k}_stability"]), sg(b1[f"{k}_stability"] - b0[f"{k}_stability"])],
                      [f"{name} 性别 DIR", f4(b0[f"{k}_dir"]), f4(b1[f"{k}_dir"]), sg(b1[f"{k}_dir"] - b0[f"{k}_dir"])],
                      [f"{name} 性别通过率差（pp）", f"{b0[f'{k}_gap_pp']:.2f}", f"{b1[f'{k}_gap_pp']:.2f}", f"{b1[f'{k}_gap_pp'] - b0[f'{k}_gap_pp']:+.2f}"]]
        same = [n for k, n in (("V1", "评分卡 V1"), ("V4_xgb", "XGBoost")) if abs(b1[f"{k}_auc"] - b0[f"{k}_auc"]) < 1e-12 and abs(b1[f"{k}_dir"] - b0[f"{k}_dir"]) < 1e-12]
        L += ["", f"**归并前后全量重训复核**（{b0['tier']}：剔除性别/婚姻、未归并；{b1['tier']}：主流程、已归并。两组同一切分、可用性规则与训练函数，"
                  "只差归并；OOT，80% 通过率下的性别 DIR）：", "",
              table(["对象", f"归并前（{b0['tier']}）", f"归并后（{b1['tier']}）", "变化"], rows_), "",
              f"- 闭环结论：发现 {pct(da['share'])} 的残障枚举值 → 归并至 `{rule['merge_into']}` → 全量重训复核：XGBoost OOT AUC "
              f"{sg(b1['V4_xgb_auc'] - b0['V4_xgb_auc'])}、Gini Stability {sg(b1['V4_xgb_stability'] - b0['V4_xgb_stability'])}、"
              f"性别 DIR {f4(b0['V4_xgb_dir'])} → {f4(b1['V4_xgb_dir'])}"
              + (f"；{'、'.join(same)} 的 OOT 指标与性别 DIR 归并前后完全一致" if same else "") + "。"]
    return L + [""]


def section_f(P: dict[str, Any], cfg: dict[str, Any], sup: dict[str, Any]) -> list[str]:
    """性别代理变量检测（07）。数值全部来自 proxy_audit.json。"""
    if not P:
        return []
    m = P["sex_audit_model"]
    L = ["### F. 性别代理变量检测（07）", "",
         f"用 {P['candidate_features']} 个 主流程（R2）合规特征训练审计模型预测性别（{P['label']}；Train 拟合、Valid 早停、OOT 评估）。"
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


LEVEL_DESC = {"old": "旧口径：只把晚于审批日的日期字段置空，记录本身仍参与聚合",
              "applprev_rows": "剔除审批后才创建的历史申请，及其 applprev_2 子记录",
              "full": "再遮罩审批/激活晚于审批日的历史申请结果字段；剔除或遮罩审批所在月之后的征信还款期记录（credit_bureau_a_2 / b_2）",
              "conservative": "再剔除同日/同月与时间缺失或无法解析的记录（保守敏感性）"}
AUDIT_COLS = [("rows_in_cohort", "记录数"), ("rows_kept", "保留"), ("rows_excluded", "剔除"), ("raw_future_rows", "审批后才出现"),
              ("raw_same_day_rows", "同日"), ("raw_time_missing_rows", "时间缺失"), ("masked_result_rows", "结果字段遮罩"),
              ("excluded_parent_missing", "父记录被剔除"), ("raw_active_future_rows", "在贷还款期晚于审批月"),
              ("raw_closed_future_rows", "结清还款期晚于审批月"), ("masked_active_rows_kept", "在贷组遮罩"), ("masked_closed_rows_kept", "结清组遮罩")]


def _n(v: Any) -> str:
    return "-" if v is None or (isinstance(v, float) and v != v) else f"{int(v):,}"


def _ref_provenance(refs_: dict[str, Any]) -> str:
    """研究基准来源：预测哈希 + 代码内容哈希（缓存校验用的就是它）；构建时工作区含未提交修改则如实写明。"""
    out = "；".join(f"{t} 预测哈希 `{m['prediction_hash']}`" for t, m in refs_.items())
    by_code: dict[str, list[str]] = {}
    for t, m in refs_.items():
        by_code.setdefault(m["inputs"]["code_hash"], []).append(t)
    for h, ts in by_code.items():
        shas = {refs_[t]["git_sha"] for t in ts}
        out += f"；{'/'.join(ts)} 的代码内容哈希 `{h}`"
        if len(shas) == 1:
            sha = next(iter(shas))
            if sha.endswith("+dirty"):
                out += f"（构建时工作区为提交 `{sha[:7]}` 加未提交修改，以内容哈希为准；preflight 用它判断基准是否需要重建）"
            elif sha != "unknown":
                out += f"（提交 `{sha[:7]}`）"
    return out


def _availability_deltas(AV: dict[str, Any]) -> dict[str, dict[str, float]]:
    """各模型、各级别相对 old 的 OOT AUC 变化。"""
    res = {(r["level"], r["model"]): r["oot_auc"] for r in AV["results"]}
    models = list(dict.fromkeys(r["model"] for r in AV["results"]))
    return {m: {lv: res[(lv, m)] - res[("old", m)] for lv in AV["levels"] if lv != "old"} for m in models}


def _av_intervals(U: dict[str, Any] | None) -> tuple[list[dict[str, Any]], int | None]:
    """09 对 主流程级别 − old 的配对区间（无则为空）。"""
    fam = ((U or {}).get("families") or {}).get("availability") or {}
    return fam.get("comparisons") or [], (U or {}).get("config", {}).get("main_block_weeks")


def _dl_x(s: dict[str, Any]) -> bool:
    """配对 DeLong 区间是否含 0。"""
    return s["delong"]["ci_low"] <= 0 <= s["delong"]["ci_high"]


def _bb_x(s: dict[str, Any]) -> bool:
    """主块长分块自助区间是否含 0。"""
    return bool(s["block_bootstrap"]["auc"]["crosses_zero"])


def _av_direction(deltas: dict[str, float], U: dict[str, Any] | None) -> str:
    """修正口径后 GBDT 的 OOT AUC 变化方向：not_down = 都没有下降；down = 都下降，且每个模型的两种配对区间都不含 0；
    mixed = 有升有降；weak_down = 都下降，但没有区间或至少一种区间跨零，不足以判断方向。"""
    v = list(deltas.values())
    if all(x >= 0 for x in v):
        return "not_down"
    if any(x >= 0 for x in v):
        return "mixed"
    comps = [s for s in _av_intervals(U)[0] if s["model_a"].split("@")[0] in deltas]
    return "down" if len(comps) == len(deltas) and not any(_dl_x(s) or _bb_x(s) for s in comps) else "weak_down"


_AV_UNCLEAR = {"mixed": "GBDT 的 OOT AUC 有升有降，不能据此判断修正口径的净影响方向。",
               "weak_down": "GBDT 的 OOT AUC 小幅下降，但现有区间不足以判断方向，不能据此认定旧口径的数字偏乐观。"}


def _av_ci_text(U: dict[str, Any] | None) -> str:
    comps, Lb = _av_intervals(U)
    if not comps:
        return "本节没有给出置信区间，这些差异不能解读为修正规则提升或降低了排序能力。"
    out = "配对区间（`09_paired_uncertainty.py`，同一批 OOT 申请）：" + "；".join(
        f"{s['model_a'].split('@')[0]} ΔAUC {sg(s['delong']['delta'])}，DeLong [{f4(s['delong']['ci_low'])}, {f4(s['delong']['ci_high'])}]，"
        f"{Lb} 周分块 [{f4(s['block_bootstrap']['auc']['ci_low'])}, {f4(s['block_bootstrap']['auc']['ci_high'])}]" for s in comps) + "。"
    nm = lambda s: s["model_a"].split("@")[0]  # noqa: E731
    both_x = [nm(s) for s in comps if _dl_x(s) and _bb_x(s)]
    mixed = [f"{nm(s)} 仅{'分块' if _bb_x(s) else ' DeLong '}区间跨零" for s in comps if _dl_x(s) != _bb_x(s)]
    both_ex = [nm(s) for s in comps if not _dl_x(s) and not _bb_x(s)]
    parts = ([("、".join(both_x) + " 的两种区间都跨零")] if both_x else []) + mixed + \
            ([("、".join(both_ex) + " 的两种区间都不含 0")] if both_ex else [])
    tail = ("按较宽、较保守的区间解读，现有证据不足以判断修正规则对排序能力的影响方向。" if not both_ex
            else "其余按较宽、较保守的区间解读，影响方向不确定。" if len(both_ex) < len(comps) else "")
    return out + "；".join(parts) + "。" + tail


def _av_summary_tail(r: dict[tuple[str, str], Any], main: str, U: dict[str, Any] | None) -> str:
    """摘要中可用性一条的结论：按 GBDT 的 OOT AUC 变化方向与配对区间是否跨零分别措辞。"""
    d = {m: r[(main, m)]["oot_auc"] - r[("old", m)]["oot_auc"] for m in ("V2", "V3") if ("old", m) in r}
    comps = _av_intervals(U)[0]
    out = ""
    if comps:
        cross = all(_dl_x(s) or _bb_x(s) for s in comps)
        out = "每个模型至少有一种配对区间跨零（第 3 节）；" if cross else "部分模型的两种配对区间都不含 0（第 3 节）；"
    if not d:
        return out
    way = _av_direction(d, U)
    if way == "not_down":
        return out + "GBDT 的 OOT AUC 没有下降，修正口径没有带来可见的性能损失，但也不能说明带来了提升。"
    return out + ("GBDT 的 OOT AUC 下降，旧口径的数字偏乐观。" if way == "down" else _AV_UNCLEAR[way])


def _availability_reading(AV: dict[str, Any], U: dict[str, Any] | None = None) -> list[str]:
    """可用性对照的解读：V3 参数来源带来的偏向、差异量级与区间，以及审批后记录对 OOT 指标的实际影响。"""
    main, dl = AV["main_level"], _availability_deltas(AV)
    L = []
    if "V3" in dl and "V2" in dl:
        rng = lambda m: f"{sg(min(dl[m].values()))} 到 {sg(max(dl[m].values()))}"          # noqa: E731
        L.append(f"- 解读：V3 的算法参数与 Depth=2 取舍来自 04 在主流程（`{main}`）特征上的调参，固定后套用到各级别，这一比较对 `{main}` 级有利；"
                 f"V2 使用默认参数，没有这一偏向。相对 `old`，各级别的 OOT AUC 变化：V2 {rng('V2')}，V3 {rng('V3')}。" + _av_ci_text(U))
    gb = [m for m in ("V2", "V3") if m in dl]
    if gb and (AV.get("post_decision_payments") or {}).get("by_split"):
        d_main = {m: dl[m][main] for m in gb}
        way = _av_direction(d_main, U)
        if way == "not_down":
            L.append(f"- 下方诊断中的审批后逾期记录与违约强相关，但 `{main}` 级剔除或遮罩审批后记录后，GBDT 的 OOT AUC 没有下降（"
                     + "，".join(f"{m} {sg(v)}" for m, v in d_main.items())
                     + "）：旧口径下审批后才出现的记录整体上没有抬高 OOT 排序指标。这不能说明这些记录在审批时可见，主流程仍按不可见处理。")
        else:
            L.append(f"- `{main}` 级剔除或遮罩审批后记录后，GBDT 的 OOT AUC 变化 "
                     + "，".join(f"{m} {sg(v)}" for m, v in d_main.items())
                     + ("：旧口径下审批后才出现的记录抬高了 OOT 排序指标，旧口径的数字偏乐观。" if way == "down"
                        else "。" + _AV_UNCLEAR[way] + "下方诊断中的审批后逾期记录与违约强相关，但这不能说明它们在审批时可见，主流程仍按不可见处理。"))
    return L


def section_availability(AV: dict[str, Any], U: dict[str, Any] | None = None) -> list[str]:
    """审批时可用性规则与四级别对照（数值全部来自 availability_comparison.json）。"""
    if not AV:
        return []
    main = AV["main_level"]
    L = ["### 审批时可用性规则与对照", "",
         "规则登记在 `configs/feature_availability.yaml`，在原始视图层执行（原始数据 `src_<表>` 只用于审计，特征 SQL 只读处理后的 `raw_<表>`），"
         f"后一级包含前一级。主流程使用 `{main}` 级。", "",
         table(["级别", "规则"], [[f"`{lv}`" + ("（主流程）" if lv == main else ""), LEVEL_DESC.get(lv, "-")] for lv in AV["levels"]]), ""]
    rows = [r for r in AV["audit"] if r["level"] in (main, "conservative")]
    cols = [c for c in AUDIT_COLS if any(r.get(c[0]) is not None and r.get(c[0]) == r.get(c[0]) for r in rows)]
    L += [f"逐表处理计数（`availability_audit.csv`；“审批后才出现”“同日”“时间缺失”是原始计数，与级别无关；剔除与遮罩随级别变化）：", "",
          table(["表", "级别", *[n for _, n in cols]], [[f"`{r['table']}`", f"`{r['level']}`", *[_n(r.get(c)) for c, _ in cols]] for r in rows]), ""]
    res = {(r["level"], r["model"]): r for r in AV["results"]}
    models = list(dict.fromkeys(r["model"] for r in AV["results"]))
    L += [f"冻结算法参数后的重训对照（`retrain_comparison.csv`；{AV['frozen']['note']}）：", "",
          table(["级别", "模型", "特征数", "Valid AUC", "OOT AUC", "OOT KS", "OOT Gini Stability", "OOT 模型分 PSI", "OOT 80% 配额违约数"],
                [[f"`{lv}`", m, r["n_features"], f4(r["valid_auc"]), f4(r["oot_auc"]), f4(r["oot_ks"]), f4(r["oot_stability"]),
                  f4(r["oot_psi_vs_train"]), f"{r['oot_quota80_bads']:,}"] for lv in AV["levels"] for m in models for r in [res[(lv, m)]]]), ""]
    ch = AV.get("n_features_changed_vs_old") or {}
    if ch:
        L += ["- 相对 `old` 级别取值发生变化的特征数：" + "；".join(f"`{lv}` {n} 个" for lv, n in ch.items())
              + "（逐特征、逐切分的变化比例见 `feature_delta_by_split.csv`）。"]
    for m in models:
        a_, b_ = res[("old", m)], res[(main, m)]
        L += [f"- {m}：OOT AUC `old` {f4(a_['oot_auc'])} → `{main}` {f4(b_['oot_auc'])}（{sg(b_['oot_auc'] - a_['oot_auc'])}），"
              f"80% 配额违约数 {a_['oot_quota80_bads']:,} → {b_['oot_quota80_bads']:,}。"]
    L += _availability_reading(AV, U)
    pdp = AV.get("post_decision_payments") or {}
    if "by_split" in pdp:
        dr = pdp["default_rate"]
        L += [f"- 诊断（{pdp['table']}，旧口径下会进入特征）：含“还款年月晚于审批所在月且有逾期天数记录”的申请占比 "
              + "、".join(f"{SPLIT_NAME[k]} {pct(v['share_with_future_dpd_obs'], 1)}" for k, v in pdp["by_split"].items() if k in SPLIT_NAME)
              + f"；其中逾期天数 > 0 的 {int(dr['n_future_dpd_positive']):,} 笔申请违约率 {pct(dr['future_dpd_positive'])}，其余申请 {pct(dr['others'])}。"
              f"{pdp['note']}。"]
    L += ["", "无法按行验证可用性的来源（不做行级过滤，日期字段仍按通用规则置空；结论对这些来源的依赖需另作敏感性分析）：", "",
          table(["来源", "原因"], [[f"`{k}`", v] for k, v in AV["unverified"].items()]), "",
          f"> {AV['old_level_note']}", ""]
    return L


def section_policy_views(po: dict[str, Any]) -> list[str]:
    """三种策略口径与冻结阈值回测（数值全部来自 policy_summary.json 与 policy_thresholds.json）。"""
    fz = po.get("frozen_threshold")
    if not fz:
        return []
    sw80 = next((s_ for s_ in po["swap"] if abs(s_["approval_rate"] - 0.8) < 1e-9), po["swap"][0])
    L = ["### 三种策略口径", "",
         table(["口径", "决策规则何时确定", "执行时是否用到评估期标签", "结果（冠军 vs 评分卡，OOT）"],
               [["固定配额", "OOT 全部分数到齐后，各取低风险 80%", "否（排名只用分数）",
                 f"坏账率 {pct(sw80['same_approval']['base_bad_rate'])} → {pct(sw80['same_approval']['challenger_bad_rate'])}"],
                ["冻结阈值", "只在 Valid 上拟合，之后逐笔按固定阈值执行", "否",
                 (f"通过率 {pct(fz['oot_overall']['lr']['approval_rate'])} → {pct(fz['oot_overall']['gbdt']['approval_rate'])}，坏账率 "
                  f"{pct(fz['oot_overall']['lr']['bad_rate'])} → {pct(fz['oot_overall']['gbdt']['bad_rate'])}") if fz["status"] == "ok" else "不可行"],
                ["事后等坏账率曲线", "用 OOT 标签反查满足目标坏账率的最大通过率", "是（仅作描述）",
                 f"通过率 {pct(sw80['same_bad_rate']['base_approval'])} → {pct(sw80['same_bad_rate']['challenger_approval'])}"]]), ""]
    thr = fz["thresholds"]
    cc = "-" if thr["challenger_cut"] is None else f"{thr['challenger_cut']:.8f}"
    L += ["### 冻结阈值回测", "",
          f"{thr['rule']}。拟合窗口 WEEK_NUM {thr['fit_weeks'][0]}–{thr['fit_weeks'][1]}，{thr['score_scale']}；{thr['tie_policy']}；{thr['min_approved_rule']}。"
          f"完整精度阈值见 `policy_thresholds.json`：评分卡 {thr['base_cut']:.8f}、冠军 {cc}，"
          f"Valid 上的坏账率上限 {pct(thr['target_bad_rate'], 4)}。", ""]
    if fz["status"] != "ok":
        return L + [f"- {fz['note']}。", ""]
    o, d = fz["oot_overall"], fz["delta"]
    L += [table(["模型", "OOT 批准数", "通过率", "批准客群违约笔数", "坏账率", "批准金额", "违约金额"],
                [[n, f"{int(o[k]['approved']):,}", pct(o[k]["approval_rate"]), f"{int(o[k]['bads']):,}", pct(o[k]["bad_rate"], 4),
                  f"{o[k]['approved_amount']:,.0f}", f"{o[k]['default_amount']:,.0f}"] for k, n in (("lr", "评分卡 V1"), ("gbdt", "冠军"))]), "",
          f"- 冠军相对评分卡：通过率 {d['approval_rate_pp']:+.2f} 个百分点，批准数 {d['approved']:+,}，批准客群违约笔数 {d['bads']:+,}，"
          f"坏账率 {d['bad_rate_pp']:+.4f} 个百分点，违约金额 {d['default_amount']:+,.0f}。"
          + ("坏账率更低但违约笔数更多：若风险预算按违约总笔数或损失金额定义，不能只用坏账率下降说明满足预算。" if d["bads"] > 0 and d["bad_rate_pp"] < 0 else ""),
          f"- 逐周（`policy_frozen_weekly.csv`，{fz['n_weeks']} 周）：冠军坏账率高于同周评分卡的周次 "
          + ("、".join(str(w) for w in fz["weeks_exceeding_same_week_baseline"]) or "无")
          + "；超过 Valid 上限的周次：评分卡 " + ("、".join(str(w) for w in fz["weeks_exceeding_valid_limit"]["lr"]) or "无")
          + "，冠军 " + ("、".join(str(w) for w in fz["weeks_exceeding_valid_limit"]["gbdt"]) or "无") + "。整段满足约束不代表逐周满足。",
          f"- 换入 {fz['swap']['swap_in']['n']:,} 笔（坏账率 {pct(fz['swap']['swap_in']['bad_rate'])}）、换出 {fz['swap']['swap_out']['n']:,} 笔"
          f"（坏账率 {pct(fz['swap']['swap_out']['bad_rate'])}）；换入 − 换出 = 净增批准数。",
          f"- {fz['note']}。", ""]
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
    U, CA, PC = {}, {}, pd.DataFrame()
    if (art / "uncertainty_summary.json").exists():
        assert_fresh(art / "uncertainty_summary.json", art / "gbdt_metrics.json", art / "scorecard_metrics.json", art / "policy_summary.json")
        U, PC = load_json(art / "uncertainty_summary.json"), pd.read_csv(art / "paired_comparisons.csv")
    if (art / "calibration_audit.json").exists():
        assert_fresh(art / "calibration_audit.json", art / "gbdt_metrics.json", art / "policy_summary.json")
        CA = load_json(art / "calibration_audit.json")
    B3 = _load_batch3(art)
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
    fam = (U.get("families") or {}).get("models")
    if fam:
        pr, Lb = fam["comparisons"][0], U["config"]["main_block_weeks"]
        q = pr["block_bootstrap"].get("quota_bad_rate")
        cross = [f"{x['model_a']} − {x['model_b']}" for x in fam["comparisons"][1:] if _dl_x(x) or _bb_x(x)]
        L += [f"- 主比较 {pr['model_a']} − {pr['model_b']}（事先指定，第 5 节）：OOT ΔAUC {sg(pr['delong']['delta'])}，DeLong 95% 区间 "
              f"[{f4(pr['delong']['ci_low'])}, {f4(pr['delong']['ci_high'])}]、{Lb} 周分块 [{f4(pr['block_bootstrap']['auc']['ci_low'])}, "
              f"{f4(pr['block_bootstrap']['auc']['ci_high'])}]，{pr['weekly']['weeks_evaluable']} 周中 {pr['weekly']['weeks_a_higher_auc']} 周 AUC 更高"
              + (f"；{pct(U['config']['quota_rate'], 0)} 配额坏账率差 {_pp(q['estimate'])}（[{_pp(q['ci_low'])}, {_pp(q['ci_high'])}]）" if q else "")
              + (f"。探索性对照 {'、'.join(cross)} 至少有一种 ΔAUC 区间跨零，现有证据不足以区分。" if cross else "。")]
    AV = load_json(art / "availability_comparison.json") if (art / "availability_comparison.json").exists() else {}
    if AV:
        r = {(x["level"], x["model"]): x for x in AV["results"]}
        mn_ = AV["main_level"]
        L += [f"- 审批时可用性（第 3 节）：主流程按 `{mn_}` 级规则剔除或遮罩审批后才出现的记录与字段；冻结参数重训对照中，OOT AUC 由旧口径变为 `{mn_}` 口径："
              + "，".join(f"{m} {f4(r[('old', m)]['oot_auc'])} → {f4(r[(mn_, m)]['oot_auc'])}（{sg(r[(mn_, m)]['oot_auc'] - r[('old', m)]['oot_auc'])}）"
                         for m in ("V1", "V2", "V3") if ("old", m) in r)
              + f"。V3 的参数在 `{mn_}` 特征上调得，比较对 `{mn_}` 有利；" + _av_summary_tail(r, mn_, U)]
    sw80 = next((s for s in po["swap"] if abs(s["approval_rate"] - 0.8) < 1e-9), po["swap"][0])
    L += [f"- 策略口径一（固定配额，OOT 内部排名）：通过率固定 {pct(s['approval_rate'], 0)}，坏账率 {pct(s['same_approval']['base_bad_rate'])}（评分卡）→ "
          f"{pct(s['same_approval']['challenger_bad_rate'])}（冠军）（{pp(s['same_approval']['abs_change'])}）。" for s in po["swap"]]
    fz = po.get("frozen_threshold") or {}
    if fz.get("status") == "ok":
        o = fz["oot_overall"]
        L += [f"- 策略口径二（冻结阈值，只在 Valid 拟合、逐笔应用到 OOT）：评分卡通过率 {pct(o['lr']['approval_rate'])}、坏账率 {pct(o['lr']['bad_rate'])}；"
              f"冠军通过率 {pct(o['gbdt']['approval_rate'])}、坏账率 {pct(o['gbdt']['bad_rate'])}（通过率 {fz['delta']['approval_rate_pp']:+.2f} 个百分点，"
              f"批准客群违约笔数 {fz['delta']['bads']:+,}）；{fz['n_weeks']} 个 OOT 周中有 {len(fz['weeks_exceeding_same_week_baseline'])} 周冠军坏账率高于同周评分卡。"]
    L += [f"- 策略口径三（事后等坏账率曲线，使用 OOT 标签，仅作描述）：坏账率锚定评分卡 {pct(sw80['approval_rate'], 0)} 配额水平时，曲线上通过率 "
          f"{pct(sw80['same_bad_rate']['base_approval'])} → {pct(sw80['same_bad_rate']['challenger_approval'])}（{pp(sw80['same_bad_rate']['abs_change'])}）；"
          "这一差距需要事先知道 OOT 标签才能得到，不能当作可执行策略的结果。"]
    E = ab.get("E_compliance_fairness") or {}
    if E and "skipped" not in E:
        k, mn = "V4_xgb", E["main"]
        r0, r1 = E["fairness"]["results"][f"R0/{k}"], E["fairness"]["results"][f"{mn}/{k}"]
        cfm = (sup.get("champion_fairness") or {}).get("main")
        L += [f"- 合规（第 6 节 E）：主流程剔除 {len(E['main_features_dropped'])} 个性别/婚姻/家庭状况相关特征并归并残障枚举值；"
              f"XGBoost OOT AUC {f4(E['tiers']['R0']['models'][k]['oot_auc'])}（R0）→ {f4(E['tiers'][mn]['models'][k]['oot_auc'])}（{mn}），"
              f"OOT {pct(E['fairness']['approval_rate'], 0)} 通过率下性别 DIR {r0['disparate_impact_ratio']:.4f} → {r1['disparate_impact_ratio']:.4f}"
              + (f"；主流程冠军 {cfm['champion']} 的 DIR 为 {cfm['disparate_impact_ratio']:.4f}" if cfm else "") + "。"]
    S = ab["D_drift_governance"].get("schemes")
    if S:
        L += ["- 稳定性治理（第 6 节 D，OOT 事后评估）：" + "；".join(
            f"{v['label']} Gini Stability {f4(v['oot']['stability'])}、PSI {f4(v['oot']['psi_vs_train'])}" for v in S.values()) + "。"]
    L += _batch3_summary(B3)
    cal = po.get("calibration")
    if cal:
        rows = {(r["model"], r["calibrator"]): r for r in cal["metrics"]}
        L += [f"- 校准（第 7 节）：冠军原始概率 OOT 平均 {pct(rows[('gbdt', 'raw')]['oot_mean_pred'])}、实际 {pct(rows[('gbdt', 'raw')]['oot_actual'])}；"
              f"Valid 上拟合的 Platt / Isotonic 校准后 OOT 平均 {pct(rows[('gbdt', 'platt')]['oot_mean_pred'])} / {pct(rows[('gbdt', 'isotonic')]['oot_mean_pred'])}。"]
    cgp = {x["calibrator"]: x for x in CA.get("group_gaps", []) if x["metric"] == "calibration_gap"}
    gcr = {(r["calibrator"], r["group"]): r for r in CA.get("group_calibration", [])}
    if "platt" in cgp:
        a, b = cgp["platt"]["group_a"], cgp["platt"]["group_b"]
        L += [f"- 分群校准（第 7 节）：Platt 校准后 OOT“预测 − 实际” {GROUP_NAME[a]} {_pp(gcr[('platt', a)]['gap'])}、{GROUP_NAME[b]} {_pp(gcr[('platt', b)]['gap'])}"
              f"（组间差 {_pp(cgp['platt']['estimate'])}，{CA['bootstrap']['block_weeks']} 周分块 [{_pp(cgp['platt']['ci_low'])}, {_pp(cgp['platt']['ci_high'])}]）；"
              "三种策略下的分组误拒率与风险拦截率见第 7 节，分组变量只用于事后审计。"]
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
              f"仅在对照 E 的 R3 中剔除；{len(pa['review_not_dropped'])} 个相关/代理变量未剔除，列入人工复核：", "",
              table(["原始列", "复核理由"], [[f"`{k}`", v] for k, v in pa["review_not_dropped"].items()])]
    for r in (cfg.get("compliance") or {}).get("enum_value_remediation") or []:
        L += ["", f"- 合规枚举值归并：原始列 `{r['column']}` 中以 `{r['merge_values_prefix']}` 开头的取值在原始视图层统一归并为 "
                  f"`{r['merge_into']}`（{r['reason']}），所有下游聚合与入模数据口径一致；`leakage_guard` 在 02 与训练前断言任何字符串特征中都不再出现这些取值。"]
    L += [""]
    L += section_availability(AV, U)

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

    L += section_paired(U, PC, cfg)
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
    L += section_rolling(B3, cfg)
    L += section_drift_v2(B3, cfg)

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

    L += section_policy_views(po)
    L += section_calibration(po, s4, champ, _spw_rows(CA, art) is not None)
    L += section_group_audit(CA, art, U)
    neg = _negatives(da, fa, s4, ab, ld, c, champ, art, sup, P, SP, po, B3)
    L += ["## 8. 负结果、权衡与局限", "", *[f"{i}. {t}" for i, t in enumerate(neg, 1)], ""]

    L += section_scoring(_load_scoring(art), champ, load_outputs(art))
    if meta:
        hw = meta["hardware"]
        L += ["## 10. 运行环境", "", f"{hw['platform']}，{hw['cpu_count']} 核，内存 {hw['memory_gb']:.0f} GB，Python {hw['python']}。", "",
              table(["阶段", "耗时(s)", "峰值内存(GB)"], [[k, f"{v['seconds']:.0f}", f"{v['peak_rss_gb']:.1f}"] for k, v in meta["stages"].items()]), ""]
    L += ["## 11. 图表", "", *[f"- `{p.name}`" + (f"（{sm} {ld[sm]['model']}）" if p.name.startswith("shap_") else "")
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


def section_calibration(po: dict[str, Any], s4: dict[str, Any], champ: str, has_spw: bool = False) -> list[str]:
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
          + (f"V3 的 Optuna 最优参数含类别加权 `scale_pos_weight` = {spw:.2f}" + ("，其影响由下文“类别加权对照”单独检验；" if has_spw else "，其影响未单独检验；")
             if champ == "V3" and spw else "")
          + "OOT 期违约率低于 Train。校准曲线见 `calibration_curve.png`。", ""]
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


# ---------------------------------------------------------------- 第 2 批：配对区间（09）与分群校准审计（10）
POLICY_NAME = {"quota": "整段固定配额", "frozen": "冻结阈值", "ev_platt": "单笔 EV（Platt）"}
GROUP_NAME = {"all": "全部", "F": "女（F）", "M": "男（M）", "missing": "缺失"}


def _ci(lo: Any, hi: Any, fmt: Any = f4) -> str:
    return f"[{fmt(lo)}, {fmt(hi)}]"


def _pp(x: Any) -> str:
    return "-" if x is None or x != x else f"{x * 100:+.2f}pp"


def _pv(p: Any, floor: float) -> str:
    return "-" if p is None or p != p else (f"< {floor:g}" if p < floor else f"{p:.4f}")


def _metric_fmt(k: str) -> tuple[Any, Any]:
    """(取值格式, 差值格式)：排序指标 4 位小数，比例用百分数与百分点，笔数取整。"""
    if k in ("auc", "ks"):
        return f4, sg
    if k.endswith("_bads"):
        return (lambda x: f"{x:,.0f}"), (lambda x: f"{x:+,.0f}")
    return (lambda x: pct(x)), _pp


def section_paired(U: dict[str, Any], pc: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """模型差异的配对区间、块长敏感性、逐周胜负与逐周剔除（数值全部来自 uncertainty_summary.json 与 paired_comparisons.csv）。"""
    fam = (U.get("families") or {}).get("models")
    if not fam:
        return []
    c, floor = U["config"], cfg["uncertainty"]["p_display_floor"]
    Lb, comps = c["main_block_weeks"], fam["comparisons"]
    pr = comps[0]
    L = ["### 模型差异的区间与逐周胜负", "",
         f"主比较事先指定为 {pr['model_a']} − {pr['model_b']}，其余为探索性对照，不据此改选冠军。ΔAUC 同时给出配对 DeLong 区间"
         f"（条件于这批申请、假设申请之间独立）与按连续周的移动块自助法区间（块长 {Lb} 周，{c['n_boot']:,} 次；所有模型共用同一批周抽样，先配对求差再取分位数）。"
         "差值一律为 模型 a − 模型 b；冻结阈值保留原阈值，逐周配额保留各周名单，整段固定配额在每个重采样样本内重新排名。"
         f"p 值来自配对 DeLong：主比较单独报告、不做多重比较校正，{len(comps) - 1} 个探索性对照做 Holm 校正。"
         "完整结果见 `paired_comparisons.csv`、`paired_weekly.csv`。", "",
         table(["比较", "类型", "ΔAUC", "DeLong 95% 区间", f"{Lb} 周分块 95% 区间", "p（主比较不校正 / 探索性 Holm）", "ΔKS（分块区间）", "逐周 AUC 胜 / 负", "最差周（ΔAUC）"],
               [[f"{s['model_a']} − {s['model_b']}", "主比较" if s["primary"] else "探索", sg(s["delong"]["delta"]),
                 _ci(s["delong"]["ci_low"], s["delong"]["ci_high"]), _ci(s["block_bootstrap"]["auc"]["ci_low"], s["block_bootstrap"]["auc"]["ci_high"]),
                 _pv(s["delong"]["p_value"] if s["primary"] else s["delong"].get("p_holm"), floor),
                 f"{sg(s['block_bootstrap']['ks']['estimate'])} {_ci(s['block_bootstrap']['ks']['ci_low'], s['block_bootstrap']['ks']['ci_high'])}",
                 f"{s['weekly']['weeks_a_higher_auc']} / {s['weekly']['weeks_a_lower_auc']}",
                 f"{s['weekly']['worst_week']}（{sg(s['weekly']['worst_delta_auc'])}）"] for s in comps]), ""]
    lab = U["metrics"]
    rows = []
    for k, v in pr["block_bootstrap"].items():
        if k in ("auc", "ks"):
            continue
        fv, fd = _metric_fmt(k)
        rows.append([lab[k]["label"], fv(v["value_a"]), fv(v["value_b"]), fd(v["estimate"]), _ci(v["ci_low"], v["ci_high"], fd)])
    L += [f"主比较 {pr['model_a']} − {pr['model_b']} 的策略指标（{Lb} 周分块 95% 区间）：", "",
          table(["指标", pr["model_a"], pr["model_b"], "差值", "95% 区间"], rows), ""]
    s_ = pc[(pc["family"] == "models") & pc["primary"].astype(bool) & (pc["method"] == "week_block_bootstrap")]
    sens = []
    for b, t in s_.groupby("block_weeks"):
        a, q = t[t["metric"] == "auc"].iloc[0], t[t["metric"] == "quota_bad_rate"].iloc[0]
        sens.append([f"{int(b)} 周", _ci(a["ci_low"], a["ci_high"]), _ci(q["ci_low"], q["ci_high"], _pp),
                     f"{int(a['n_valid_resamples']):,} / {int(a['n_failed_resamples'])}"])
    L += ["块长敏感性（主比较）：", "", table(["块长", "ΔAUC 95% 区间", "整段配额坏账率差 95% 区间", "有效 / 失败重采样"], sens), ""]
    lw = pr["leave_one_week_out"]
    L += [f"- 逐周剔除一周（趋势指标不做拼接重采样）：主比较的 ΔGini Stability {sg(lw['d_stability'])}，剔除任一周后在 "
          f"{_ci(lw['d_stability_min'], lw['d_stability_max'], sg)} 之间（{'方向会翻转' if lw['stability_sign_flips'] else '方向不变'}）；"
          f"Δ斜率 {sg(lw['d_slope'])}，范围 {_ci(lw['d_slope_min'], lw['d_slope_max'], sg)}（{'方向会翻转' if lw['slope_sign_flips'] else '方向不变'}）。"]
    if not _dl_x(pr) and not _bb_x(pr):
        L += [f"- 主比较的 ΔAUC 两种区间都不含 0；{pr['weekly']['weeks_evaluable']} 个 OOT 周中 {pr['model_a']} 有 {pr['weekly']['weeks_a_higher_auc']} 周 AUC 更高。"]
    which = lambda s: "两种区间都跨零" if _dl_x(s) and _bb_x(s) else ("仅 DeLong 区间跨零" if _dl_x(s) else "仅分块区间跨零")  # noqa: E731
    cross = [s for s in comps[1:] if _dl_x(s) or _bb_x(s)]
    if cross:
        L += ["- 探索性对照中 ΔAUC 至少一种区间跨零的有：" + "、".join(f"{s['model_a']} − {s['model_b']}（{which(s)}）" for s in cross)
              + "。按较宽的一种解读：现有证据不足以区分两者的排序能力方向，也不等于两者等效。"]
    L += [f"- {n}。" for n in U["notes"][1:4]]
    width = lambda lo, hi: hi - lo  # noqa: E731
    narrow = [s for s in comps if width(s["block_bootstrap"]["auc"]["ci_low"], s["block_bootstrap"]["auc"]["ci_high"])
              < width(s["delong"]["ci_low"], s["delong"]["ci_high"])]
    if narrow:
        L += [f"- 但本次 {len(comps)} 个比较中有 {len(narrow)} 个的 {Lb} 周分块区间反而比 DeLong 区间窄（"
              + "、".join(f"{s['model_a']} − {s['model_b']}" for s in narrow)
              + f"）：OOT 只有 {pr['weekly']['weeks_evaluable']} 周，按周重采样的独立单位很少，分位数自助区间可能覆盖不足。"
              "两种区间的结论不一致时，以较宽、较保守的一种为准。"]
    L += [""]
    return L


def _spw_rows(CA: dict[str, Any], art: Path) -> pd.DataFrame | None:
    s = (CA.get("scale_pos_weight") or {})
    if "original_spw" not in s or not (art / "calibration_spw.csv").exists():
        return None
    return pd.read_csv(art / "calibration_spw.csv")


def section_group_audit(CA: dict[str, Any], art: Path, U: dict[str, Any]) -> list[str]:
    """分群校准、三种策略下的误拒率 / 风险拦截率、盈亏平衡点附近分段与单位经济、scale_pos_weight 对照（数值来自 10 的产物）。"""
    if not CA:
        return []
    champ, bs = CA["champion"], CA["bootstrap"]
    L = ["### 分群校准、误拒率与阈值附近损益", "",
         "符号：违约为正类、拒绝为“预测正类”。误拒率 = P(拒绝 | 未违约, 组)，风险拦截率 = P(拒绝 | 违约, 组)。"
         f"比例区间为 Wilson 区间（假设申请之间独立），组间差值区间为 {bs['block_weeks']} 周移动块自助法（{bs['n_boot']:,} 次，整段固定配额在重采样内重新排名）。"
         "分组列只用于事后审计，不进入任何特征、模型、校准器或阈值；群体差异是模型诊断，不能直接推出法律合规结论。", ""]
    if "group_calibration" in CA:
        gc = [r for r in CA["group_calibration"] if r["group"] != "missing" or r["n"] > 0]
        L += [f"**冠军 {champ} 的分群校准**（OOT，`group_calibration.csv`）：", "",
              table(["校准", "组", "申请数", "违约数", "实际违约率（95% 区间）", "平均预测", "预测 − 实际（分块 95% 区间）", "校准截距", "校准斜率"],
                    [[CAL_NAME[r["calibrator"]], GROUP_NAME.get(r["group"], r["group"]), f"{r['n']:,}", f"{r['events']:,}",
                      f"{pct(r['actual'])} {_ci(r['actual_ci_low'], r['actual_ci_high'], pct)}", pct(r["mean_pred"]),
                      f"{_pp(r['gap'])} {_ci(r['gap_ci_low'], r['gap_ci_high'], _pp)}",
                      "-" if r["calibration_intercept"] is None else _s3(r["calibration_intercept"]),
                      "-" if r["calibration_slope"] is None else f"{r['calibration_slope']:.3f}"] for r in gc]), "",
              "- 校准截距 < 0 表示整体高估；校准斜率 < 1 表示预测过于分散（高风险更高、低风险更低），> 1 表示预测过于集中。"
              "Isotonic 输出为含 0 的阶梯值，logit 变换后不适合估计截距与斜率，不报告。"]
        cg = [g for g in CA["group_gaps"] if g["metric"] == "calibration_gap"]
        if cg:
            L += ["- 组间“预测 − 实际”之差（" + "、".join(f"{GROUP_NAME[g['group_a']]} − {GROUP_NAME[g['group_b']]}" for g in cg[:1]) + "）："
                  + "；".join(f"{CAL_NAME[g['calibrator']]} {_pp(g['estimate'])} {_ci(g['ci_low'], g['ci_high'], _pp)}" for g in cg) + "。"]
        sb = CA.get("same_risk_bins") or {}
        if "bins_compared" in sb:
            L += [f"- 同风险分箱（Platt 概率按 OOT 等频 {sb['n_bins']} 箱，`group_calibration_bins.csv`）：{sb['bins_compared']} 箱中"
                  f"{GROUP_NAME[sb['group_a']]}实际违约率低于{GROUP_NAME[sb['group_b']]}的有 {sb['bins_a_lower_actual']} 箱、高于的 {sb['bins_a_higher_actual']} 箱；"
                  f"若{GROUP_NAME[sb['group_a']]}在每箱内的违约率与{GROUP_NAME[sb['group_b']]}相同，应有 {sb['expected_events_a_at_b_rates']:,.1f} 笔违约，"
                  f"实际 {sb['observed_events_a']:,} 笔（实际 / 预期 {sb['observed_to_expected_a']:.3f}）。"]
    wo = CA["weekly_overprediction"]
    L += [f"- 逐周（`calibration_weekly.csv`）：{wo['n_weeks']} 个 OOT 周中平均预测高于实际的周数，未校准 {wo['raw']} 周、Platt {wo['platt']} 周、Isotonic {wo['isotonic']} 周。", ""]
    if (art / "group_error_rates.csv").exists():
        er = pd.read_csv(art / "group_error_rates.csv")
        qr = U.get("config", {}).get("quota_rate")
        pn = lambda p: POLICY_NAME[p] + (f" {pct(qr, 0)}" if p == "quota" and qr else "")  # noqa: E731
        L += ["**三种策略下的分组误拒率与风险拦截率**（`group_error_rates.csv`）：", "",
              table(["策略", "模型", "组", "申请数（未违约 / 违约）", "通过率", "误拒率（95% 区间）", "风险拦截率（95% 区间）"],
                    [[pn(r.policy), r.model, GROUP_NAME.get(r.group, r.group), f"{r.n:,}（{r.n_good:,} / {r.n_bad:,}）", pct(r.approval_rate),
                      f"{pct(r.false_reject_rate)} {_ci(r.false_reject_ci_low, r.false_reject_ci_high, pct)}",
                      f"{pct(r.risk_capture_rate)} {_ci(r.risk_capture_ci_low, r.risk_capture_ci_high, pct)}"]
                     for r in er.itertuples() if r.group != "all"]), ""]
        gp = pd.DataFrame([g for g in CA["group_gaps"] if g["metric"] != "calibration_gap"])
        if len(gp):
            rows = []
            for (pol, m), t in gp.groupby(["policy", "model"], sort=False):
                d = t.set_index("metric")
                ga, gb = d.iloc[0]["group_a"], d.iloc[0]["group_b"]
                rows.append([pn(pol), m, f"{GROUP_NAME[ga]} − {GROUP_NAME[gb]}"]
                            + [f"{_pp(d.loc[k, 'estimate'])} {_ci(d.loc[k, 'ci_low'], d.loc[k, 'ci_high'], _pp)}"
                               for k in ("approval_rate", "false_reject_rate", "risk_capture_rate")]
                            + [f"{d.loc['disparate_impact_ratio', 'estimate']:.4f}"])
            L += ["组间差值（分块 95% 区间）：", "",
                  table(["策略", "模型", "差值方向", "通过率差", "误拒率差", "风险拦截率差", "DIR"], rows), ""]
    bands = CA.get("breakeven_bands") or []
    if bands:
        L += [f"**盈亏平衡点附近**（冠军 Platt 概率，p* = {pct(CA['p_star'])}；分段在看结果之前按 p* 的倍数写入配置，`breakeven_bands.csv`）：", "",
              table(["分段", "EV 决策", "申请数", "违约数", "平均预测（Platt / Isotonic）", "实际违约率（95% 区间）", "金额加权实际违约率", "全部批准时的模拟利润", "每笔模拟利润"],
                    [[b["band"], "批准" if b["ev_decision"] == "approve" else "拒绝", f"{b['n']:,}", f"{b['events']:,}",
                      f"{pct(b['mean_pred_platt'])} / {pct(b['mean_pred_isotonic'])}", f"{pct(b['actual'])} {_ci(b['actual_ci_low'], b['actual_ci_high'], pct)}",
                      pct(b["amount_weighted_actual"]), f"{b['profit_if_approved']:,.0f}", f"{b['profit_per_application']:,.0f}"] for b in bands]), ""]
        L += _band_reading(bands, CA["p_star"])
    eco = CA.get("policy_economics") or []
    if eco:
        qr = U.get("config", {}).get("quota_rate")
        L += ["**三种策略的单位经济**（`policy_economics.csv`；利润以数据集金额单位表示，利率、LGD、EAD 为人工假设，未计资金与运营成本）：", "",
              table(["策略", "模型", "批准数", "通过率", "违约笔数", "坏账率", "批准金额", "利息收入", "违约损失", "模拟利润", "每申请利润", "每批准利润"],
                    [[POLICY_NAME[e["policy"]] + (f" {pct(qr, 0)}" if e["policy"] == "quota" and qr else ""), e["model"], f"{e['approved']:,}", pct(e["approval_rate"]),
                      f"{e['bads']:,}", pct(e["bad_rate"]), f"{e['approved_amount']:,.0f}", f"{e['interest_income']:,.0f}", f"{e['loss']:,.0f}",
                      f"{e['profit']:,.0f}", f"{e['profit_per_application']:,.0f}", f"{e['profit_per_approved']:,.0f}"] for e in eco]), "",
              "- 样本均为历史已放款申请，被拒申请的真实结局缺失，模拟利润不能代表完整申请池的实际净新增收益。", ""]
    sp = _spw_rows(CA, art)
    if sp is not None:
        s = CA["scale_pos_weight"]
        L += [f"**类别加权对照**（`calibration_spw.csv`）：固定冠军 {s['champion']} 的 {s['features']} 个特征与其余参数，只改 `scale_pos_weight`"
              f"（{s['original_spw']:.4f} → {s['reference_spw']:g}），两次重训；original 与 04 落盘预测的最大绝对差 {s['reproduction_max_abs_diff_oot']:.1e}。", "",
              table(["scale_pos_weight", "校准", "OOT AUC", "Train 平均预测 / 实际", "OOT 平均预测 / 实际", "OOT Brier", "OOT ECE（等频）", "校准截距", "校准斜率"],
                    [[f"{r.scale_pos_weight:.4f}", CAL_NAME[r.calibrator], f4(r.oot_auc), f"{pct(r.train_mean_pred)} / {pct(r.train_actual)}",
                      f"{pct(r.oot_mean_pred)} / {pct(r.oot_actual)}", f"{r.oot_brier:.5f}", f4(r.oot_ece_quantile),
                      "-" if r.oot_calibration_intercept != r.oot_calibration_intercept else _s3(r.oot_calibration_intercept),
                      "-" if r.oot_calibration_slope != r.oot_calibration_slope else f"{r.oot_calibration_slope:.3f}"] for r in sp.itertuples()]), ""]
        L += _spw_reading(sp)
    return L


def _s3(x: float) -> str:
    """带符号三位小数；先舍入再加 0.0，避免显示 -0.000。"""
    return f"{round(float(x), 3) + 0.0:+.3f}"


def _band_reading(bands: list[dict[str, Any]], p_star: float) -> list[str]:
    """盈亏平衡分段的解读：Platt 是否逐段高估、EV 决策与“全部批准时模拟利润”符号不一致的分段。"""
    over = sum(b["mean_pred_platt"] > b["actual"] for b in bands)
    rej_pos = [b for b in bands if b["ev_decision"] == "reject" and b["profit_if_approved"] > 0]
    app_neg = [b for b in bands if b["ev_decision"] == "approve" and b["profit_if_approved"] < 0]
    desc = lambda b: (f"{b['band']}（实际违约率 {pct(b['actual'])} {_ci(b['actual_ci_low'], b['actual_ci_high'], pct)}，"  # noqa: E731
                      + ("区间含 p*" if b["actual_ci_low"] <= p_star <= b["actual_ci_high"] else "区间不含 p*") + "）")
    out = [f"- {len(bands)} 个分段中 Platt 平均预测高于实际违约率的有 {over} 个。"
           + ("EV 拒绝、但全部批准时模拟利润为正的分段：" + "；".join(desc(b) for b in rej_pos) + "。" if rej_pos else "EV 拒绝的分段全部批准时模拟利润都不为正。")
           + ("EV 批准、但模拟利润为负的分段：" + "；".join(desc(b) for b in app_neg) + "。" if app_neg else "EV 批准的分段模拟利润都为正。")]
    if over == len(bands) and rej_pos:
        out[-1] += "Platt 概率在阈值附近也偏高，按 p* 切分的 EV 决策因此略偏保守，会拒掉一部分实际违约率低于 p* 的申请"
        out[-1] += ("；但这些分段的实际违约率区间含 p*，样本不足以支持调整阈值。" if all(b["actual_ci_low"] <= p_star <= b["actual_ci_high"] for b in rej_pos) else "。")
    return out + [""]


def _spw_reading(sp: pd.DataFrame) -> list[str]:
    raw = sp[sp["calibrator"] == "raw"].set_index("variant")
    pl = sp[sp["calibrator"] == "platt"].set_index("variant")
    o, r = raw.loc["original"], raw.loc["reference"]
    gap_o, gap_r = o["train_mean_pred"] - o["train_actual"], r["train_mean_pred"] - r["train_actual"]
    txt = (f"- 未校准概率：Train 平均预测 {pct(o['train_mean_pred'])} → {pct(r['train_mean_pred'])}（实际 {pct(o['train_actual'])}），"
           f"OOT 平均预测 {pct(o['oot_mean_pred'])} → {pct(r['oot_mean_pred'])}（实际 {pct(o['oot_actual'])}）。")
    if abs(gap_r) < abs(gap_o) / 2:
        txt += "去掉类别加权后 Train 上的高估大部分消失，训练集上的高估主要来自类别加权；"
    else:
        txt += "去掉类别加权后 Train 上仍有明显高估，类别加权只能解释其中一部分；"
    if r["oot_mean_pred"] > r["oot_actual"]:
        txt += "不加权时 OOT 上仍然高估，与 Train→OOT 违约率下降同时出现，这部分不能归因于类别加权。"
    txt += (f"Platt 校准后两者 OOT 平均预测分别为 {pct(pl.loc['original', 'oot_mean_pred'])}、{pct(pl.loc['reference', 'oot_mean_pred'])}，"
            f"OOT AUC 分别为 {f4(o['oot_auc'])}、{f4(r['oot_auc'])}。")
    return [txt, ""]


def _batch2_negatives(art: Path) -> list[str]:
    """第 2 批（09 配对区间、10 分群校准）带来的负结果与权衡；对应产物不存在时不输出。"""
    out = []
    if (art / "uncertainty_summary.json").exists():
        U = load_json(art / "uncertainty_summary.json")
        comps = U["families"]["models"]["comparisons"]
        cross = [x for x in comps[1:] if _dl_x(x) or _bb_x(x)]
        if cross:
            out.append("模型差异的区间（第 5 节）：" + "；".join(
                f"{x['model_a']} − {x['model_b']} ΔAUC {sg(x['delong']['delta'])}（DeLong [{f4(x['delong']['ci_low'])}, {f4(x['delong']['ci_high'])}]，"
                f"{U['config']['main_block_weeks']} 周分块 [{f4(x['block_bootstrap']['auc']['ci_low'])}, {f4(x['block_bootstrap']['auc']['ci_high'])}]）" for x in cross)
                + "，至少一种区间跨零，这些对照在 OOT 上不能可靠区分；若用 OOT 上的小差异改选冠军，等于把 OOT 用于决策。")
        pr, Lb = comps[0], U["config"]["main_block_weeks"]
        bb = pr["block_bootstrap"]
        if "frozen_bads" in bb and bb["frozen_bads"]["estimate"] > 0:
            a_, r_, q = bb["frozen_approval_rate"], bb["frozen_bad_rate"], bb["frozen_bads"]
            out.append(f"冻结阈值下 {pr['model_a']} 相对 {pr['model_b']}（{Lb} 周分块 95% 区间）：通过率 {_pp(a_['estimate'])} [{_pp(a_['ci_low'])}, {_pp(a_['ci_high'])}]，"
                       f"坏账率 {_pp(r_['estimate'])} [{_pp(r_['ci_low'])}, {_pp(r_['ci_high'])}]，批准客群违约笔数 {q['estimate']:+,.0f} "
                       f"[{q['ci_low']:+,.0f}, {q['ci_high']:+,.0f}]。若风险预算按违约总笔数定义，冻结阈值方案需要另设笔数约束。")
    if (art / "calibration_audit.json").exists():
        CA = load_json(art / "calibration_audit.json")
        cg = {x["calibrator"]: x for x in CA.get("group_gaps", []) if x["metric"] == "calibration_gap"}
        g = {(r["calibrator"], r["group"]): r for r in CA.get("group_calibration", [])}
        if "platt" in cg and ("platt", cg["platt"]["group_a"]) in g:
            a, b = cg["platt"]["group_a"], cg["platt"]["group_b"]
            txt = (f"分群校准（第 7 节）：Platt 校准后 OOT“预测 − 实际” {GROUP_NAME[a]} {_pp(g[('platt', a)]['gap'])}、{GROUP_NAME[b]} {_pp(g[('platt', b)]['gap'])}，"
                   f"组间差 {_pp(cg['platt']['estimate'])}（分块 [{_pp(cg['platt']['ci_low'])}, {_pp(cg['platt']['ci_high'])}]）")
            txt += ("，区间不含 0：总体校准良好掩盖了组间的系统性差异。" if not (cg["platt"]["ci_low"] <= 0 <= cg["platt"]["ci_high"])
                    else "，区间跨零，现有证据不足以确认组间校准差异。")
            sb = CA.get("same_risk_bins") or {}
            if "observed_to_expected_a" in sb and sb["observed_to_expected_a"] is not None:
                txt += (f"同风险分箱内，{GROUP_NAME[sb['group_a']]}的实际违约笔数为按{GROUP_NAME[sb['group_b']]}箱内违约率推算值的 "
                        f"{sb['observed_to_expected_a']:.3f} 倍。这是模型诊断；分组变量不回流到模型或阈值，也不能据此推出法律合规结论。")
            out.append(txt)
        rc = [x for x in CA.get("group_gaps", []) if x["metric"] == "risk_capture_rate" and x["ci_low"] is not None
              and not (x["ci_low"] <= 0 <= x["ci_high"])]
        if rc:
            out.append("风险拦截率的组间差（违约者被拒绝的比例）在以下策略下区间不含 0：" + "；".join(
                f"{POLICY_NAME[x['policy']]} {x['model']} {GROUP_NAME[x['group_a']]} − {GROUP_NAME[x['group_b']]} {_pp(x['estimate'])} "
                f"[{_pp(x['ci_low'])}, {_pp(x['ci_high'])}]" for x in rc) + "。单个 DIR 接近 1 不能概括这些差异。")
        sp = _spw_rows(CA, art)
        if sp is not None:
            raw = sp[sp["calibrator"] == "raw"].set_index("variant")
            o, r = raw.loc["original"], raw.loc["reference"]
            txt = (f"类别加权对照：`scale_pos_weight` {CA['scale_pos_weight']['original_spw']:.4f} → {CA['scale_pos_weight']['reference_spw']:g} 使未校准概率的 "
                   f"Train 平均预测 {pct(o['train_mean_pred'])} → {pct(r['train_mean_pred'])}（实际 {pct(o['train_actual'])}）、OOT 平均预测 "
                   f"{pct(o['oot_mean_pred'])} → {pct(r['oot_mean_pred'])}（实际 {pct(o['oot_actual'])}），OOT AUC {f4(o['oot_auc'])} → {f4(r['oot_auc'])}。")
            main_src = abs(r["train_mean_pred"] - r["train_actual"]) < abs(o["train_mean_pred"] - o["train_actual"]) / 2
            txt += "类别加权是 Train 上高估的主要来源；" if main_src else "类别加权只解释 Train 上高估的一部分；"
            txt += ("不加权时 OOT 仍高估，这部分与 Train→OOT 违约率下降同时出现，需要单独的校准或重校准处理。" if r["oot_mean_pred"] > r["oot_actual"]
                    else "不加权时 OOT 不再高估。")
            if r["oot_auc"] > o["oot_auc"]:
                txt += "不加权的 OOT AUC 反而更高；调参只在 Valid 上比较 AUC，这一差异属于事后观察，不据此改选参数。"
            out.append(txt)
    return out


def _negatives(da: dict[str, Any], fa: dict[str, Any], s4: dict[str, Any], ab: dict[str, Any], ld: dict[str, Any],
               c: dict[str, Any], champ: str, art: Path, sup: dict[str, Any], P: dict[str, Any], SP: dict[str, Any],
               po: dict[str, Any], B3: dict[str, Any] | None = None) -> list[str]:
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
    sp = da["splits"]
    txt = (f"对照 B 是两个评估协议的描述性比较：随机分层留出 AUC {f4(B['stratified_random']['oot']['auc'])}，真时间 OOT "
           f"{f4(B['week_num_oot']['oot']['auc'])}（随机 − 真时间 {sg(rt['auc'])}）。两者的训练样本量、客群组成、时间分布与特征选择路径都不同，"
           "这个差值不能用来证明有无时间穿越；是否穿越由第 3 节的审批时可用性规则与未来记录注入测试判断。真时间切分暴露的是分布漂移"
           f"（模型分 PSI {f4(B['week_num_oot']['oot']['psi_vs_train'])} vs 随机 {f4(B['stratified_random']['oot']['psi_vs_train'])}）。"
           f"OOT 期违约率 {pct(sp['oot']['bad_rate'])} 低于 Train {pct(sp['train']['bad_rate'])}；")
    lr_up = [k for k in ("V0", "V1") if k in ld and ld[k]["oot_auc"] > ld[k]["train_auc"]]
    if lr_up:
        txt += "评分卡 " + "、".join(f"{k} 的 OOT AUC 高于 Train（{f4(ld[k]['oot_auc'])} vs {f4(ld[k]['train_auc'])}）" for k in lr_up) + "，"
    if all(r["oot_auc"] > r["valid_auc"] for r in ld.values()):
        txt += "所有模型的 OOT AUC 都高于 Valid；"
    if SP:
        ss, cov = SP["splits"], SP["table_coverage"]
        up = [r for r in SP["champion_top5"] if r["univariate_auc"]["oot"] > r["univariate_auc"]["train"]]
        moved = [(t, v) for t, v in cov.items() if abs(v["oot"] - v["train"]) >= 0.10]
        txt += (f"同期的数据形态（`split_profile_audit.json`）：违约率 {pct(ss['train']['bad_rate'])} → {pct(ss['valid']['bad_rate'])} → "
                f"{pct(ss['oot']['bad_rate'])}；有历史申请记录的客户占比 {pct(ss['train']['repeat_borrower_share'], 1)} → "
                f"{pct(ss['valid']['repeat_borrower_share'], 1)} → {pct(ss['oot']['repeat_borrower_share'], 1)}"
                + ("；副表覆盖率显著变化：" + "、".join(f"`{t}` {pct(v['train'], 1)} → {pct(v['oot'], 1)}" for t, v in moved) if moved else "")
                + f"；冠军 Top 5 特征中 {len(up)} 个在 OOT 上的单变量 AUC 高于 Train"
                + ("（" + "、".join(f"`{r['feature']}` {f4(r['univariate_auc']['train'])} → {f4(r['univariate_auc']['oot'])}" for r in up) + "）" if up else ""))
        dm = [r for r in SP["champion_top5"] if r["missing_rate"]["train"] - r["missing_rate"]["oot"] >= 0.05]
        txt += (("；缺失率下降 ≥ 5 个百分点的有 " + "、".join(f"`{r['feature']}` {pct(r['missing_rate']['train'], 1)} → {pct(r['missing_rate']['oot'], 1)}" for r in dm))
                if dm else "") + "。"
        if len(up) >= 3:
            txt += "后期客群的信息覆盖更完整、核心特征单变量区分度更高，与 OOT 绝对指标偏高同时出现；这是描述性关联，不是因果归因。"
    neg.append(txt)

    if (art / "availability_comparison.json").exists():
        AV_ = load_json(art / "availability_comparison.json")
        mn_, dl, pdp = AV_["main_level"], _availability_deltas(AV_), AV_.get("post_decision_payments") or {}
        txt = (f"审批时可用性（第 3 节）：按 `{mn_}` 级规则剔除或遮罩审批后才出现的记录后，冻结参数重训的 OOT AUC 变化为 "
               + "、".join(f"{m} {sg(v[mn_])}" for m, v in dl.items()) + "。")
        gb = {m: dl[m][mn_] for m in ("V2", "V3") if m in dl}
        U_av = load_json(art / "uncertainty_summary.json") if (art / "uncertainty_summary.json").exists() else None
        if "by_split" in pdp and gb:
            bs, dr = pdp["by_split"], pdp["default_rate"]
            lead = (f"审批后才出现逾期记录的申请违约率 {pct(dr['future_dpd_positive'])}（其余 {pct(dr['others'])}），且含这类记录的申请占比 "
                    f"Train {pct(bs['train']['share_with_future_dpd_obs'], 1)}、OOT {pct(bs['oot']['share_with_future_dpd_obs'], 1)}，"
                    "看上去可能抬高 OOT 指标；")
            way = _av_direction(gb, U_av)
            txt += lead + ("但剔除后 GBDT 的 OOT AUC 没有下降，这一推测不成立。修正的价值在于口径正确，而不是指标变化。" if way == "not_down"
                           else "剔除后 GBDT 的 OOT AUC 下降，旧口径的 OOT 数字偏乐观。" if way == "down"
                           else "但剔除后 " + _AV_UNCLEAR[way] + "修正的价值在于口径正确，而不是指标变化。")
        txt += f"另有 {len(AV_['unverified'])} 个来源（征信主表、税务表与静态快照，见第 3 节）仍无法按行验证可用性。"
        neg.append(txt)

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
        mn = E["main"]
        t = {k: E["tiers"][k]["models"]["V4_xgb"] for k in E["order"]}
        fr = E["fairness"]["results"]
        base = E["fairness"]["oot_base_by_group"]
        lo = fr[f"{mn}/V4_xgb"]["low_group"]
        hi = fr[f"{mn}/V4_xgb"]["high_group"]
        neg.append(f"合规权衡（对照 E，XGBoost，OOT AUC）：属性剔除 {sg(t['R1']['oot_auc'] - t['R0']['oot_auc'])}、枚举归并 {sg(t[mn]['oot_auc'] - t['R1']['oot_auc'])}、"
                   f"再剔除年龄类特征 {sg(t['R3']['oot_auc'] - t[mn]['oot_auc'])}；80% 通过率下性别通过率差 "
                   + " → ".join(f"{fr[f'{x}/V4_xgb']['gap_pp']:.2f}" for x in E["order"]) + " 个百分点（R0 → R1 → R2 → R3）。"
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
                   + f" 共 {ia['disability_all']['n']:,} 人（全样本 {pct(ia['disability_all']['share'])}），已归并至 `{ia['rule']['merge_into']}` 并全量重训"
                   f"（{b0['tier']} → {b1['tier']}）：XGBoost OOT AUC {sg(b1['V4_xgb_auc'] - b0['V4_xgb_auc'])}、Gini Stability "
                   f"{sg(b1['V4_xgb_stability'] - b0['V4_xgb_stability'])}、性别 DIR {f4(b0['V4_xgb_dir'])} → {f4(b1['V4_xgb_dir'])}。")
    cal = po.get("calibration")
    if cal:
        g = cal["prior_shift"]["gbdt"]
        rows = {(r["model"], r["calibrator"]): r for r in cal["metrics"]}
        best = min(("platt", "isotonic"), key=lambda n: rows[("gbdt", n)]["oot_ece_quantile"])
        neg.append(f"概率校准：冠军原始概率在 Train 上已高估（{pct(g['train_mean_pred'])} vs {pct(g['train_actual'])}），OOT 上更甚（{pct(g['oot_mean_pred'])} vs "
                   f"{pct(g['oot_actual'])}），不能直接当违约概率用于定价或 EV 决策；Valid 上拟合的 {CAL_NAME[best]} 校准使 OOT ECE（等频）"
                   f"{f4(rows[('gbdt', 'raw')]['oot_ece_quantile'])} → {f4(rows[('gbdt', best)]['oot_ece_quantile'])}。"
                   f"但 Valid 违约率 {pct(g['valid_actual'])} 与 OOT {pct(g['oot_actual'])} 仍不同，校准器本身也会随先验继续漂移，上线后需定期重校准。")
    neg += _batch2_negatives(art)
    neg += _batch3_negatives(B3 or {})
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


def _readme_primary(art: Path) -> str:
    """README 结论 1 的补充：事先指定主比较的 ΔAUC 区间（来自 09）。"""
    if not (art / "uncertainty_summary.json").exists():
        return ""
    U = load_json(art / "uncertainty_summary.json")
    pr, Lb = U["families"]["models"]["comparisons"][0], U["config"]["main_block_weeks"]
    return (f"；事先指定的主比较 {pr['model_a']} − {pr['model_b']}：OOT ΔAUC {sg(pr['delong']['delta'])}，配对 DeLong 95% 区间 "
            f"[{f4(pr['delong']['ci_low'])}, {f4(pr['delong']['ci_high'])}]、{Lb} 周分块 [{f4(pr['block_bootstrap']['auc']['ci_low'])}, "
            f"{f4(pr['block_bootstrap']['auc']['ci_high'])}]")


def _readme_frozen(po: dict[str, Any]) -> str:
    """README 结论 2 的补充：可预先执行的冻结阈值结果（只在 Valid 拟合，逐笔应用到 OOT）。"""
    fz = po.get("frozen_threshold") or {}
    if fz.get("status") != "ok":
        return ""
    o = fz["oot_overall"]
    return (f"；冻结阈值（只在 Valid 拟合、逐笔执行）下通过率 {pct(o['lr']['approval_rate'])} → {pct(o['gbdt']['approval_rate'])}、"
            f"坏账率 {pct(o['lr']['bad_rate'])} → {pct(o['gbdt']['bad_rate'])}，批准客群违约笔数 {fz['delta']['bads']:+,}")


def _readme_rolling(art: Path) -> str:
    """README 结论 1 的补充：多时间窗口向前回放的主比较（来自 11）。"""
    B = _load_batch3(art)
    if "RS" not in B:
        return ""
    pr = B["RS"]["primary_lag0"]
    p0 = B["RP"][B["RP"]["lag_weeks"] == 0].set_index("fold")
    n_pos = sum(1 for f in pr["folds"] if p0.loc[f, "delong_delta_auc"] > 0)
    return (f"；向前回放的 {len(pr['folds'])} 个开发折中冠军外层 AUC 高于 V1 的有 {n_pos} 折（DeLong 区间下限 > 0 的 "
            f"{pr['folds_ci_excludes_zero_positive']} 折，平均 ΔAUC {sg(pr['mean_delta_auc'])}）")


def _readme_drift_v2(art: Path) -> str:
    """README 结论 3 的补充：新版漂移消融（来自 12）对“分级治理优于一刀切”的限定。"""
    B = _load_batch3(art)
    if "DS" not in B:
        return ""
    dsn = B["DS"]["decisions"]
    ok = [a for a in ("D1", "D2", "D3", "D4", "D5") if dsn[a]["acceptable_stability_improvement"]]
    c = _d3_vs_d4(dsn)
    txt = "；多时间窗口消融（报告第 6 节 H）中" + ("满足事先规定可接受范围的组为 " + "、".join(_acceptable_short(a, dsn) for a in ok) if ok else "没有一个组在事先规定的可接受范围内改善稳定性")
    if c:
        txt += f"，同数量放回时按重要度挑选相对随机保留的 {c['mean']}，{c['count'].split('；')[0]}"
    return txt


# ---------------- 第 4 批：离线评分包与评分回放（13）、模型说明书 ----------------
KIND_NAME = {"lgb": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost"}
OUT_NAME = {"v1_pd": "V1 概率", "v1_points": "V1 分数", "champion_pd_raw": "冠军原始概率", "champion_pd_platt": "冠军 Platt 概率"}


def _e(x: float) -> str:
    return f"{x:.1e}"


def _load_scoring(art: Path) -> dict[str, Any]:
    p = art / "scoring_replay.json"
    if not p.exists():
        return {}
    assert_fresh(p, art / "gbdt_metrics.json", art / "policy_summary.json", art / "scorecard_metrics.json", art / "policy_thresholds.json")
    return load_json(p)


def _outputs_basis(man: dict[str, Any] | None) -> str:
    """CSV 摘要是生成时登记的，还是从已复核提交事后登记的。"""
    ph = [e for e in (man or {"files": {}})["files"].values() if e["basis"] == "post_hoc"]
    if not ph:
        return "摘要由 `scripts/run_stage.py` 在各阶段结束时登记。"
    commits = "、".join(f"`{c[:7]}`" for c in sorted({e["commit"] for e in ph}))
    return (f"{'本次全部' if len(ph) == len(man['files']) else '其中部分'} CSV 的摘要是事后核验登记：取自提交 {commits} 中的文件内容，不是生成时的记录；"
            "之后重跑的阶段由 `scripts/run_stage.py` 在结束时登记。")


def section_scoring(S: dict[str, Any], champ: str, outputs: dict[str, Any] | None = None) -> list[str]:
    if not S:
        return []
    pk, ck, dr, rp, rb, ra = S["package"], S["checks"], S["decision_replay_full_oot"], S["replay"], S["robustness"], S["rank_average_batch_dependence"]
    ch, th, cal = pk["champion"], pk["thresholds"], pk["calibration"]
    L = ["## 9. 离线评分包与评分回放（`13_scoring_replay.py`）", "",
         "评分包只含训练流水线已经拟合好的对象，导出前逐值核对，之后只从评分包目录重新加载并逐行打分；评分包与模型文件只保存在本地，不入库。", "",
         table(["内容", "说明"], [
             ["输入", f"{pk['n_input_features']} 个特征（数值 {pk['n_numeric']}、类别 {pk['n_categorical']}），按清单校验类型；{pk['input_boundary']}"],
             ["评分卡 V1", f"{pk['scorecard_features']} 个入模特征的分箱边界、类别排序、WOE、缺失归箱，LR 系数与截距，PDO 刻度"],
             [f"冠军 {ch['key']}", f"{KIND_NAME.get(ch['kind'], ch['kind'])} 模型文件，最佳迭代 {ch['best_iter']} 轮，{ch['n_features']} 个特征，类别编码字典"],
             ["校准", f"Platt（只在 Valid 上拟合，作用于冠军原始概率）：斜率 {cal['slope']:.4f}、截距 {cal['intercept']:.4f}"],
             ["冻结阈值", (f"评分卡 {th['base_cut']:.8f}、冠军 {th['challenger_cut']:.8f}（原始概率，score <= 阈值即批准；拟合窗口 WEEK_NUM "
                          f"{th['fit_weeks'][0]}–{th['fit_weeks'][1]}）") if th.get("challenger_cut") is not None else "不可行，评分包不输出批准决策"],
             ["规则与配置", f"审批时可用性规则 `{pk['provenance']['availability_level']}` 级；配置、规则、特征分组、阈值与模型文件的内容哈希写入 manifest"],
             *([["完整性", f"冻结阈值与 Platt 参数放在单独的交付清单 delivery.json 中，加载时先核对交付清单摘要（`{S['integrity']['delivery_sha256'][:16]}…`，"
                          f"登记在 `scoring_replay.json`）、包版本、manifest 摘要与 {len(S['integrity']['files_sha256_16'])} 个模型文件的 SHA-256，任一不符即拒绝加载"]]
               if S.get("integrity") else [])]), "",
         f"- 导出前核对：评分卡用 03 的代码在 Train 上重拟合，概率最大绝对差 {_e(ck['V1_refit_max_abs_diff_pd'])}、分数 {_e(ck['V1_refit_max_abs_diff_points'])}；"
         f"落盘冠军模型的 OOT 预测与 04 阶段相差 {_e(ck['champion_saved_model_max_abs_diff_oot'])}；Platt 的 OOT 平均概率与 06 阶段相差 {_e(ck['platt_oot_mean_diff_vs_06'])}。"]
    if dr.get("equal") is not None:
        L += [f"- 冻结阈值决策重放（OOT 全部 {dr['n_oot']:,} 笔，只用评分包）：评分卡批准 {dr['lr_approved_package']:,} 笔（06 阶段 {dr['lr_approved_06']:,}），"
              f"冠军批准 {dr['gbdt_approved_package']:,} 笔（06 阶段 {dr['gbdt_approved_06']:,}），{'完全一致' if dr['equal'] else '不一致'}。"]
    cols = list(OUT_NAME)
    rows = [[name, f"{n:,}", *[_e(blk["max_abs_diff"].get(c, float("nan"))) for c in cols], str(sum(blk.get("decision_disagreements", {}).values()))]
            for name, n, blk in (("评分包批量打分 vs 训练流水线预测", rp["sample_rows"], rp["batch_vs_pipeline"]),
                                 ("逐行单独打分（字典输入） vs 批量打分", rp["single_rows"], rp["single_vs_batch"]),
                                 ("打乱批次顺序 vs 批量打分", rp["sample_rows"], rp["shuffled_vs_batch"]),
                                 ("边界样本：评分包 vs 训练对象", rb["rows"], {"max_abs_diff": rb["max_abs_diff_vs_training_objects"]}))]
    L += ["", f"固定样本：OOT {rp['weeks']} 周内按周等量抽取 {rp['sample_rows']:,} 笔，其中前 {rp['single_rows']} 笔逐行单独打分。", "",
          table(["比较", "笔数", *[f"最大绝对差：{OUT_NAME[c]}" for c in cols], "批准决策不一致"], rows), "",
          f"- 边界样本：{rb['categorical_features_set_unseen']} 个类别特征取训练时未见过的值（前一半样本），{rb['numeric_cells_set_missing']:,} 个数值单元格置空，"
          f"评分包与训练对象的处理一致；缺少输入特征时{'报错' if rb['missing_column_raises'] else '未报错'}，数值列出现非数值时{'报错' if rb['non_numeric_value_raises'] else '未报错'}。",
          f"- 速度（本机，仅供参考）：批量约 {rp['batch_rows_per_second']:,.0f} 笔/秒，逐行单独打分约 {rp['single_row_ms']:.0f} 毫秒/笔。"]
    if ra:
        L += [f"- 批次内百分位秩平均（{'、'.join(ra['members'])}，即 V4_rank_avg）依赖批次构成：同样 {ra['shared_rows']:,} 笔申请分别放进两个 {ra['batch_rows']:,} 笔的批次，"
              f"秩平均最大相差 {ra['rank_avg_max_abs_diff_shared']:.4f}，{pct(ra['quota'], 0)} 配额下有 {ra['quota_decision_flips_shared']} 笔的批准决策改变；"
              f"评分包逐行打分在两个批次中的最大差为 {_e(max(ra['package_max_abs_diff_shared'].values()))}。秩平均只适合作批次排序对照，不放进逐行评分包。"]
    tam = (S.get("integrity") or {}).get("tamper_rejected") or {}
    if tam:
        L += [f"- 篡改测试（在评分包副本上）：评分卡截距 +0.1、改阈值、改校准、改编码字典、改树模型文件、改模型元数据、改清单版本、登记摘要错误，"
              f"共 {len(tam)} 项，{'全部在解析模型文件、打分之前被拒绝' if all(tam.values()) else '有未被拦截的项'}。"]
    L += ["- 报告溯源：结论摘要、核心表格、README 结论区块与模型说明书中的关键数字登记了来源文件与键、模型、切分、策略、单位与小数位"
          "（`src/reporting/claims.py`）；门禁从产物重新取值、渲染后到指定行列或标签处核对，并对本报告注入“互换模型”“Valid 值填入 OOT 列”"
          "“相对变化写成百分点”三类错误，确认都能检出；逐项结果写入 `report_provenance.json`。",
          "- 输入清单：每个产物在生成时记录配置、可用性规则、原始数据内容、共享代码与所属阶段脚本的摘要（`_meta.lineage`）；门禁读取这些已记录的清单"
          "与当前输入比对，不按当前文件重新签发。配置、规则、原始数据或代码改变而产物没有重新生成时，门禁失败；复用未改动的阶段不受影响。",
          "- CSV 摘要：每个 CSV 产物的 SHA-256、所属阶段与运行编号登记在 `artifacts/manifest/outputs.json`；门禁只读这份清单，文件缺失、没有登记或内容不同都会失败，"
          "并把配对统计与向前回放的 CSV 和同阶段 JSON 逐项核对。" + _outputs_basis(outputs), ""]
    return L


def model_card(art: Path, mode: str) -> str:
    """模型说明书：用途与边界、数据、输入、性能与不确定性、校准与阈值、公平性审计、稳定性、局限、评分包与复现。数字全部来自产物。"""
    j = {f: load_json(art / f"{f}.json") for f in FILES}
    da, fa, s4, ab, po = j["data_audit"], j["feature_audit"], j["gbdt_metrics"], j["ablation_summary"], j["policy_summary"]
    sup = load_json(art / SUPPLEMENT)
    champ = s4["champion"]
    ld = {r["version"]: r for r in ab["C_ladder"]["rows"]}
    c, v1 = ld[champ], ld["V1"]
    S, B3 = _load_scoring(art), _load_batch3(art)
    U = load_json(art / "uncertainty_summary.json") if (art / "uncertainty_summary.json").exists() else {}
    CA = load_json(art / "calibration_audit.json") if (art / "calibration_audit.json").exists() else {}
    sp = da["split_protocol"]
    L = ["# 模型说明书：跨周期消费信贷违约风险模型", ""]
    if mode != "full":
        L += [f"> ⚠️ **{mode} 预览，不是正式结果**。", ""]
    L += ["## 用途与边界", "",
          f"- 模型：冠军 {champ}（{c['model']}）给出违约概率，评分卡 V1（WOE + LR，PDO 刻度）作为可解释基线；两者都在 Train 上拟合，早停、调参与冠军选择只用 Valid。",
          "- 用途：研究与作品集展示中的离线批量评分、策略仿真与稳定性分析。不是经过业务、法律与风险管理审批的生产审批模型。",
          "- 样本只含历史上已放款的申请，被拒申请没有标签；放宽阈值后新增客群的真实违约率无法从本数据确认（拒绝推断偏差）。", "",
          "## 数据与切分", "",
          f"- Home Credit - Credit Risk Model Stability（2024），{da['sample']['rows']:,} 笔申请，{da['sample']['weeks']} 周，整体违约率 {pct(da['base']['bad_rate'])}。",
          "- 按 `WEEK_NUM` 升序切分：" + "；".join(f"{SPLIT_NAME[k]} {v['weeks'][0]}–{v['weeks'][1]} 周 {v['n']:,} 笔、违约率 {pct(v['bad_rate'])}"
                                                 for k, v in da["splits"].items()) + "。",
          f"- 时间列（`WEEK_NUM`、`MONTH`、`date_decision`）不入模；日期一律转为相对审批日的天数；审批后才出现的记录与字段按 `{(S.get('package') or {}).get('provenance', {}).get('availability_level', 'full')}` 级规则剔除或遮罩。", ""]
    pa = fa.get("protected_attribute_audit")
    if S:
        pk = S["package"]
        L += ["## 输入", "", f"- {pk['n_input_features']} 个特征（数值 {pk['n_numeric']}、类别 {pk['n_categorical']}）；评分卡使用其中 {pk['scorecard_features']} 个，"
              f"冠军使用 {pk['champion']['n_features']} 个。{pk['input_boundary']}。"]
        if pa:
            L += [f"- 性别、婚姻 / 家庭状况相关的 {len(pa['raw_columns_dropped'])} 个原始列在构建特征前剔除（共 {len(pa['features_dropped'])} 个特征）；"
                  "收入类型中的残障枚举值归并为 OTHER；年龄类特征保留。"]
        L += [""]
    L += ["## 性能（OOT = WEEK_NUM ≥ " + str(sp["valid_max_week"] + 1) + "）", "",
          table(["模型", "AUC", "KS", "Gini Stability", "逐周 Gini 斜率"],
                [[f"评分卡 V1", f4(v1["oot_auc"]), f4(v1["oot_ks"]), f4(v1["oot_stability"]), sg(v1["oot_slope_a"])],
                 [f"冠军 {champ}", f4(c["oot_auc"]), f4(c["oot_ks"]), f4(c["oot_stability"]), sg(c["oot_slope_a"])]]), ""]
    fam = (U.get("families") or {}).get("models")
    if fam:
        pr = fam["comparisons"][0]
        L += [f"- 事先指定的主比较 {pr['model_a']} − {pr['model_b']}：OOT ΔAUC {sg(pr['delong']['delta'])}，DeLong 95% 区间 "
              f"[{f4(pr['delong']['ci_low'])}, {f4(pr['delong']['ci_high'])}]，{pr['weekly']['weeks_evaluable']} 周中 {pr['weekly']['weeks_a_higher_auc']} 周 AUC 更高。"]
    if "RS" in B3:
        pr3 = B3["RS"]["primary_lag0"]
        p0 = B3["RP"][B3["RP"]["lag_weeks"] == 0].set_index("fold")
        n_pos = sum(1 for f in pr3["folds"] if p0.loc[f, "delong_delta_auc"] > 0)
        L += [f"- 多时间窗口向前回放：{len(pr3['folds'])} 个开发折中冠军外层 AUC 高于 V1 的有 {n_pos} 折，平均 ΔAUC {sg(pr3['mean_delta_auc'])}；"
              "77–91 周已被多次查看，不再是新的盲测。"]
    L += [""]
    cal = po.get("calibration")
    if cal:
        rows = {(r["model"], r["calibrator"]): r for r in cal["metrics"]}
        raw = rows[("gbdt", "raw")]
        off = abs(raw["oot_mean_pred"] - raw["oot_actual"]) > 0.25 * raw["oot_actual"]          # 平均概率偏离实际超过四分之一
        L += ["## 校准与决策阈值", "",
              f"- 冠军原始概率在 OOT 上平均 {pct(raw['oot_mean_pred'])}，实际违约率 {pct(raw['oot_actual'])}"
              + ("，不能直接当违约概率；" if off else "；")
              + f"Valid 上拟合的 Platt 校准后平均 {pct(rows[('gbdt', 'platt')]['oot_mean_pred'])}。违约水平随时间变化，需定期重校准。"]
        fz = po.get("frozen_threshold") or {}
        if fz.get("status") == "ok":
            o = fz["oot_overall"]
            L += [f"- 冻结阈值（只在 Valid 拟合）：评分卡按 {pct(fz['thresholds']['rate'], 0)} 通过率，冠军在评分卡坏账率上限内最大化批准数；OOT 上评分卡通过率 "
                  f"{pct(o['lr']['approval_rate'])}、坏账率 {pct(o['lr']['bad_rate'])}，冠军通过率 {pct(o['gbdt']['approval_rate'])}、坏账率 {pct(o['gbdt']['bad_rate'])}，"
                  f"批准客群违约笔数 {fz['delta']['bads']:+,}。坏账率上限按比例定义，不控制违约总笔数。"]
        L += [""]
    cfm = (sup.get("champion_fairness") or {}).get("main")
    cgp = {x["calibrator"]: x for x in CA.get("group_gaps", []) if x["metric"] == "calibration_gap"}
    if cfm or "platt" in cgp:
        L += ["## 公平性审计（性别列只用于事后审计）", ""]
        if cfm:
            L += [f"- OOT {pct((ab.get('E_compliance_fairness') or {}).get('fairness', {}).get('approval_rate', 0.8), 0)} 通过率下，冠军的性别批准率比（DIR）为 {cfm['disparate_impact_ratio']:.4f}。"]
        if "platt" in cgp:
            g = cgp["platt"]
            L += [f"- Platt 校准后“预测 − 实际”的组间差（{GROUP_NAME.get(g['group_a'], g['group_a'])} − {GROUP_NAME.get(g['group_b'], g['group_b'])}）{_pp(g['estimate'])}，"
                  f"{CA['bootstrap']['block_weeks']} 周分块 95% 区间 [{_pp(g['ci_low'])}, {_pp(g['ci_high'])}]。群体差异不能直接推出法律合规结论。"]
        L += [""]
    D = ab["D_drift_governance"]
    L += ["## 稳定性与漂移", "", f"- 冠军 OOT 逐周 Gini 斜率 {sg(c['oot_slope_a'])}。"]
    if D.get("n_dropped"):
        nj = ((D.get("d1") or {}).get("counts") or {}).get("drift_coverage_switch")
        if nj is not None:
            L += [f"- Train→Valid 识别出 {D['n_dropped']} 个漂移特征，其中 {nj} 个伴随缺失率突变"
                  + ("，漂移以数据源覆盖切换为主" if nj > D["n_dropped"] / 2 else "") + "（报告第 6 节 D、H）。"]
    if "DS" in B3:
        dsn = B3["DS"]["decisions"]
        ok = [a for a in ("D1", "D2", "D3", "D4", "D5") if dsn[a]["acceptable_stability_improvement"]]
        d1 = dsn["D1"]["mean_delta"]
        L += ["- 漂移治理消融（开发折平均，相对全特征）：删除全部漂移特征 ΔAUC " + sg(d1["outer_auc"]) + "、Δ模型分 PSI " + sg(d1["outer_psi_vs_train"])
              + "、ΔGini Stability " + sg(d1["outer_stability"]) + "；" + ("满足事先规定的组为 " + "、".join(_acceptable_short(a, dsn) for a in ok) if ok
                                                                       else "没有一个组满足事先规定的可接受范围") + "。"]
    lim = ["- 违约标签的观察期与回传延迟在数据中没有说明；标签延迟只做了 0 / 4 / 8 / 12 周的假设性敏感性分析。",
           "- 利润与 LGD 等单位经济参数是人工设定的假设，只能用于相对比较。"]
    if "RP" in B3:
        p0 = B3["RP"][B3["RP"]["lag_weeks"] == 0].set_index("fold")
        dev = [f for f in B3["RS"]["primary_lag0"]["folds"] if p0.loc[f, "status"] == "ok"]
        over = [f for f in dev if 2 * max(p0.loc[f, "V1_weeks_over_policy_limit"], p0.loc[f, "champion_weeks_over_policy_limit"]) >= p0.loc[f, "n_weeks"]]
        if over:
            lim.append(f"- 冻结阈值在开发折 {'、'.join(over)} 有一半及以上的周超过策略窗的坏账率上限，上线需要逐周监控与重新拟合规则（报告第 6 节 G）。")
    lim.append("- 评分包从特征表的一行开始打分，不重放原始多表 SQL；线上使用需要同一套特征计算与可用性规则。")
    L += ["", "## 已知局限", "", *lim, ""]
    if S:
        rp, dr = S["replay"], S["decision_replay_full_oot"]
        worst = max(v for blk in ("batch_vs_pipeline", "single_vs_batch", "shuffled_vs_batch") for v in rp[blk]["max_abs_diff"].values())
        L += ["## 评分包与复现", "",
              f"- 评分包（`13_scoring_replay.py` 导出到本地 `{S['package']['dir']}`）：评分卡分箱与系数、冠军模型与编码字典、Platt 参数、冻结阈值、内容哈希；"
              "加载前核对交付清单摘要与每个模型文件的 SHA-256，篡改任一文件、阈值或校准参数都会被拒绝。"
              f"批量、逐行与打乱顺序打分相互之间、以及与训练流水线之间的最大绝对差 {_e(worst)}"
              + (f"；OOT 全部 {dr['n_oot']:,} 笔的冻结阈值决策与 06 阶段{'完全一致' if dr.get('equal') else '不一致'}" if dr.get("equal") is not None else "") + "。",
              "- 复现：`bash scripts/run_all.sh --full`（原始数据见 `scripts/download_instructions.md`）；交付门禁 `python scripts/verify_traceability.py --full`。", ""]
    return "\n".join(L)


README_START, README_END = "<!-- KEY_RESULTS_START -->", "<!-- KEY_RESULTS_END -->"


# ---------------- 第 3 批：多时间窗口向前回放（11）与新版漂移消融矩阵（12） ----------------
FOLD_DESC = {"R": "R（77–91，分开窗口）", "O": "O（原三段切分）"}
ARM_DEF = {"D0": "全特征基准（LightGBM 默认参数，同该折 V2）", "D1": "删除全部漂移特征", "D2": "只删除缺失率突变（覆盖变化）的漂移特征",
           "D3": "删除漂移特征后，从允许保留池按选模窗平均绝对 SHAP 放回前 K 个", "D4": "与 D3 同数量、同来源表构成，随机放回（多种子平均）",
           "D5": "全特征 + 时间衰减加权（gamma 只按选模窗选择）"}


def _wk(lo: Any, hi: Any) -> str:
    return "-" if lo is None or lo != lo else f"{int(lo)}–{int(hi)}"


def _fold_name(f: str) -> str:
    return FOLD_DESC.get(f, f)


def _load_batch3(art: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if (art / "rolling_summary.json").exists():
        assert_fresh(art / "rolling_summary.json", art / "gbdt_metrics.json", art / "policy_summary.json")
        out |= {"RS": load_json(art / "rolling_summary.json"), "RM": pd.read_csv(art / "rolling_metrics.csv"),
                "RP": pd.read_csv(art / "rolling_policy.csv"), "RF": pd.read_csv(art / "rolling_folds.csv")}
    if (art / "drift_factorial_summary.json").exists():
        assert_fresh(art / "drift_factorial_summary.json", art / "rolling_summary.json", art / "ablation_summary.json")
        out |= {"DS": load_json(art / "drift_factorial_summary.json"), "FAC": pd.read_csv(art / "drift_factorial_v2.csv"),
                "SO": pd.read_csv(art / "drift_segment_outcomes.csv"), "DEC": pd.read_csv(art / "drift_decomposition.csv")}
    return out


def _ext(r: Any) -> str:
    parts = [f"{n}窗 +{int(r[f'{k}_extended_weeks'])} 周" for k, n in (("select", "选模"), ("calib", "校准"), ("policy", "策略"))
             if r[f"{k}_extended_weeks"] and r[f"{k}_extended_weeks"] == r[f"{k}_extended_weeks"]]
    return "；".join(parts) or "-"


def section_rolling(B: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    if "RS" not in B:
        return []
    RS, met, pol, fo = B["RS"], B["RM"], B["RP"], B["RF"]
    c, pr = RS["config"], RS["primary_lag0"]
    dev = pr["folds"]
    f0 = fo[fo["lag_weeks"] == 0].set_index("fold")
    m0, p0 = met[met["lag_weeks"] == 0], pol[pol["lag_weeks"] == 0].set_index("fold")
    order = [f for f in dev] + [f for f in ("R", "O") if f in p0.index]
    L = ["### G. 多时间窗口向前回放与标签延迟敏感性（`11_rolling_backtest.py`）", "",
         "每折从外层回放起点往回依次排出 策略拟合窗 → 校准窗 → 选模窗 → 训练窗（从最早一周开始），四段互不重叠："
         "特征初筛与高 IV 拦截、评分卡分箱、类别编码和模型拟合只用训练窗；早停、Depth=2 取舍、Optuna 调参与冠军选择只用选模窗"
         f"（冠军 = 选模窗 Gini Stability 最高的 GBDT，候选为 V2 与折内调参的 V3，每折 {c['optuna_trials']} 轮）；Platt 校准只在校准窗拟合；"
         f"冻结阈值只在策略窗拟合（V1 取 {pct(c['frozen_rate'], 0)} 通过率，冠军在 V1 坏账率上限内最大化批准数）；外层回放只做事后评估。"
         f"窗口违约数少于 {c['min_window_events']:,} 笔时，按事先规定把该窗口起点逐周前移，训练窗短于 {c['min_train_weeks']} 周则该折记为不可估计。",
         "",
         f"开发折为 {'、'.join(dev)}，结论只看这些折。R 用分开的窗口回放 77–91，O 是原三段切分（Valid 一段同时承担选模、校准与策略拟合）；"
         "77–91 已在此前分析中被多次查看，R、O 只是历史复查，不是新的盲测。每折的周次、样本数与违约数见 `rolling_folds.csv`。", "",
         table(["折", "训练窗", "选模窗", "校准窗", "策略窗", "外层回放", "外层申请数 / 违约数", "按规则扩窗"],
               [[_fold_name(f), _wk(r["train_start"], r["train_end"]), _wk(r["select_start"], r["select_end"]),
                 _wk(r["calib_start"], r["calib_end"]), _wk(r["policy_start"], r["policy_end"]), _wk(r["outer_start"], r["outer_end"]),
                 f"{int(r['outer_rows']):,} / {int(r['outer_events']):,}", _ext(r)] for f, r in f0.loc[[x for x in order if x in f0.index]].iterrows()]), ""]
    ck = RS["checks"]
    L += [f"- 折内代码核对（折 O）：初筛后的特征清单与主流程{'相同' if ck['O_screening_equals_main'] else '不同'}；V1、V2 预测与主流程的最大绝对差分别为 "
          f"{ck['O_V1_max_abs_diff']:.1e}、{ck['O_V2_max_abs_diff']:.1e}；用同一套代码在 Valid 上重拟合的冻结阈值"
          f"{'与 06 阶段相同' if ck['O_frozen_cuts_equal_main'] else '与 06 阶段不同'}。", ""]

    def auc(f: str, mdl: str) -> str:
        t = m0[(m0["fold"] == f) & (m0["model"] == mdl)]
        return f4(t["outer_auc"].iloc[0]) if len(t) else "-"

    rows = []
    for f in order:
        p = p0.loc[f]
        ch = p["champion"]
        st = {k: m0[(m0["fold"] == f) & (m0["model"] == k)]["outer_stability"].iloc[0] for k in ("V1", ch)}
        rows.append([_fold_name(f), ch, auc(f, "V1"), auc(f, "V2"), auc(f, "V3"),
                     f"{sg(p['delong_delta_auc'])} {_ci(p['delong_ci_low'], p['delong_ci_high'])}",
                     f"{int(p['weeks_champion_higher_gini'])} / {int(p['n_weeks'])}", f"{f4(st['V1'])} / {f4(st[ch])}"])
    L += ["**排序能力（lag = 0，外层回放）**：", "",
          table(["折", "冠军", "V1 AUC", "V2 AUC", "V3 AUC", "冠军 − V1 ΔAUC（DeLong 95% 区间）", "逐周 Gini 冠军更高 / 周数", "Gini Stability V1 / 冠军"], rows), "",
          "> 折 O 的 V2、V3 与冠军来自主流程（04 阶段，冠军在 V2、V3、XGBoost、CatBoost 中选择）；其他折只在 V2 与折内调参的 V3 中选择。", ""]
    rows = []
    for f in order:
        p = p0.loc[f]
        mc = m0[(m0["fold"] == f) & m0["is_champion"]].iloc[0]
        if p["status"] != "ok":
            rows.append([_fold_name(f), f"{pct(mc['outer_platt_mean_pred'])} / {pct(mc['outer_actual'])}", "不可行", "-", "-", "-", "-", "-"])
            continue
        rows.append([_fold_name(f), f"{pct(mc['outer_platt_mean_pred'])} / {pct(mc['outer_actual'])}",
                     pct(p["V1_approval_rate"]), pct(p["champion_approval_rate"]), f"{p['approval_delta_pp']:+.2f}pp",
                     f"{pct(p['V1_bad_rate'])} / {pct(p['champion_bad_rate'])}", f"{int(p['bads_delta']):+,}" if p["bads_delta"] else "0",
                     f"{int(p['V1_weeks_over_policy_limit'])} / {int(p['champion_weeks_over_policy_limit'])}（共 {int(p['n_weeks'])} 周）"])
    L += ["**校准与冻结阈值（lag = 0，外层回放）**：", "",
          table(["折", "冠军 Platt 平均预测 / 实际", "V1 冻结通过率", "冠军冻结通过率", "通过率差（冠军 − V1）", "坏账率 V1 / 冠军",
                 "违约笔数差（冠军 − V1）", "坏账率超过策略窗上限的周数 V1 / 冠军"], rows), ""]
    lt = RS["lag_sensitivity"]
    lp = c.get("lag_protocol") or {}
    L += [f"**假设性标签延迟（开发折平均；lag > 0 只比较不调参的 V1 与 V2）**：label_available_at = 决策周 + lag，所有拟合窗只用决策周 < 外层起点 − lag 的申请。"
          + (f"时间口径为“{lp['label']}”：训练、选模、校准与策略拟合都在外层起点回顾性完成，lag 只改变历史数据的可用截点；"
             "不模拟逐阶段按真实日期部署（例如 lag 较大时训练窗末周的标签要到选模窗之后才可见）。" if lp else "")
          + "lag 只是敏感性假设，不代表数据集真实的违约观察期与回传延迟。", "",
          table(["lag（周）", "可估计折", "V1 平均外层 AUC", "V2 平均外层 AUC", "V2 Platt 平均预测 − 实际", "V1 冻结通过率 − 目标"],
                [[str(x["lag_weeks"]), "、".join(x["folds"]), f4(x["V1"]["mean_outer_auc"]), f4(x["V2"]["mean_outer_auc"]),
                  _pp(x["V2"]["mean_platt_gap_pp"] / 100), _pp(x["V1_frozen_mean_approval_gap_pp"] / 100)] for x in lt]), ""]
    L += _rolling_reading(RS, m0, p0, dev, cfg, pol)
    return L


def _lag_spread(pol: pd.DataFrame, dev: list[str], lag: int) -> str:
    """各开发折 V1 冻结通过率偏离目标的范围（lag 0 与最长 lag），平均值会掩盖折间方向不同。"""
    def rng(L: int) -> pd.Series:
        t = pol[(pol["lag_weeks"] == L) & pol["fold"].isin(dev) & (pol["status"] == "ok")]
        return t["approval_gap_vs_target_V1_pp"]
    a, b = rng(0), rng(lag)
    if not len(a) or not len(b):
        return ""
    return (f"逐折看，V1 冻结通过率偏离目标在 lag 0 为 {a.min():+.2f}pp 到 {a.max():+.2f}pp，lag {lag} 为 {b.min():+.2f}pp 到 {b.max():+.2f}pp"
            + ("，各折偏离方向不同，平均值会掩盖折间差异。" if b.min() < 0 < b.max() else "。"))


def _rolling_reading(RS: dict[str, Any], m0: pd.DataFrame, p0: pd.DataFrame, dev: list[str], cfg: dict[str, Any],
                     pol_all: pd.DataFrame) -> list[str]:
    pr, out = RS["primary_lag0"], []
    n_pos = sum(1 for f in dev if p0.loc[f, "delong_delta_auc"] > 0)
    out.append(f"- 主比较（事先指定）：{len(dev)} 个开发折中冠军外层 AUC 高于 V1 的有 {n_pos} 折，DeLong 区间下限 > 0 的有 {pr['folds_ci_excludes_zero_positive']} 折，"
               f"平均 ΔAUC {sg(pr['mean_delta_auc'])}。" + ("单个时间窗口得到的“GBDT 优于评分卡”在各开发折上方向一致。" if n_pos == len(dev) else "方向在各折之间不一致。"))
    good = []
    for f in dev:
        t = m0[(m0["fold"] == f) & m0["model"].isin(["V2", "V3"])].set_index("model")
        if {"V2", "V3"} <= set(t.index):
            good.append(t["outer_auc"].idxmax() == p0.loc[f, "champion"])
    if good:
        champs = "、".join(f"{f} {p0.loc[f, 'champion']}" for f in dev)
        out.append(f"- 冠军选择：选模窗按 Gini Stability 选出的 GBDT，在外层 AUC 上也是两者中较高者的有 {sum(good)} / {len(good)} 折；各折冠军：{champs}。")
    ok = [f for f in dev if p0.loc[f, "status"] == "ok"]
    if ok:
        v1 = p0.loc[ok, "V1_approval_rate"]
        dpos = [f for f in ok if p0.loc[f, "bads_delta"] > 0]
        out.append(f"- 冻结阈值：V1 阈值在策略窗按 {pct(RS['config']['frozen_rate'], 0)} 通过率拟合，外层实际通过率在 {pct(v1.min())} 到 {pct(v1.max())} 之间；"
                   f"冠军相对 V1 的通过率差在 {p0.loc[ok, 'approval_delta_pp'].min():+.2f}pp 到 {p0.loc[ok, 'approval_delta_pp'].max():+.2f}pp 之间。"
                   + (f"批准客群违约笔数增加的折：{'、'.join(dpos)}（坏账率上限按比例定义，批准更多时违约笔数可以增加）。" if dpos else "各开发折冠军的批准客群违约笔数都不多于 V1。"))
        over = [f for f in ok if 2 * max(p0.loc[f, "V1_weeks_over_policy_limit"], p0.loc[f, "champion_weeks_over_policy_limit"]) >= p0.loc[f, "n_weeks"]]
        if over:
            out.append("- 冻结阈值的坏账率上限：外层逐周检查，坏账率超过策略窗上限的周数达到一半及以上的折："
                       + "；".join(f"{f}（V1 {int(p0.loc[f, 'V1_weeks_over_policy_limit'])} / {int(p0.loc[f, 'n_weeks'])} 周、冠军 "
                                  f"{int(p0.loc[f, 'champion_weeks_over_policy_limit'])} / {int(p0.loc[f, 'n_weeks'])} 周）" for f in over)
                       + "。V1 与冠军在同一折同时超限：阈值冻结后不随整体违约水平调整，比例上限在外层不一定守得住。")
    mc = m0[m0["is_champion"] & m0["fold"].isin(dev)].set_index("fold")
    if len(mc):
        gap = (mc["outer_platt_mean_pred"] - mc["outer_actual"]).abs()
        w = gap.idxmax()
        out.append(f"- 校准：Platt 只在校准窗（{RS['config']['window_weeks']['calib']} 周）拟合，开发折中外层平均预测与实际相差最大的是 {w} 折"
                   f"（{pct(mc.loc[w, 'outer_platt_mean_pred'])} vs {pct(mc.loc[w, 'outer_actual'])}）；校准窗到外层的违约水平变化会直接传到概率上，上线后需定期重校准。")
    rvo = RS.get("review_vs_original") or {}
    if "champion_outer_auc" in rvo:
        a, g = rvo["champion_outer_auc"], rvo.get("champion_platt_gap_pp", {})
        out.append(f"- 同一 77–91 上，分开窗口（R，冠军 {rvo['champions']['R']}）与原三段切分（O，冠军 {rvo['champions']['O']}）：冠军 AUC {f4(a['R'])} vs {f4(a['O'])}，"
                   f"Platt 平均预测 − 实际 {_pp(g.get('R', float('nan')) / 100)} vs {_pp(g.get('O', float('nan')) / 100)}。两者的训练截止周、调参窗口与冠军候选都不同，"
                   "差别混合了训练历史长度与协议本身，不能只归因于“分开窗口”。")
    lt = RS["lag_sensitivity"]
    if len(lt) > 1:
        z = lt[-1]["change_vs_lag0"]
        out.append(f"- 标签延迟：lag {lt[-1]['lag_weeks']} 周相对 lag 0，开发折平均外层 AUC 变化 V1 {sg(z['V1_mean_outer_auc'])}、V2 {sg(z['V2_mean_outer_auc'])}，"
                   f"V2 Platt 平均预测 − 实际变化 {_pp(z['V2_mean_platt_gap_pp'] / 100)}，V1 冻结通过率偏离目标的变化 {_pp(z['V1_frozen_mean_approval_gap_pp'] / 100)}。"
                   + _lag_spread(pol_all, dev, lt[-1]["lag_weeks"]) + "延迟越长，拟合窗离外层越远；变化的方向与幅度只对这些假设成立。")
    out += [f"- {n}。" for n in RS["notes"]]
    return out + [""]


def section_drift_v2(B: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    if "DS" not in B:
        return []
    DS, fac, so, dec = B["DS"], B["FAC"], B["SO"], B["DEC"]
    c, dev, info, dsn = DS["config"], DS["development_folds"], DS["fold_info"], DS["decisions"]
    acc = c["acceptable"]
    L = ["### H. 漂移治理拆解：新版消融矩阵 D0–D5（`12_drift_factorial.py`）", "",
         "每折沿用 G 节的折定义与折内特征，全部组使用 LightGBM 默认参数，只改变入模特征或训练样本权重。漂移判定与对照 D 相同，但只看该折 训练窗 → 选模窗："
         f"CSI > {c['csi_threshold']} 或选模窗任一周 PSI > {c['weekly_psi_threshold']}。编号与对照 D 的 D1 / D2 无关。", "",
         table(["组", "定义"], [[k, v] for k, v in ARM_DEF.items()]), "",
         f"允许保留池 = 漂移特征 − 缺失率突变的 − 系统时间戳派生的；K = 对照 D 的分级规则在该折保留的数量（重要度排名位于前 {pct(1 - cfg['ablation']['d1_low_importance_share'], 0)}），"
         f"D3 与 D4 因此保留同样多的漂移特征，用来区分“保留多少”与“怎样选”。D4 重复 {c['d4_seeds']} 个种子。"
         f"事先规定的可接受范围（开发折平均，相对 D0）：模型分 PSI 下降，且 AUC 损失不超过 {c['acceptable']['max_auc_loss']}、Gini Stability 损失不超过 {acc['max_stability_loss']}。", ""]
    if "O" in DS["checks"]:
        o = DS["checks"]["O"]
        L += [f"- 核对（折 O，即原三段切分）：漂移特征集合{'与' if o['drift_set_equal'] else '不同于'}对照 D 相同；D3 放回的特征{'与' if o['D3_equals_old_d1_kept'] else '不同于'}对照 D 分级治理保留的相同；"
              "D0、D1" + ("、D3" if "D3_auc_diff" in o else "") + ("、D5" if "D5_auc_diff" in o else "") + " 的 OOT AUC 与对照 D 对应方案的差为 0。", ""]
    L += ["**各折漂移规模**：", "",
          table(["折", "入模特征", "漂移特征", "其中缺失率突变", "允许保留池", "K", "D5 选中 gamma"],
                [[_fold_name(f), str(v["n_features"]), str(v["n_drift"]), str(v["n_coverage_jump"]), str(v["n_retain_pool"]), str(v["K"]), f"{v['gamma_selected']:g}"]
                 for f, v in info.items()]), ""]
    rows = []
    for a in ("D1", "D2", "D3", "D4", "D5"):
        md = dsn[a]["mean_delta"]
        nf = fac[(fac["family"] == a) & fac["fold"].isin(dev)]["n_features"]
        rows.append([a, f"{int(nf.min())}–{int(nf.max())}" if nf.min() != nf.max() else str(int(nf.min())), sg(md["outer_auc"]), sg(md["outer_ks"]),
                     sg(md["outer_stability"]), sg(md["outer_slope_a"]), sg(md["outer_psi_vs_train"]), f"{md['outer_platt_brier']:+.5f}",
                     _pp(md["fixed_cut_bad_rate"]), f"{dsn[a]['folds_psi_down']} / {len(dsn[a]['folds'])}", "是" if dsn[a]["acceptable_stability_improvement"] else "否"])
    L += ["**开发折平均变化（相对 D0；D4 先在种子内平均）**：策略窗阈值 = 各组用自己的分数在策略窗取目标通过率的阈值，冻结后用于外层回放。", "",
          table(["组", "特征数（各折）", "ΔAUC", "ΔKS", "ΔGini Stability", "Δ斜率", "Δ模型分 PSI", "ΔBrier（Platt）", "Δ策略窗阈值下坏账率", "PSI 下降的折", "可接受的稳定性改善"], rows), ""]
    rows = []
    for f in dev:
        rows.append([f] + [sg(dsn[a]["per_fold_delta"][f]["outer_auc"]) for a in ("D1", "D2", "D3", "D4", "D5")]
                    + [sg(dsn[a]["per_fold_delta"][f]["outer_stability"]) for a in ("D1", "D3", "D5")])
    L += ["**逐折变化（相对 D0）**：", "",
          table(["折", "ΔAUC D1", "ΔAUC D2", "ΔAUC D3", "ΔAUC D4", "ΔAUC D5", "ΔStability D1", "ΔStability D3", "ΔStability D5"], rows), ""]
    hist = fac[fac["fold"].isin(["R", "O"]) & fac["family"].isin(["D0", "D1", "D2", "D3", "D5"])]
    if len(hist):
        L += ["**历史复查（77–91，不参与可接受性判断）**：", "",
              table(["折", "组", "特征数", "OOT AUC", "Gini Stability", "模型分 PSI"],
                    [[_fold_name(r.fold), r.arm, str(r.n_features), f4(r.outer_auc), f4(r.outer_stability), f4(r.outer_psi_vs_train)] for r in hist.itertuples()]), ""]
    L += _decomp_lines(DS, so, dec, cfg)
    L += _drift_v2_reading(DS, fac)
    return L


def _decomp_lines(DS: dict[str, Any], so: pd.DataFrame, dec: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    d = DS.get("decomposition")
    if not d:
        return []
    lo, hi = d["csi_levels"]
    ct = d["crosstab_coverage_shift_x_observed_level"]["valid"]
    lev = [("lt_0.10", f"< {lo}"), ("0.10_0.25", f"{lo}–{hi}"), ("gt_0.25", f"> {hi}"), ("not_estimable", "不可估计（后期几乎全缺失）")]
    rows = [[lab, str(ct.get(k, {}).get("True", 0)), str(ct.get(k, {}).get("False", 0))] for k, lab in lev]
    L = [f"**漂移拆解（折 O：Train 0–63 → Valid 64–76，{d['n_features']} 个漂移特征）**：覆盖差异分开“该表无记录”与“有记录但字段缺失”"
         f"（`drift_decomposition.csv`）；已观测取值漂移只比较非缺失值，切点来自 Train；客群内漂移按 {'、'.join(d['segments'])} 分层（`drift_segments.csv`）。", "",
         table(["已观测取值 CSI（Train→Valid）", f"非缺失比例变化 > {d['coverage_jump_threshold']}", "变化不超过"], rows), ""]
    top = dec.sort_values("csi_total_valid", ascending=False).head(8)
    L += [table(["特征", "来源", "非缺失 Train / Valid / OOT", "整体 CSI（Valid）", "已观测取值 CSI（Valid）"],
                [[f"`{r.feature}`", r.source, f"{pct(r.nonmissing_train, 1)} / {pct(r.nonmissing_valid, 1)} / {pct(r.nonmissing_oot, 1)}",
                  f4(r.csi_total_valid), "不可估计" if r.csi_observed_valid != r.csi_observed_valid else f4(r.csi_observed_valid)] for r in top.itertuples()]), ""]
    s = so[so["segment"] != "all"]
    rows = []
    for g, t in s.groupby("segment", sort=False):
        t = t.set_index("period")
        if not {"train", "valid", "oot"} <= set(t.index):
            continue
        rows.append([g, f"{pct(t.loc['train', 'share_of_period'], 1)} / {pct(t.loc['valid', 'share_of_period'], 1)} / {pct(t.loc['oot', 'share_of_period'], 1)}",
                     f"{pct(t.loc['valid', 'actual'])} / {pct(t.loc['oot', 'actual'])}",
                     f"{f4(t.loc['valid', 'D0_auc'])} / {f4(t.loc['oot', 'D0_auc'])}",
                     f"{_pp(t.loc['valid', 'D0_gap_pp'] / 100)} / {_pp(t.loc['oot', 'D0_gap_pp'] / 100)}"])
    L += ["各客群的构成与结果（D0 = 对照 D 基准模型；`drift_segment_outcomes.csv`）：", "",
          table(["客群", "占比 Train / Valid / OOT", "违约率 Valid / OOT", "D0 AUC Valid / OOT", "D0 原始概率平均 − 实际 Valid / OOT（未校准）"], rows), ""]
    return L


def _d3_vs_d4(dsn: dict[str, Any]) -> dict[str, Any]:
    """D3（按重要度）与 D4（随机）的比较口径：特征集合相同的折不计入高低比较。"""
    dd = dsn.get("D3_minus_D4") or {}
    if not dd:
        return {}
    same = dd.get("folds_identical_sets", [])
    n_cmp = len(dd["folds"]) - len(same)
    lower = dd.get("folds_D3_auc_lower", n_cmp - dd["folds_D3_auc_higher"])
    better = dd["outer_auc"] > 0 and dd["folds_D3_auc_higher"] > n_cmp / 2
    if better:
        why = "按重要度挑选在多数可比较的折上优于同数量的随机保留。"
    else:
        why = ("在同数量、同来源的随机保留对照下，未观察到按 SHAP 重要度挑选的稳定额外收益；有区分度的折只有 "
               f"{n_cmp} 个，不足以把 D3 相对全部删除的差别归因于某一个原因。")
    cnt = f"可比较的 {n_cmp} 折中 D3 的 AUC 更高 {dd['folds_D3_auc_higher']} 折、更低 {lower} 折"
    if same:
        cnt += f"；{'、'.join(same)} 折各来源表的允许保留池只剩 D3 要放回的数量，D4 没有随机余地、与 D3 特征集合相同，不计入"
    cm = (dd.get("comparable_mean") or {}).get("outer_auc")
    mean = f"ΔAUC {sg(dd['outer_auc'])}（{len(dd['folds'])} 折平均"
    mean += f"，含特征集合相同的 {'、'.join(same)} 折）、{sg(cm)}（可比较的 {n_cmp} 折平均）" if same and cm is not None else "）"
    return {"dd": dd, "better": better, "why": why, "count": cnt, "mean": mean}


def _acceptable_caveat(a: str, dsn: dict[str, Any], fac: pd.DataFrame) -> str:
    """满足事先规定的组：说明幅度、逐折来源、随机特征集合带来的 Stability 波动与 77–91 历史复查，避免把小幅、单折驱动的改善写成确定结论。"""
    d = dsn[a]
    md, pf = d["mean_delta"], d["per_fold_delta"]
    st = pd.Series({f: v["outer_stability"] for f, v in pf.items()})
    txt = (f"- {a} 满足事先规定的可接受范围，但幅度小：开发折平均 ΔAUC {sg(md['outer_auc'])}、Δ模型分 PSI {sg(md['outer_psi_vs_train'])}"
           f"（PSI 下降的折 {d['folds_psi_down']} / {len(d['folds'])}）、ΔGini Stability {sg(md['outer_stability'])}")
    top = st.idxmax()
    if len(st) > 1 and st.sum() > 0 and st[top] > 0.5 * st.sum():            # 单折贡献超过各折合计的一半
        txt += f"，主要来自 {top} 折（{sg(st[top])}），其余折在 {sg(st.drop(top).min())} 到 {sg(st.drop(top).max())} 之间"
    txt += "。"
    r4 = dsn["D4"].get("seed_delta_stability_range")
    if r4:
        txt += (f"作为参照，同数量、同来源随机保留（D4）在各开发折、各种子上的 ΔGini Stability 在 {sg(r4[0])} 到 {sg(r4[1])} 之间："
                "8 周外层窗口的 Gini Stability 对入模特征的小改动很敏感")
        txt += f"，{a} 的平均改善落在这一波动范围内，不能看作确定的稳定性提升。" if r4[0] <= md["outer_stability"] <= r4[1] else "。"
    hist = fac[fac["fold"].isin(["R", "O"]) & fac["arm"].isin(["D0", a])].set_index(["fold", "arm"])
    pairs = [f for f in ("R", "O") if (f, "D0") in hist.index and (f, a) in hist.index]
    if pairs:
        lo = [f for f in pairs if hist.loc[(f, a), "outer_stability"] < hist.loc[(f, "D0"), "outer_stability"]]
        txt += ("77–91 历史复查中 " + "；".join(f"{f} 折 {a} {f4(hist.loc[(f, a), 'outer_stability'])} vs D0 {f4(hist.loc[(f, 'D0'), 'outer_stability'])}" for f in pairs)
                + ("，Gini Stability 均低于 D0。" if len(lo) == len(pairs) else ("，Gini Stability 均高于 D0。" if not lo else "，方向不一。")))
    return txt


def _drift_v2_reading(DS: dict[str, Any], fac: pd.DataFrame) -> list[str]:
    dsn, out = DS["decisions"], []
    ok = [a for a in ("D1", "D2", "D3", "D4", "D5") if dsn[a]["acceptable_stability_improvement"]]
    out.append("- 按事先规定的可接受范围，" + ("满足的组：" + "、".join(ok) + "。" if ok else "没有一个组满足：降低模型分 PSI 的组都付出了超出允许范围的 AUC 或 Gini Stability 损失，或者 PSI 并未下降。"))
    out += [_acceptable_caveat(a, dsn, fac) for a in ok]
    c = _d3_vs_d4(dsn)
    if c:
        dd, r = c["dd"], dsn["D4"]["seed_delta_auc_range"]
        out.append(f"- 同数量放回：D3（按重要度）− D4（随机，种子平均）的 {c['mean']}；开发折平均 ΔGini Stability {sg(dd['outer_stability'])}、"
                   f"Δ模型分 PSI {sg(dd['outer_psi_vs_train'])}；{c['count']}。开发折平均 ΔAUC（相对 D0）：D1 {sg(dsn['D1']['mean_delta']['outer_auc'])}、"
                   f"D3 {sg(dsn['D3']['mean_delta']['outer_auc'])}、D4 {sg(dsn['D4']['mean_delta']['outer_auc'])}；D4 各开发折、各种子的 ΔAUC 在 {sg(r[0])} 到 {sg(r[1])} 之间。"
                   + c["why"])
    d1, d2 = dsn["D1"]["mean_delta"], dsn["D2"]["mean_delta"]
    out.append(f"- 只删除覆盖变化的漂移特征（D2）与全部删除（D1）：开发折平均 ΔAUC {sg(d2['outer_auc'])} vs {sg(d1['outer_auc'])}，Δ模型分 PSI {sg(d2['outer_psi_vs_train'])} vs {sg(d1['outer_psi_vs_train'])}。")
    d = DS.get("decomposition")
    if d:
        ct = d["crosstab_coverage_shift_x_observed_level"]["valid"]
        low_cov = ct.get("lt_0.10", {}).get("True", 0)
        out.append(f"- 拆解（折 O）：{d['n_features']} 个漂移特征中，非缺失比例变化超过阈值的 {d['n_coverage_shift_valid']} 个，其中已观测取值 CSI < {d['csi_levels'][0]} 的 {low_cov} 个"
                   f"——这些特征的漂移主要表现为覆盖变化；已观测取值 CSI > {d['csi_levels'][1]} 的 {d['n_observed_gt_hi_valid']} 个，后期几乎全缺失、无法估计取值漂移的 "
                   f"{d['n_not_estimable_valid']} 个；在每个客群内已观测取值 CSI 都降到 {d['csi_levels'][0]} 以下的 {len(d['features_drift_gone_within_every_segment_valid'])} 个。"
                   "覆盖变化、客群构成变化、采集或记录方式改变都可能产生相同表现，拆解只描述现象，不确定原因。")
    out += [f"- {n}。" for n in DS["notes"]]
    return out + [""]


def _batch3_summary(B: dict[str, Any]) -> list[str]:
    out = []
    if "RS" in B:
        pr = B["RS"]["primary_lag0"]
        p0 = B["RP"][B["RP"]["lag_weeks"] == 0].set_index("fold")
        n_pos = sum(1 for f in pr["folds"] if p0.loc[f, "delong_delta_auc"] > 0)
        out.append(f"- 多时间窗口向前回放（第 6 节 G）：{len(pr['folds'])} 个开发折（外层 {B['RS']['config']['outer_windows'][pr['folds'][0]][0]}–"
                   f"{B['RS']['config']['outer_windows'][pr['folds'][-1]][1]} 周）中冠军外层 AUC 高于 V1 的有 {n_pos} 折，DeLong 区间下限 > 0 的有 "
                   f"{pr['folds_ci_excludes_zero_positive']} 折，平均 ΔAUC {sg(pr['mean_delta_auc'])}；折内代码在原三段切分上逐值复现主流程。")
    if "DS" in B:
        dsn = B["DS"]["decisions"]
        ok = [a for a in ("D1", "D2", "D3", "D4", "D5") if dsn[a]["acceptable_stability_improvement"]]
        dd = dsn.get("D3_minus_D4") or {}
        out.append("- 新版漂移消融（第 6 节 H，开发折平均）：" + ("按事先规定的可接受范围，满足的组为 " + "、".join(_acceptable_short(a, dsn) for a in ok) if ok else "按事先规定的可接受范围，没有一个组满足")
                   + (f"；同数量放回时按重要度挑选（D3）相对随机（D4）的 {_d3_vs_d4(dsn)['mean']}，" + _d3_vs_d4(dsn)["why"] if dd else "。"))
    return out


def _acceptable_short(a: str, dsn: dict[str, Any]) -> str:
    """摘要用：满足组的幅度与是否落在随机特征集合的 Stability 波动范围内。"""
    md, r4 = dsn[a]["mean_delta"], dsn["D4"].get("seed_delta_stability_range")
    txt = f"{a}（ΔAUC {sg(md['outer_auc'])}、Δ模型分 PSI {sg(md['outer_psi_vs_train'])}、ΔGini Stability {sg(md['outer_stability'])}"
    if r4 and r4[0] <= md["outer_stability"] <= r4[1]:
        txt += "，稳定性改善落在同数量随机特征集合的波动范围内，证据弱"
    return txt + "）"


def _batch3_negatives(B: dict[str, Any]) -> list[str]:
    out = []
    if "RS" in B:
        p0 = B["RP"][B["RP"]["lag_weeks"] == 0].set_index("fold")
        dev = B["RS"]["primary_lag0"]["folds"]
        ok = [f for f in dev if p0.loc[f, "status"] == "ok"]
        dpos = [f for f in ok if p0.loc[f, "bads_delta"] > 0]
        if dpos:
            out.append("多窗口冻结阈值（第 6 节 G）：冠军阈值按“坏账率不高于 V1”在策略窗拟合，外层回放中批准客群违约笔数仍多于 V1 的折："
                       + "；".join(f"{f}（{int(p0.loc[f, 'bads_delta']):+,} 笔，通过率 {p0.loc[f, 'approval_delta_pp']:+.2f}pp）" for f in dpos)
                       + "。比例约束不控制违约总笔数。")
        v1 = p0.loc[ok, "approval_gap_vs_target_V1_pp"] if ok else pd.Series(dtype=float)
        if len(v1):
            over = [f for f in ok if 2 * max(p0.loc[f, "V1_weeks_over_policy_limit"], p0.loc[f, "champion_weeks_over_policy_limit"]) >= p0.loc[f, "n_weeks"]]
            out.append(f"冻结阈值的通过率漂移（第 6 节 G）：V1 阈值在策略窗按目标通过率拟合，开发折外层通过率偏离目标 {v1.min():+.2f}pp 到 {v1.max():+.2f}pp"
                       + ("；坏账率上限也不一定守得住，" + "、".join(f"{f} 折 V1 {int(p0.loc[f, 'V1_weeks_over_policy_limit'])} / {int(p0.loc[f, 'n_weeks'])} 周、冠军 "
                                                         f"{int(p0.loc[f, 'champion_weeks_over_policy_limit'])} / {int(p0.loc[f, 'n_weeks'])} 周超过策略窗上限" for f in over) if over else "")
                       + "；策略窗只有 4 周左右，阈值到外层的漂移需要上线后持续监控。")
    if "DS" in B:
        dsn = B["DS"]["decisions"]
        c = _d3_vs_d4(dsn)
        if c and not c["better"]:
            out.append(f"漂移治理的挑选方式（第 6 节 H）：同数量放回时，按重要度挑选（D3）相对随机挑选（D4）的 {c['mean']}，"
                       f"{c['count']}；" + c["why"])
        for a in [a for a in ("D1", "D2", "D3", "D4", "D5") if dsn[a]["acceptable_stability_improvement"]]:
            r4 = dsn["D4"].get("seed_delta_stability_range")
            md = dsn[a]["mean_delta"]
            if r4 and r4[0] <= md["outer_stability"] <= r4[1]:
                out.append(f"新版漂移消融的“可接受”组证据弱（第 6 节 H）：{a} 按事先规定满足可接受范围（开发折平均 ΔAUC {sg(md['outer_auc'])}、"
                           f"Δ模型分 PSI {sg(md['outer_psi_vs_train'])}、ΔGini Stability {sg(md['outer_stability'])}），但同数量随机特征集合（D4）在各折各种子上的 "
                           f"ΔGini Stability 在 {sg(r4[0])} 到 {sg(r4[1])} 之间，{a} 的稳定性改善落在这一波动范围内；8 周外层窗口上的 Gini Stability 噪声大，"
                           "不足以据此把它定为默认做法。")
        if not any(dsn[a]["acceptable_stability_improvement"] for a in ("D1", "D2", "D3", "D4", "D5")):
            out.append("新版漂移消融（第 6 节 H）：没有一个组在事先规定的可接受范围内同时降低模型分 PSI 并守住 AUC 与 Gini Stability；"
                       "在本数据上，按 训练窗 → 选模窗 漂移删除或降权特征不能作为默认做法。")
    return out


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
         '  E --> F["稳定性治理<br/>Gini Stability · PSI/CSI<br/>多窗口向前回放 · 漂移消融矩阵"]',
         '  E --> G["Fair Lending 与代理审计<br/>三档对照 · 性别 DIR · 代理检测"]',
         '  E --> H["概率校准与策略仿真<br/>Platt / Isotonic · 单笔 EV · Swap-in/out"]',
         '  H --> I["离线评分包与回放<br/>评分卡 · 冠军 · 校准器 · 冻结阈值<br/>批量 / 逐行打分一致"]', "```", "",
         "## 核心结论（OOT = WEEK_NUM ≥ 77 的盲测期）", "",
         f"1. **模型演进**：OOT AUC 评分卡 V0 {f4(ld['V0']['oot_auc'])} → 多表评分卡 V1 {f4(ld['V1']['oot_auc'])} → 冠军 {champ}（{ld[champ]['model']}）"
         f"{f4(ld[champ]['oot_auc'])}；OOT Gini Stability {f4(ld['V1']['oot_stability'])} → {f4(ld[champ]['oot_stability'])}" + _readme_primary(art) + _readme_rolling(art) + "。",
         f"2. **业务价值**：固定 80% 通过率，坏账率 {pct(sw['same_approval']['base_bad_rate'])}（评分卡）→ {pct(sw['same_approval']['challenger_bad_rate'])}（GBDT）"
         + _readme_frozen(po) + f"；事后等坏账率曲线上通过率 +{sw['same_bad_rate']['abs_change'] * 100:.2f} 个百分点，需要事先知道 OOT 标签，只作描述"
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
                                                                and S['d1_tiered']['oot']['psi_vs_train'] <= S['one_cut']['oot']['psi_vs_train']) else "") + _readme_drift_v2(art) + "。"]
    if E and "skipped" not in E and "main" in cf:
        mn = E["main"]
        r0, r1 = E["fairness"]["results"]["R0/V4_xgb"], E["fairness"]["results"][f"{mn}/V4_xgb"]
        L += [f"4. **合规与公平**：剔除性别/婚姻/家庭状况并归并残障枚举值后（R0 → {mn}），XGBoost 的性别 DIR（80% 通过率）{r0['disparate_impact_ratio']:.4f} → "
              f"{r1['disparate_impact_ratio']:.4f}，OOT AUC 变化 {sg(E['tiers'][mn]['models']['V4_xgb']['oot_auc'] - E['tiers']['R0']['models']['V4_xgb']['oot_auc'])}；"
              f"主流程冠军 {cf['main']['champion']} 的 DIR {cf['main']['disparate_impact_ratio']:.4f}"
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
    card = model_card(art, mode)
    check_rendered(card, load_config())
    card_out = ROOT / "reports" / "model_card.md" if mode == "full" else art / "model_card_preview.md"
    card_out.write_text(card, encoding="utf-8")
    print("written", card_out)
    block = readme_block(art)
    check_rendered(block, load_config())
    if mode == "full":
        write_readme_block(block, ROOT / "README.md")
        print("written", ROOT / "README.md")
    else:
        (art / "readme_block_preview.md").write_text(block, encoding="utf-8")
