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


def remediation_lines(P: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """收入类型审计发现 + 生产上线前整改方案（数值来自 proxy_audit.json，整改项来自 config.yaml）。"""
    ia = P.get("income_type_audit")
    if not ia:
        return []
    rows = ia["by_income_type"]
    fs = {r["income_type"]: r for r in rows}
    big = [r for r in rows if r["share"] >= 0.05]                       # 主要类别（Train 占比 ≥ 5%）用于对比
    hi, lo = max(big, key=lambda r: r["female_share"]), min(big, key=lambda r: r["female_share"])
    dt, da = ia["disability_train"], ia["disability_all"]
    rem = next(r for r in cfg["compliance"]["pending_production_remediation"] if r["feature"] == "incometype_1044T")
    other = fs.get(rem["merge_into"])
    L = [f"**收入类型（`{ia['feature']}`）合规审计**（Train 申请人行描述统计，整体女性占比 {pct(ia['train_female_share'], 1)}、"
         f"违约率 {pct(ia['train_bad_rate'])}）：", "",
         table(["收入类型", "样本数", "占比", "女性占比", "违约率"],
               [[f"`{r['income_type']}`", f"{r['n']:,}", pct(r["share"]), pct(r["female_share"], 1) if r["female_share"] is not None else "-",
                 pct(r["bad_rate"])] for r in rows]), "",
         f"- **发现 1（性别代理，同时是合法风险信号）**：主要收入类型间女性占比从 {pct(lo['female_share'], 1)}（`{lo['income_type']}`）"
         f"到 {pct(hi['female_share'], 1)}（`{hi['income_type']}`），违约率从 {pct(min(r['bad_rate'] for r in big))} 到 "
         f"{pct(max(r['bad_rate'] for r in big))}；该特征既是性别代理排名第 1，也是冠军风险模型 SHAP 排名第 1。",
         f"- **发现 2（残障状态）**：收入类型含残障枚举值 " + "、".join(f"`{v}`" for v in ia["disability_values"])
         + f"，Train 中 {dt['n']:,} 人（{pct(dt['share'])}），全样本 {da['n']:,} 人（{pct(da['share'])}；Valid {da['by_split']['valid']:,}、"
         f"OOT {da['by_split']['oot']:,}）。残障状态在多数司法辖区属于受保护属性。",
         f"- **生产上线前整改方案**（`config.yaml` 中 `pending_production_remediation`，状态 `{rem['status']}`）：保留其余收入类型的合法风险信号；"
         f"在特征清洗层把以 `{rem['merge_values_prefix']}` 开头的残障枚举值统一合并归入 `{rem['merge_into']}`"
         + (f"（当前 `{rem['merge_into']}` 共 {other['n']:,} 人、女性占比 {pct(other['female_share'], 1)}，合并后其构成会改变）" if other else "")
         + "；完成后重跑 02–06，复核 OOT AUC、Gini Stability 与性别 DIR。**本版报告的全部模型与指标均为整改前结果。**", ""]
    return L


def section_f(P: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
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
    L += remediation_lines(P, cfg)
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
            L += [f"**未来日期白名单**（经用户确认，是对 AGENTS.md 2.2 未来日期拦截规则的显式例外）：非白名单 D 列晚于审批日一律置空；"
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
    om = D["oot_monitor"]
    csi_top = pd.read_csv(art / "csi_train_vs_oot_monitor.csv").head(3)
    L += [f"- 监控（不参与决策）：Train→OOT 最大 CSI {f4(om['max_csi'])}，超过阈值 {om['n_gt_threshold']} 个；前 3 位："
          + "、".join(f"`{r.feature}`（{r.csi:.2f}）" for r in csi_top.itertuples()) + "（见 `csi_train_vs_oot_monitor.csv`）。", ""]
    L += section_e(ab.get("E_compliance_fairness") or {"skipped": "ablation_summary.json 中无对照 E"}, sup)
    L += section_f(P, cfg)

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

    neg = _negatives(da, fa, s4, ab, ld, c, champ, art, sup, P)
    L += ["## 8. 负结果、权衡与局限", "", *[f"{i}. {t}" for i, t in enumerate(neg, 1)], ""]

    if meta:
        hw = meta["hardware"]
        L += ["## 9. 运行环境", "", f"{hw['platform']}，{hw['cpu_count']} 核，内存 {hw['memory_gb']:.0f} GB，Python {hw['python']}。", "",
              table(["阶段", "耗时(s)", "峰值内存(GB)"], [[k, f"{v['seconds']:.0f}", f"{v['peak_rss_gb']:.1f}"] for k, v in meta["stages"].items()]), ""]
    L += ["## 10. 图表", "", *[f"- `{p.name}`" + (f"（{sm} {ld[sm]['model']}）" if p.name.startswith("shap_") else "")
                               for p in sorted(art.glob("*.png"))], ""]
    return "\n".join(L)


def _negatives(da: dict[str, Any], fa: dict[str, Any], s4: dict[str, Any], ab: dict[str, Any], ld: dict[str, Any],
               c: dict[str, Any], champ: str, art: Path, sup: dict[str, Any], P: dict[str, Any]) -> list[str]:
    """负结果与权衡：每条按产物数值的方向选择措辞，不预设结论。"""
    A, B, D = ab["A_leakage"], ab["B_random_vs_oot"], ab["D_drift_governance"]
    dd, ra = s4["depth2_decision"], s4["rank_avg_gain"]
    neg: list[str] = []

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
                   f"{f4(B['week_num_oot']['oot']['auc'])}）。OOT 期违约率 {pct(sp['oot']['bad_rate'])} 低于 Train {pct(sp['train']['bad_rate'])}，"
                   f"客群构成变化可能使 OOT 更容易区分；真时间切分暴露的是分布漂移（模型分 PSI "
                   f"{f4(B['week_num_oot']['oot']['psi_vs_train'])} vs 随机 {f4(B['stratified_random']['oot']['psi_vs_train'])}），而不是 AUC 落差。")
        gbdt = [k for k in ("V2", "V3", "V4_xgb", "V4_cat") if k in ld]
        gap = {k: (ld[k]["train_auc"] - ld[k]["oot_auc"]) * 100 for k in gbdt}
        txt = (f"佐证：GBDT（{'/'.join(gbdt)}）的 Train→OOT AUC 落差为 {min(gap.values()):.1f}–{max(gap.values()):.1f} 个百分点（"
               + "、".join(f"{k} {v:.1f}" for k, v in gap.items()) + f"），真时间 OOT 的模型分 PSI（{f4(B['week_num_oot']['oot']['psi_vs_train'])}）"
               f"明显高于随机留出集（{f4(B['stratified_random']['oot']['psi_vs_train'])}）。这与时间穿越的典型表现（OOT 接近甚至超过 Train、分数分布无漂移）不一致，"
               f"可作为未发生时间穿越的旁证（不构成证明）。")
        lr_up = [k for k in ("V0", "V1") if k in ld and ld[k]["oot_auc"] > ld[k]["train_auc"]]
        if lr_up:
            txt += "评分卡 " + "、".join(f"{k} 的 OOT AUC 高于 Train（{f4(ld[k]['oot_auc'])} vs {f4(ld[k]['train_auc'])}）" for k in lr_up) + "，"
        if all(r["oot_auc"] > r["valid_auc"] for r in ld.values()):
            txt += "且所有模型的 OOT AUC 都高于 Valid；"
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
        neg.append(f"未来日期：经用户确认，{len(wl['columns'])} 个合同计划到期日列作为对规范的例外保留为负天数（保留 {wl['future_values_kept']:,} 个未来值，"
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
    if ia:
        cfg_rem = next(r for r in load_config()["compliance"]["pending_production_remediation"] if r["feature"] == "incometype_1044T")
        big = [r for r in ia["by_income_type"] if r["share"] >= 0.05]
        neg.append(f"合规审计发现（待上线整改，见第 6 节 F）：①收入类型 `{ia['feature']}` 是性别代理排名第 1、风险模型 SHAP 排名第 1 的特征，"
                   f"主要类别女性占比 {pct(min(r['female_share'] for r in big), 1)}–{pct(max(r['female_share'] for r in big), 1)}，"
                   f"同时承载真实风险差异（违约率 {pct(min(r['bad_rate'] for r in big))}–{pct(max(r['bad_rate'] for r in big))}），予以保留并持续监控性别 DIR；"
                   f"②其中残障枚举值 " + "、".join(f"`{v}`" for v in ia["disability_values"])
                   + f" 共 {ia['disability_all']['n']:,} 人（全样本 {pct(ia['disability_all']['share'])}），属受保护属性，"
                   f"上线前在特征清洗层合并归入 `{cfg_rem['merge_into']}` 并重跑 02–06；本版模型尚未应用该整改。")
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
