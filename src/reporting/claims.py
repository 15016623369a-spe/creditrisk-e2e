"""报告关键数字清单：结论摘要、核心表格与 README 结论区块。

只登记关键结果，不逐格覆盖全文；其余数字仍由原有的数字溯源检查兜底。各组出现的条件与 scripts/build_report.py 一致
（产物不存在或该节不渲染时不登记），表头、行名与标签按报告原文书写——报告措辞改动时这里同步修改，门禁会提示。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.reporting.provenance import Claim


def _j(art: Path, f: str) -> dict[str, Any] | None:
    p = art / f
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct0(x: float) -> str:
    return f"{x * 100:.0f}%"


def text(anchor: str, after: str | None = None, label: str | None = None) -> dict[str, Any]:
    return {"kind": "text", "anchor": anchor, "after": after, "label": label}


def cell(row: str, col: str, label: str | None = None, *, has: list[str] | None = None, exact: list[str] | None = None) -> dict[str, Any]:
    return {"kind": "table", "header_has": has, "header_exact": exact, "row": row, "col": col, "label": label}


LADDER_HEAD = ["版本", "Train AUC", "Valid AUC", "OOT AUC", "OOT Stability"]
LADDER_COLS = [("train_auc", "Train AUC", "train"), ("valid_auc", "Valid AUC", "valid"), ("oot_auc", "OOT AUC", "oot"),
               ("oot_ks", "OOT KS", "oot"), ("valid_stability", "Valid Stability", "valid"), ("oot_stability", "OOT Stability", "oot")]
SWAP_HEAD = ["通过率", "Swap-in 人数", "同坏账率通过率提升"]
FROZEN_HEAD = ["模型", "OOT 批准数", "批准客群违约笔数", "批准金额"]
SPLIT_HEAD = ["切分", "周次", "样本数", "违约率"]
ROLLING_HEAD = ["折", "冠军", "V1 AUC", "V2 AUC", "V3 AUC"]
DRIFT_HEAD = ["组", "特征数（各折）", "ΔAUC", "ΔGini Stability", "Δ模型分 PSI"]


CARD_HEAD = ["模型", "AUC", "KS", "Gini Stability", "逐周 Gini 斜率"]


def build_claims(art: Path, with_card: bool = False) -> list[Claim]:
    C: list[Claim] = []
    da, s4, ab, po = (_j(art, f"{f}.json") for f in ("data_audit", "gbdt_metrics", "ablation_summary", "policy_summary"))
    champ = s4["champion"]
    rows = {r["version"]: r for r in ab["C_ladder"]["rows"]}
    lad = "ablation_summary.json"

    # 1. 结论摘要第一条：评分卡与冠军的 OOT 指标
    anchor = f"- OOT（WEEK_NUM ≥ {da['split_protocol']['valid_max_week'] + 1}）上"
    champ_after = f"{s4['champion_rule']}）："                                   # 冠军规则文字里也有“Gini Stability”，从其后开始找
    for m, after in (("V1", "LR 评分卡 V1："), (champ, champ_after)):
        for key, label in (("oot_auc", "AUC "), ("oot_ks", "KS "), ("oot_stability", "Gini Stability ")):
            C.append(Claim(f"summary.{m}.{key}", "report", text(anchor, after, label), lad, f"C_ladder.rows[version={m}].{key}",
                           "decimal", 4, model=m, split="oot"))
    C.append(Claim(f"summary.{champ}.oot_slope_a", "report", text(anchor, champ_after, "逐周 Gini 斜率 "), lad,
                   f"C_ladder.rows[version={champ}].oot_slope_a", "signed_decimal", 4, model=champ, split="oot"))

    # 2. 主比较（事先指定）
    U = _j(art, "uncertainty_summary.json")
    fam = ((U or {}).get("families") or {}).get("models")
    if fam:
        pr = fam["comparisons"][0]
        pair, base = f"{pr['model_a']}-{pr['model_b']}", "families.models.comparisons[0].delong"
        a = "- 主比较 "
        for key, after, label in (("delta", None, "OOT ΔAUC "), ("ci_low", None, "DeLong 95% 区间 ["), ("ci_high", "DeLong 95% 区间 [", ", ")):
            C.append(Claim(f"summary.primary.delong_{key}", "report", text(a, after, label), "uncertainty_summary.json", f"{base}.{key}",
                           "signed_decimal" if key == "delta" else "decimal", 4, model=pair, split="oot"))

    # 3. 策略口径一（固定配额）与口径二（冻结阈值）
    for s in po["swap"]:
        r, sel = _pct0(s["approval_rate"]), f"swap[approval_rate={s['approval_rate']}]"
        a = f"- 策略口径一（固定配额，OOT 内部排名）：通过率固定 {r}"
        for key, after, m, unit in (("base_bad_rate", "坏账率 ", "V1", "percent"), ("challenger_bad_rate", "→ ", champ, "percent"),
                                    ("abs_change", "（冠军）（", f"{champ}-V1", "pp")):
            C.append(Claim(f"summary.quota{r}.{key}", "report", text(a, after), "policy_summary.json", f"{sel}.same_approval.{key}",
                           unit, 2, "x100", model=m, split="oot", policy=f"quota_{r}"))
    fz = po.get("frozen_threshold") or {}
    if fz.get("status") == "ok":
        a, o = "- 策略口径二（冻结阈值", "frozen_threshold.oot_overall"
        for m, k, after in (("V1", "lr", "评分卡通过率 "), (champ, "gbdt", "冠军通过率 ")):
            C.append(Claim(f"summary.frozen.{m}.approval_rate", "report", text(a, after), "policy_summary.json", f"{o}.{k}.approval_rate",
                           "percent", 2, "x100", model=m, split="oot", policy="frozen"))
            C.append(Claim(f"summary.frozen.{m}.bad_rate", "report", text(a, after, "坏账率 "), "policy_summary.json", f"{o}.{k}.bad_rate",
                           "percent", 2, "x100", model=m, split="oot", policy="frozen"))
        C.append(Claim("summary.frozen.delta.approval_rate_pp", "report", text(a, "（通过率 "), "policy_summary.json",
                       "frozen_threshold.delta.approval_rate_pp", "pp_cn", 2, model=f"{champ}-V1", split="oot", policy="frozen"))
        C.append(Claim("summary.frozen.delta.bads", "report", text(a, "违约笔数 "), "policy_summary.json", "frozen_threshold.delta.bads",
                       "signed_count", 0, model=f"{champ}-V1", split="oot", policy="frozen"))
        # 冻结阈值明细表
        for m, k, row in (("V1", "lr", "评分卡 V1"), (champ, "gbdt", "冠军")):
            for key, col, unit, d, tf in (("approved", "OOT 批准数", "count", 0, "identity"), ("approval_rate", "通过率", "percent", 2, "x100"),
                                          ("bads", "批准客群违约笔数", "count", 0, "identity"), ("bad_rate", "坏账率", "percent", 4, "x100")):
                C.append(Claim(f"frozen_table.{m}.oot_{key}", "report", cell(row, col, has=FROZEN_HEAD), "policy_summary.json",
                               f"{o}.{k}.{key}", unit, d, tf, model=m, split="oot", policy="frozen"))

    # 4. 切分表
    for sp in ("train", "valid", "oot"):
        C.append(Claim(f"split_table.{sp}.n", "report", cell(sp, "样本数", exact=SPLIT_HEAD), "data_audit.json", f"splits.{sp}.n",
                       "count", 0, split=sp))
        C.append(Claim(f"split_table.{sp}.bad_rate", "report", cell(sp, "违约率", exact=SPLIT_HEAD), "data_audit.json",
                       f"splits.{sp}.bad_rate", "percent", 2, "x100", split=sp))

    # 5. 模型演进阶梯
    for v in rows:
        for key, col, sp in LADDER_COLS:
            if rows[v].get(key) is not None:
                C.append(Claim(f"ladder.{v}.{key}", "report", cell(v, col, has=LADDER_HEAD), lad, f"C_ladder.rows[version={v}].{key}",
                               "decimal", 4, model=v, split=sp))

    # 6. Swap-in / Swap-out 表（固定配额；最后一列为事后等坏账率曲线）
    for s in po["swap"]:
        r, sel = _pct0(s["approval_rate"]), f"swap[approval_rate={s['approval_rate']}]"
        for key, col, unit, d, tf, m, pol in (
                ("matrix.swap_in.n", "Swap-in 人数", "count", 0, "identity", champ, "quota"),
                ("matrix.swap_in.bad_rate", "Swap-in 坏账率", "percent", 2, "x100", champ, "quota"),
                ("matrix.swap_out.n", "Swap-out 人数", "count", 0, "identity", champ, "quota"),
                ("matrix.swap_out.bad_rate", "Swap-out 坏账率", "percent", 2, "x100", champ, "quota"),
                ("same_approval.base_bad_rate", "LR 坏账率", "percent", 2, "x100", "V1", "quota"),
                ("same_approval.challenger_bad_rate", "GBDT 坏账率", "percent", 2, "x100", champ, "quota"),
                ("same_bad_rate.abs_change", "同坏账率通过率提升", "pp", 2, "x100", f"{champ}-V1", "posthoc_same_bad_rate")):
            C.append(Claim(f"swap_table.{r}.{key}", "report", cell(r, col, has=SWAP_HEAD), "policy_summary.json", f"{sel}.{key}",
                           unit, d, tf, model=m, split="oot", policy=f"{pol}_{r}"))
        C.append(Claim(f"swap_table.{r}.same_bad_rate.rel_change", "report", cell(r, "同坏账率通过率提升", "相对 ", has=SWAP_HEAD),
                       "policy_summary.json", f"{sel}.same_bad_rate.rel_change", "relative_percent", 2, "x100",
                       model=f"{champ}-V1", split="oot", policy=f"posthoc_same_bad_rate_{r}"))

    # 7. 向前回放主表（开发折，lag 0）
    RS = _j(art, "rolling_summary.json")
    if RS and (art / "rolling_metrics.csv").exists():
        for f in RS["primary_lag0"]["folds"]:
            for m in ("V1", "V2", "V3"):
                C.append(Claim(f"rolling.{f}.{m}.outer_auc", "report", cell(f, f"{m} AUC", has=ROLLING_HEAD), "rolling_metrics.csv",
                               f"fold={f}&lag_weeks=0&model={m}#outer_auc", "decimal", 4, model=m, split=f"outer_{f}"))
            col = "冠军 − V1 ΔAUC（DeLong 95% 区间）"
            for key, label, unit in (("delong_delta_auc", None, "signed_decimal"), ("delong_ci_low", "[", "decimal"), ("delong_ci_high", ", ", "decimal")):
                C.append(Claim(f"rolling.{f}.{key}", "report", cell(f, col, label, has=ROLLING_HEAD), "rolling_policy.csv",
                               f"fold={f}&lag_weeks=0#{key}", unit, 4, model="champion-V1", split=f"outer_{f}"))

    # 8. 新版漂移消融（开发折平均，相对 D0）
    DS = _j(art, "drift_factorial_summary.json")
    if DS:
        for arm in ("D1", "D2", "D3", "D4", "D5"):
            for key, col in (("outer_auc", "ΔAUC"), ("outer_stability", "ΔGini Stability"), ("outer_psi_vs_train", "Δ模型分 PSI")):
                C.append(Claim(f"drift_v2.{arm}.{key}", "report", cell(arm, col, has=DRIFT_HEAD), "drift_factorial_summary.json",
                               f"decisions.{arm}.mean_delta.{key}", "signed_decimal", 4, model=arm, split="outer_dev_mean"))

    # 9. README 结论区块第 1 条
    a = "1. **模型演进**"
    for m, after, label in (("V0", "评分卡 V0 ", None), ("V1", "多表评分卡 V1 ", None), (champ, f"冠军 {champ}（", "）")):
        C.append(Claim(f"readme.{m}.oot_auc", "readme", text(a, after, label), lad, f"C_ladder.rows[version={m}].oot_auc",
                       "decimal", 4, model=m, split="oot"))
    C.append(Claim("readme.V1.oot_stability", "readme", text(a, "OOT Gini Stability "), lad, "C_ladder.rows[version=V1].oot_stability",
                   "decimal", 4, model="V1", split="oot"))
    C.append(Claim(f"readme.{champ}.oot_stability", "readme", text(a, "OOT Gini Stability ", "→ "), lad,
                   f"C_ladder.rows[version={champ}].oot_stability", "decimal", 4, model=champ, split="oot"))
    if fam:
        base = "families.models.comparisons[0].delong"
        for key, after, label in (("delta", None, "OOT ΔAUC "), ("ci_low", None, "DeLong 95% 区间 ["), ("ci_high", "DeLong 95% 区间 [", ", ")):
            C.append(Claim(f"readme.primary.delong_{key}", "readme", text(a, after, label), "uncertainty_summary.json", f"{base}.{key}",
                           "signed_decimal" if key == "delta" else "decimal", 4, model=pair, split="oot"))
    # 10. 模型说明书的性能表
    if with_card:
        for m, row in (("V1", "评分卡 V1"), (champ, f"冠军 {champ}")):
            for key, col, unit in (("oot_auc", "AUC", "decimal"), ("oot_ks", "KS", "decimal"), ("oot_stability", "Gini Stability", "decimal"),
                                   ("oot_slope_a", "逐周 Gini 斜率", "signed_decimal")):
                C.append(Claim(f"model_card.{m}.{key}", "model_card", cell(row, col, exact=CARD_HEAD), lad, f"C_ladder.rows[version={m}].{key}",
                               unit, 4, model=m, split="oot"))
    return C
