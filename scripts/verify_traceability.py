"""交付门禁：报告与 README 的数字溯源 + 措辞检查。任何一项不通过即以非零状态退出。

1. 数字溯源：报告 / README 结论区块中的每个数字，都必须能在 artifacts/*.json、*.csv、configs/config.yaml 的取值
   （或下方列出的、由这些取值确定性推导的派生量）中按常用格式（4 位小数、百分数、千分位整数等）找到；
   代码片段（反引号内）、特征名/字段名中的数字、阶段编号（01–09）不计。
2. 措辞：报告与 README 中不得出现内部协作字样（AGENTS.md、经用户确认）、未渲染变量名（sentinel_future_years）、
   本地环境路径说明（含冒号的目录、/Users/）。

用法：python scripts/verify_traceability.py [--smoke | --dev | --full]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
BANNED = ["AGENTS.md", "经用户确认", "sentinel_future_years", "/Users/", "/home/", "目录名含冒号", "上级目录名含冒号"]
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:e[-+]\d+)?")
FMTS = ("{:.8f}", "{:.5f}", "{:.4f}", "{:.3f}", "{:.2f}", "{:.1f}", "{:.0f}", "{:,.0f}", "{:.1e}")


def harvest(o: Any, out: list[float]) -> None:
    """收集 JSON 中所有数值、可解析为数值的键、列表长度，以及字符串里出现的数字（如平台版本号）。"""
    if isinstance(o, dict):
        for k, v in o.items():
            try:
                out.append(float(k))
            except ValueError:
                pass
            harvest(v, out)
    elif isinstance(o, list):
        out.append(float(len(o)))
        for v in o:
            harvest(v, out)
    elif isinstance(o, bool) or o is None:
        return
    elif isinstance(o, (int, float)):
        if not (isinstance(o, float) and math.isnan(o)):
            out.append(float(o))
    elif isinstance(o, str):
        out += [float(x.replace(",", "")) for x in NUM.findall(o) if x.replace(",", "").replace(".", "", 1).lstrip("+-").isdigit()]


def derived(art: Path, cfg: dict[str, Any]) -> list[float]:
    """报告中由产物确定性推导的派生量（差值、比值、跨度等），全部从产物重新计算。"""
    v: list[float] = []
    st = pd.read_csv(art / "scorecard_table.csv")
    st = st[st["feature"] != "BASE"]
    g = st.groupby("feature")
    v += (g["points"].max() - g["points"].min()).tolist() + g.size().astype(float).tolist()
    lad = pd.read_csv(art / "model_ladder.csv").set_index("version")
    v += ((lad["train_auc"] - lad["oot_auc"]) * 100).tolist()
    if {"V3", "V4_rank_avg"} <= set(lad.index):
        v.append(lad.loc["V4_rank_avg", "train_seconds"] / lad.loc["V3", "train_seconds"])
    singles = [k for k in ("V2", "V3", "V4_xgb", "V4_cat") if k in lad.index]
    v.append(lad.loc[singles, "oot_stability"].max() - lad.loc[singles, "oot_stability"].min())
    sc = cfg["scorecard"]
    b = sc["pdo"] / np.log(2)
    v += [b, sc["base_score"] + b * np.log(sc["base_odds"])]
    wk = pd.read_csv(art / "weekly_bad_rate.csv")
    v.append(wk.loc[wk["split"] == "valid", "n"].sum() / wk["n"].sum())
    g4 = json.loads((art / "gbdt_metrics.json").read_text())
    from src.metrics.risk_metrics import slope_standard_error           # noqa: E402
    se = slope_standard_error(g4["models"][g4["champion"]]["oot"]["stability"]["weekly_gini"])
    v += [se, 88 * se]
    ab = json.loads((art / "ablation_summary.json").read_text())
    E = ab.get("E_compliance_fairness") or {}
    if "tiers" in E:
        for a in E["tiers"]:
            for c in E["tiers"]:
                for k in E["models"]:
                    v.append(E["tiers"][c]["models"][k]["oot_auc"] - E["tiers"][a]["models"][k]["oot_auc"])
    sup = json.loads((art / "report_supplement.json").read_text())
    re_ = sup.get("remediation_effect") or {}
    if "after" in re_:
        v += [re_["after"][k] - re_["before"][k] for k in re_["after"] if isinstance(re_["after"][k], (int, float))]
    if (art / "proxy_audit.json").exists():
        P = json.loads((art / "proxy_audit.json").read_text())
        v.append(P["sex_audit_model"]["oot_auc"] - P["champion_score_sex_auc"])
    po = json.loads((art / "policy_summary.json").read_text())
    for p in (po.get("calibration") or {}).get("prior_shift", {}).values():
        v += [p["train_mean_pred"] / p["train_actual"], p["oot_mean_pred"] / p["oot_actual"]]
    for s in po["swap"]:
        v.append(s["same_bad_rate"]["abs_change"] * 100)
    ev = po.get("ev_decision") or {}
    base = ev.get("base_case") or []
    for a in base:                                                      # 基准假设下策略两两之间的利润 / 通过率差与相对差
        for b in base:
            if a["model"] == b["model"]:
                v += [a["oot_profit"] - b["oot_profit"], (a["oot_approval"] - b["oot_approval"]) * 100]
                if b["oot_profit"]:
                    v.append((a["oot_profit"] - b["oot_profit"]) / abs(b["oot_profit"]))
    for c in (ev.get("valid_cutoff_vs_p_star") or {}).values():
        v += [c["valid_cutoff_as_platt_prob"] - ev["p_star_base"], c["valid_cutoff_as_isotonic_prob"] - ev["p_star_base"]]
    D = ab["D_drift_governance"]
    S = D.get("schemes") or {}
    for a in S.values():                                                # 漂移治理方案两两差值
        for b in S.values():
            v += [a["oot"][m] - b["oot"][m] for m in ("auc", "ks", "stability", "slope_a", "psi_vs_train")]
    if D.get("d1"):
        v += [n / max(D["n_dropped"], 1) for n in D["d1"]["counts"].values()]
    if (art / "availability_comparison.json").exists():                 # 可用性级别两两之间的 OOT AUC / 配额违约数差
        res = json.loads((art / "availability_comparison.json").read_text())["results"]
        v += [a[k] - b[k] for a in res for b in res if a["model"] == b["model"] for k in ("oot_auc", "oot_quota80_bads")]
    da = json.loads((art / "data_audit.json").read_text())
    v += [da["sample"]["rows"] / 1e4, da["sample"]["rows"] / 1e8]
    v += [t["rows_in_cohort"] / 1e4 for t in da["table_coverage"].values()] + [t["rows_in_cohort"] / 1e8 for t in da["table_coverage"].values()]
    return v


def allowed(art: Path, cfg: dict[str, Any]) -> set[str]:
    vals: list[float] = []
    for f in glob.glob(str(art / "*.json")):
        harvest(json.loads(Path(f).read_text()), vals)
    for f in glob.glob(str(art / "*.csv")):
        d = pd.read_csv(f)
        for c in d.select_dtypes("number"):
            vals += d[c].dropna().astype(float).tolist()
    harvest(cfg, vals)
    vals += derived(art, cfg)
    out = set()
    for x in vals:
        if not math.isfinite(x):
            continue
        for y in (x, x * 100):
            for f in FMTS:
                out.add(f.format(y).replace(",", "").lstrip("+-"))
    return out


def numbers(md: str) -> list[str]:
    body = re.sub(r"`[^`]*`", "", md)                                       # 代码片段
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)                        # 图片链接
    body = re.sub(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", "", body)      # 特征名/字段名
    body = re.sub(r"(?<![\d.])0[1-9](?![\d.])", "", body)                   # 阶段编号 01–09
    return [n.replace(",", "").lstrip("+-").rstrip(".") for n in NUM.findall(body)]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for m in ("smoke", "dev", "full"):
        g.add_argument(f"--{m}", dest="mode", action="store_const", const=m)
    mode = ap.parse_args().mode or "full"
    sys.path.insert(0, str(ROOT))
    art = ROOT / "artifacts" / ("." if mode == "full" else mode)
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    if mode == "full":
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        a, b = readme.index("<!-- KEY_RESULTS_START -->"), readme.index("<!-- KEY_RESULTS_END -->")
        docs = {"report": (ROOT / "reports" / "risk_modeling_report.md").read_text(encoding="utf-8"),
                "README（结论区块）": readme[a:b], "README（全文措辞）": readme}
    else:
        docs = {"report": (art / "report_preview.md").read_text(encoding="utf-8"),
                "README（结论区块）": (art / "readme_block_preview.md").read_text(encoding="utf-8")}
    ok_vals = allowed(art, cfg)
    fail = False
    for name, md in docs.items():
        bad_words = [w for w in BANNED if w in md]
        if "全文措辞" not in name:
            nums = numbers(md)
            miss = sorted({n for n in nums if n not in ok_vals})
            print(f"{name}：数字 {len(nums)} 个，无法溯源 {len(miss)} 个{('：' + ', '.join(miss)) if miss else ''}")
            fail |= bool(miss)
        print(f"{name}：禁用措辞 {len(bad_words)} 处{('：' + ', '.join(bad_words)) if bad_words else ''}")
        fail |= bool(bad_words)
    print("门禁结果：", "不通过" if fail else "通过")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
