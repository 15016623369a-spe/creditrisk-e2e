"""事后核验登记：从一个已复核的 git 提交读取 artifacts/*.csv 的内容，登记 SHA-256 与提交号。

只用于清单机制之前已经生成并复核过的产物；之后的运行由 scripts/run_stage.py 在阶段结束时登记。
读取的是提交里的文件，不是当前目录；提交中的 CSV 与 JSON 交叉核对不一致时拒绝登记。

用法：python scripts/register_outputs.py --from-commit <提交号>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reporting.outputs import REL, register_commit  # noqa: E402

STAGES = {
    "01_data_audit_and_split": ["weekly_bad_rate"],
    "03_baseline_scorecard": ["iv_table_v0", "iv_table_v1", "lift_scorecard_v1_oot", "scorecard_table", "scorecard_table_v0"],
    "04_gbdt_benchmark": ["lift_champion_oot", "optuna_history", "shap_importance"],
    "05_stability_and_ablation": ["compliance_tiers", "csi_train_vs_oot_monitor", "drift_d1_quadrant", "drift_governance_comparison",
                                  "drift_train_vs_valid", "fairness_by_sex", "model_ladder"],
    "06_policy_simulation": ["calibration_metrics", "ev_decision", "policy_frontier_oot", "policy_frozen_weekly", "profit_sensitivity", "swap_matrix"],
    "07_proxy_audit": ["proxy_audit_features"],
    "08_availability_comparison": ["availability_audit", "feature_delta_by_split", "retrain_comparison"],
    "09_paired_uncertainty": ["paired_comparisons", "paired_weekly"],
    "10_calibration_group_audit": ["breakeven_bands", "calibration_spw", "calibration_weekly", "group_calibration", "group_calibration_bins",
                                   "group_error_rates", "group_gaps", "policy_economics"],
    "11_rolling_backtest": ["rolling_folds", "rolling_metrics", "rolling_policy", "rolling_weekly"],
    "12_drift_factorial": ["drift_decomposition", "drift_factorial_v2", "drift_segment_outcomes", "drift_segments"]}
NOTES = ["basis = post_hoc 的条目是事后核验：摘要取自所列提交中的文件内容，不是生成时的记录；stage_code 与 run_id 取自同一提交中该阶段的 JSON 产物",
         "basis = stage_run 的条目由 scripts/run_stage.py 在阶段结束时登记"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-commit", required=True)
    files = register_commit(ROOT, ap.parse_args().from_commit,
                            {f"{n}.csv": f"experiments/{s}.py" for s, names in STAGES.items() for n in names}, NOTES)
    print(f"已从提交 {next(iter(files.values()))['commit'][:7]} 登记 {len(files)} 个 CSV：artifacts/{REL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
