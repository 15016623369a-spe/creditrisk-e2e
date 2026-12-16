#!/usr/bin/env bash
# 用法：bash scripts/run_all.sh [--smoke | --dev | --full]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
"$PY" scripts/preflight.py "$@"                    # 运行前检查：依赖、原始数据、字段、配置与研究基准缓存状态
for s in 01_data_audit_and_split 02_duckdb_feature_eng 03_baseline_scorecard 04_gbdt_benchmark build_references 05_stability_and_ablation 06_policy_simulation 07_proxy_audit 08_availability_comparison 09_paired_uncertainty 10_calibration_group_audit 11_rolling_backtest 12_drift_factorial 13_scoring_replay; do
  echo "=== $s"; "$PY" scripts/run_stage.py "$s" "$@"   # 成功后登记该阶段写出的 CSV 摘要
done
"$PY" scripts/derive_report_supplement.py "$@"   # 由已落盘产物派生报告补充统计，不训练模型
"$PY" scripts/build_report.py "$@"
"$PY" scripts/verify_traceability.py "$@"           # 交付门禁：报告 / README 数字溯源与措辞检查
