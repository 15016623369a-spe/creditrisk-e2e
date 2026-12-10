#!/usr/bin/env bash
# 用法：bash scripts/run_all.sh [--smoke | --dev | --full]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
for s in 01_data_audit_and_split 02_duckdb_feature_eng 03_baseline_scorecard 04_gbdt_benchmark 05_stability_and_ablation 06_policy_simulation 07_proxy_audit; do
  echo "=== $s"; "$PY" "experiments/$s.py" "$@"
done
"$PY" scripts/derive_report_supplement.py "$@"   # 由已落盘产物派生报告补充统计，不训练模型
"$PY" scripts/build_report.py "$@"
"$PY" scripts/verify_traceability.py "$@"           # 交付门禁：报告 / README 数字溯源与措辞检查
