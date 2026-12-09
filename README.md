# CreditRisk-E2E：跨周期消费信贷违约风险建模与稳定性治理

基于 Kaggle 2024 **Home Credit - Credit Risk Model Stability**（约 152 万笔、92 周）：DuckDB 多层 Parquet 特征 → 按 `WEEK_NUM` 的真时间 OOT → WOE/LR 评分卡 → GBDT → 跨周 Gini Stability 与 PSI/CSI 漂移治理 → 通过率/坏账率/利润策略。规范见 [AGENTS.md](AGENTS.md)。

## 快速开始

```bash
conda env create -f environment.yml
conda activate creditrisk
pytest -v
bash scripts/run_all.sh --smoke
```

真实数据放好后（见 [scripts/download_instructions.md](scripts/download_instructions.md)）：

```bash
bash scripts/run_all.sh --dev
bash scripts/run_all.sh --full
```

> 项目上级目录名含冒号 `:`，Python `venv` 无法在其中创建虚拟环境，`PYTHONPATH` 也会被截断；因此使用命名 conda 环境，脚本自行定位项目根目录。依赖版本见 [requirements.txt](requirements.txt)。

## 三档运行规模

| 模式 | 样本 | Optuna | 产物目录 | 数据要求 |
|---|---|---|---|---|
| `--smoke` | 每周按 (周, 标签) 分层抽样，合计 3 万 | 3 轮 | `artifacts/smoke/` | 无真实数据时自动用合成夹具 |
| `--dev` | 同上，合计约 30 万 | 30 轮 | `artifacts/dev/` | 仅真实数据 |
| `--full` | 全量 | 15 轮 | `artifacts/`、`reports/` | 仅真实数据，校验规模与 92 周 |

每阶段耗时、峰值内存与硬件写入 `run_meta.json`。正式报告只能由 `--full` 的真实数据产物生成。

## 流程

| 脚本 | 内容 | 主要产物 |
|---|---|---|
| `01_data_audit_and_split.py` | 92 周违约率、多层表覆盖、未来日期审计、`WEEK_NUM` 切分 | `data_audit.json`、`weekly_bad_rate.png` |
| `02_duckdb_feature_eng.py` | 执行 `sql/*.sql`、业务特征、时间列拦截、Train 初筛、高 IV 拦截 | `feature_audit.json` |
| `03_baseline_scorecard.py` | 评分卡 V0（静态表）/ V1（+ 多表） | `scorecard_metrics.json`、`scorecard_table.csv` |
| `04_gbdt_benchmark.py` | Depth=2 取舍、V2–V4、SHAP | `gbdt_metrics.json`、`oot_weekly_gini.png`、`shap_beeswarm.png` |
| `05_stability_and_ablation.py` | 消融 A/B/C/D | `ablation_summary.json`、`drift_removal_before_after.png` |
| `06_policy_simulation.py` | OOT 权衡曲线、Swap、利润敏感性 | `policy_summary.json`、`swap_heat_table.png` |
| `07_proxy_audit.py` | 合规扩展：用合规特征预测性别，检测代理变量（审计模型不落盘、不入风控模型） | `proxy_audit.json`、`proxy_audit_features.csv` |

## 防穿越设计

- **切分**：Train `WEEK_NUM ≤ 63`，Valid `64–76`（早停、调参、冠军选择），OOT `≥ 77`（只做最终评估）。
- **日期**：`sql/00_macros.sql` 的 `norm()` 把所有 `*D` 日期列转为 `date_diff('day', 日期, date_decision)`，列名改为 `*_DAYS`；晚于审批日的值置为缺失，并在 `01` 中按列计数（含晚于审批日超过 50 年的哨兵值）。
- **硬拦截**：`case_id`、`WEEK_NUM`、`MONTH`、`date_decision`、未转换的 `*_数字D` 列和 DATE/TIMESTAMP 类型列，一旦进入特征集合，直接 `LeakageError`。
- **受保护属性**：`config.yaml` 的 `compliance.protected_attributes_dropped`（性别、婚姻/家庭状况）在 02 阶段、构建业务特征与初筛之前剔除，`leakage_guard` 训练前对其及全部聚合/衍生特征做硬拦截（`ComplianceError`）。年龄类特征（`protected_attributes_age`）保留在主流程，仅在 05 对照 E 的 Tier 2 中剔除；性别列只在对照 E 中事后读取，用于公平性审计。对照 E 的 Tier 0 指标复用 `artifacts/tier0/` 与 `data/processed/tier0/` 中剔除前的备份，缺少备份时对照 E 跳过。
- **拟合边界**：分箱、WOE、IV 筛选、类别编码、初筛全部只用 Train；对照 D 的漂移特征只在 Train→Valid 上识别。

## 与 AGENTS.md 的差异和取舍

- **未来日期白名单（经用户确认的例外）**：`dateofcredend_289D`、`dateofcredend_353D`、`contractmaturitydate_151D` 是审批时已知的合同计划到期日，保留为负天数（剩余期限），晚于审批日超过 50 年的哨兵值置空；见 `config.yaml` 的 `leakage.future_date_whitelist` 与 `data_audit.json`。
- **多出 2 个 SQL**：`05_other_depth1_features.sql`（借记卡/存款/其他账户）、`06_depth2_features.sql`（Depth=2，由 04 在 Valid 上决定是否采用）；`00_macros.sql` 是公共日期标准化宏。
- **按后缀批量写 SQL**：DuckDB 的 `COLUMNS(正则)` 让 P/A/D/M/L/T 各类列按规则批量聚合，不依赖逐列手写；少量业务特征引用了具体列名，需在真实数据上核对。
- **周度 PSI 门槛**：单周样本少于 1000 行时不计周度 PSI，避免小样本空箱造成误报。
- **冠军选择**：按 Valid Gini Stability；Optuna 目标为 Valid AUC。
- **分箱为自研**（决策树 + 单调合并），未引入 optbinning。
- **`ieee_cis`** 为可选扩展：按交易周次比例切分，没有多表 SQL，报告模板未针对它定制。
