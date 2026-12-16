# CreditRisk-E2E：跨周期消费信贷违约风险建模与稳定性治理

基于 Kaggle 2024 **Home Credit - Credit Risk Model Stability**（约 152 万笔申请、92 周）的端到端信贷风控项目：DuckDB 多层 Parquet 特征工程 → 按 `WEEK_NUM` 的真时间 OOT → WOE/LR 评分卡与 GBDT → 跨周 Gini Stability 与 PSI/CSI 漂移治理 → 受保护属性合规与公平性审计 → 概率校准与通过率/坏账率/利润策略仿真。完整复盘见 [reports/risk_modeling_report.md](reports/risk_modeling_report.md)，其中所有数字都由 `scripts/build_report.py` 从 `artifacts/*.json` / `*.csv` 自动生成。

<!-- KEY_RESULTS_START -->
## 全链路流程

```mermaid
flowchart LR
  A["多层级 Parquet 关系数仓<br/>152.7 万笔申请 · 92 周<br/>最大副表 credit_bureau_a_2 1.88 亿行"] --> B["DuckDB SQL 聚合<br/>Depth 0/1/2 · 日期转相对天数<br/>入模候选 410 个特征"]
  B --> C["硬门禁<br/>时间列 / 原始日期 / 受保护属性<br/>残障枚举值归并"]
  C --> D["真时间切分<br/>Train ≤63 · Valid ≤76 · OOT"]
  D --> E["V0–V4 模型演进<br/>WOE 评分卡 → LightGBM / XGBoost / CatBoost"]
  E --> F["稳定性治理<br/>Gini Stability · PSI/CSI<br/>多窗口向前回放 · 漂移消融矩阵"]
  E --> G["Fair Lending 与代理审计<br/>三档对照 · 性别 DIR · 代理检测"]
  E --> H["概率校准与策略仿真<br/>Platt / Isotonic · 单笔 EV · Swap-in/out"]
  H --> I["离线评分包与回放<br/>评分卡 · 冠军 · 校准器 · 冻结阈值<br/>批量 / 逐行打分一致"]
```

## 核心结论（OOT = WEEK_NUM ≥ 77 的盲测期）

1. **模型演进**：OOT AUC 评分卡 V0 0.7632 → 多表评分卡 V1 0.7843 → 冠军 V3（lgb_tuned）0.8688；OOT Gini Stability 0.5279 → 0.7152；事先指定的主比较 V3 − V1：OOT ΔAUC +0.0846，配对 DeLong 95% 区间 [0.0787, 0.0905]、2 周分块 [0.0763, 0.0948]；向前回放的 4 个开发折中冠军外层 AUC 高于 V1 的有 4 折（DeLong 区间下限 > 0 的 4 折，平均 ΔAUC +0.0688）。
2. **业务价值**：固定 80% 通过率，坏账率 1.08%（评分卡）→ 0.65%（GBDT）；冻结阈值（只在 Valid 拟合、逐笔执行）下通过率 78.68% → 90.17%、坏账率 1.06% → 1.03%，批准客群违约笔数 +163；事后等坏账率曲线上通过率 +11.02 个百分点，需要事先知道 OOT 标签，只作描述。冠军原始概率 OOT 平均 5.52%、实际 2.14%，Valid 上 Platt 校准后 2.56%，再用于单笔 EV 决策。
3. **稳定性治理**：124 个漂移特征中 80 个伴随 Train→Valid 缺失率突变（数据源覆盖切换），漂移以覆盖切换为主；四种方案中 OOT Gini Stability 最高的是基准（全特征）（0.7067），模型分 PSI 由基准 0.0385 降至最低 0.0015；CSI×SHAP 分级治理在 OOT AUC、Gini Stability 与 PSI 三项上全面优于一刀切剔除（0.7027 vs 0.6977）；多时间窗口消融（报告第 6 节 H）中满足事先规定可接受范围的组为 D5（ΔAUC -0.0004、Δ模型分 PSI -0.0092、ΔGini Stability +0.0286，稳定性改善落在同数量随机特征集合的波动范围内，证据弱），同数量放回时按重要度挑选相对随机保留的 ΔAUC -0.0001（4 折平均，含特征集合相同的 A 折）、-0.0001（可比较的 3 折平均），可比较的 3 折中 D3 的 AUC 更高 1 折、更低 2 折。
4. **合规与公平**：剔除性别/婚姻/家庭状况并归并残障枚举值后（R0 → R2），XGBoost 的性别 DIR（80% 通过率）0.8756 → 0.9598，OOT AUC 变化 -0.0042；主流程冠军 V3 的 DIR 0.9552；代理检测显示合规特征仍能以 AUC 0.8166 还原性别，但冠军模型分对性别的 AUC 仅 0.5357。

| OOT 逐周 Gini | 冠军 SHAP | Swap-in / Swap-out |
|---|---|---|
| ![OOT weekly Gini](artifacts/oot_weekly_gini.png) | ![SHAP beeswarm](artifacts/shap_beeswarm.png) | ![Swap heat table](artifacts/swap_heat_table.png) |
<!-- KEY_RESULTS_END -->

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

依赖版本见 [requirements.txt](requirements.txt)。脚本会自行把项目根目录加入 `sys.path`，无需设置 `PYTHONPATH`。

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
| `scripts/preflight.py` | 运行前检查：依赖、原始表与必要字段、可用性规则引用的字段、配置、研究基准缓存状态 | `preflight.json` |
| `01_data_audit_and_split.py` | 92 周违约率、多层表覆盖、未来日期审计、`WEEK_NUM` 切分 | `data_audit.json`、`weekly_bad_rate.png` |
| `02_duckdb_feature_eng.py` | 执行 `sql/*.sql`、业务特征、时间列与受保护属性拦截、Train 初筛、高 IV 拦截 | `feature_audit.json` |
| `03_baseline_scorecard.py` | 评分卡 V0（静态表）/ V1（+ 多表） | `scorecard_metrics.json`、`scorecard_table.csv` |
| `04_gbdt_benchmark.py` | Depth=2 取舍、V2–V4、冠军 SHAP、模型落盘 | `gbdt_metrics.json`、`oot_weekly_gini.png`、`shap_beeswarm.png` |
| `build_references.py` | 合规研究基准 R0/R1/R3：同一切分、可用性规则与训练函数下重建，输入清单一致时复用缓存 | `references/<组别>/manifest.json`、`metrics.json` |
| `05_stability_and_ablation.py` | 消融 A–E：穿越危害、随机 vs 时间切分、模型阶梯、分级漂移治理（D1 CSI×SHAP / D2 时间衰减）、合规三档对照；跨周期数据形态审计 | `ablation_summary.json`、`split_profile_audit.json`、`drift_removal_before_after.png` |
| `06_policy_simulation.py` | 三种策略口径（固定配额 / Valid 冻结阈值 / 事后曲线）、Swap-in/out、利润敏感性、概率校准、单笔 EV 决策 | `policy_summary.json`、`policy_thresholds.json`、`policy_frozen_weekly.csv`、`calibration_curve.png` |
| `07_proxy_audit.py` | 用合规特征预测性别的代理变量检测、收入类型合规审计（审计模型不落盘、不入风控模型） | `proxy_audit.json`、`proxy_audit_features.csv` |
| `08_availability_comparison.py` | 审批时可用性规则四级别对照（冻结算法参数，只改数据规则） | `availability_audit.csv`、`feature_delta_by_split.csv`、`retrain_comparison.csv` |
| `09_paired_uncertainty.py` | 模型差异的配对区间：配对 DeLong + 按连续周的移动块自助法（多种块长），逐周胜负、最差周、逐周剔除；主比较事先指定，只对已落盘预测重采样 | `paired_comparisons.csv`、`paired_weekly.csv`、`uncertainty_summary.json`、`paired_auc_intervals.png` |
| `10_calibration_group_audit.py` | 分群校准、三种策略下的分组误拒率与风险拦截率、盈亏平衡点附近分段、单位经济、`scale_pos_weight` 对照（分组列只用于事后审计） | `calibration_audit.json`、`group_calibration.csv`、`group_error_rates.csv`、`breakeven_bands.csv`、`policy_economics.csv`、`calibration_group_audit.png` |
| `11_rolling_backtest.py` | 多时间窗口向前回放：每折分开训练、选模（早停 / 调参 / 冠军）、校准与策略拟合窗口，外层只做评估；假设性标签延迟 0 / 4 / 8 / 12 周；原三段切分上逐值复现主流程 | `rolling_folds.csv`、`rolling_metrics.csv`、`rolling_policy.csv`、`rolling_weekly.csv`、`rolling_summary.json`、`rolling_backtest.png` |
| `12_drift_factorial.py` | 新版漂移消融矩阵 D0–D5（同参数、同折、同特征预算，随机保留对照）与覆盖 / 已观测取值 / 客群内漂移拆解 | `drift_factorial_v2.csv`、`drift_factorial_summary.json`、`drift_decomposition.csv`、`drift_segments.csv`、`drift_segment_outcomes.csv`、`drift_factorial_v2.png` |
| `13_scoring_replay.py` | 离线评分包与端到端评分回放：导出前逐值核对 03 / 04 / 06，只从包目录加载后比较训练流水线 / 批量 / 逐行单独打分，重放 OOT 全部冻结阈值决策，检查未见类别、缺失、缺列与类型错误，并演示批次内秩平均依赖批次构成（评分包只存本地，不入库） | `scoring_replay.json` |
| `scripts/derive_report_supplement.py` | 由已落盘产物派生报告补充统计（不训练模型） | `report_supplement.json` |
| `scripts/build_report.py` | 生成复盘报告与本 README 的结论区块，并自检未渲染占位符 | `reports/risk_modeling_report.md` |

## 防穿越与合规设计

- **切分**：Train `WEEK_NUM ≤ 63`，Valid `64–76`（早停、调参、冠军选择、校准器拟合），OOT `≥ 77`（只做最终评估）。
- **审批时可用性**：`configs/feature_availability.yaml` 为每张表登记事件时间与规则，在原始视图层执行——审批后才创建的历史申请及其子记录整行剔除，结果晚于审批日的状态类字段遮罩（比例特征的分子分母同步排除），审批所在月之后的征信还款期记录剔除或遮罩；无法按行验证的来源单列。规则级别 `old / applprev_rows / full / conservative`，主流程为 `full`，`08` 做四级别对照。
- **日期**：`sql/00_macros.sql` 的 `norm()` 把所有 `*D` 日期列转为 `date_diff('day', 日期, date_decision)`，列名改为 `*_DAYS`；晚于审批日的值置为缺失并在 `01` 中按列计数（含晚于审批日超过 50 年的哨兵值）。审批时已知的合同计划到期日经业务语义核查登记为白名单，保留为负天数（剩余期限）。
- **硬拦截**：`case_id`、`WEEK_NUM`、`MONTH`、`date_decision`、未转换的 `*_数字D` 列和 DATE/TIMESTAMP 类型列，一旦进入特征集合，直接 `LeakageError`。
- **受保护属性**：`configs/config.yaml` 的 `compliance.protected_attributes_dropped`（性别、婚姻/家庭状况）在 02 阶段、构建业务特征与初筛之前剔除，`leakage_guard` 训练前对其及全部聚合/衍生特征做硬拦截（`ComplianceError`）。收入类型中的残障枚举值在原始视图层归并为 `OTHER`，并断言入模数据中不再出现。年龄类特征保留在主流程，仅在对照 E 的 R3 中剔除；性别列只在事后公平性审计中读取。
- **拟合边界**：分箱、WOE、IV 筛选、类别编码、初筛全部只用 Train；漂移特征识别只看 Train→Valid；校准器与决策阈值只在 Valid 上拟合。

## 复现与基准

- 从零运行只需版本化代码与原始数据：合规研究基准 R0/R1/R3 由 `build_references.py` 在流水线中自动重建，按原始文件、切分、规则、代码、参数、环境的内容哈希判定是否复用缓存，加载时校验预测哈希、ID、标签与切分；`tests/test_clean_run.py` 在隔离目录中用合成数据跑通整条 smoke 流水线。
- 客户级预测与模型只保存在本地 `data/processed/`，不入库；仓库只含代码、聚合结果与图表。
- 历史结果保存在 `artifacts/history/` 与 `reports/history/`（提交 `ba6b117`，引入可用性规则之前），当前流水线不读取它们。
- **离线评分包**：`13_scoring_replay.py` 把评分卡的分箱与系数、冠军模型与编码字典、Platt 参数、冻结阈值和内容哈希导出到本地 `data/processed/scoring_package/`，之后只从这个目录加载、逐行独立打分（不用批次内排名），与训练流水线、逐行单独打分、打乱批次的结果逐值核对。阈值与校准参数放在单独的交付清单中，加载时先核对交付清单摘要（登记在 `artifacts/scoring_replay.json`）、包版本与每个模型文件的 SHA-256，篡改评分卡、树模型、编码字典、阈值或校准参数都会在打分前被拒绝；批次内秩平均（V4_rank_avg）依赖批次构成，不放进评分包。评分包从特征表的一行开始，不重放原始多表 SQL。
- **报告两层溯源**：第一层检查报告中的每个数字都能在产物中找到；第二层（`src/reporting/`）给结论摘要、核心表格、README 结论区块与模型说明书中的关键数字登记来源文件与键、模型、切分、策略、单位和小数位，门禁从产物重新取值后到指定行列或标签处核对，并要求被引用产物属于同一次运行。门禁还会对真实报告注入“互换模型”“Valid 值填入 OOT 列”“相对变化写成百分点”三类错误，确认第二层都能检出（第一层发现不了）。逐项结果写入 `reports/report_provenance.json`。每个产物还在生成时记录配置、可用性规则、原始数据内容、共享代码与阶段脚本的摘要，门禁把这些已记录的清单与当前输入比对：改了配置或代码却没有重跑，门禁失败。
- **CSV 产物的摘要清单**：每个 CSV 的 SHA-256、所属阶段与运行编号登记在 `artifacts/manifest/outputs.json`。门禁只读这份清单：文件缺失、没有登记或内容不同都会失败；配对统计（09）与向前回放（11）的 CSV 还要和同阶段 JSON 逐项核对。`run_all.sh` 通过 `scripts/run_stage.py` 在每个阶段成功结束后登记；当前正式产物早于这一机制，由 `scripts/register_outputs.py` 从已复核的提交 `c2d32ad` 中读取文件内容做事后登记，清单中标为 `post_hoc`。
- **模型说明书**：[reports/model_card.md](reports/model_card.md) 由产物生成，说明用途与边界、数据、输入、性能与不确定性、校准与阈值、公平性审计、稳定性与已知局限。
- **运行失败时**：`preflight.py` 报缺依赖、原始表或字段时按提示补齐；报“过期产物”时按提示重跑生成它的上游阶段；`verify_traceability.py` 不通过时不应发布报告——第一层失败通常是报告改动后引用了产物中没有的值，第二层失败说明某个关键位置的数字与登记的模型、切分或单位不符；报 CSV “没有登记摘要”或“内容与登记的摘要不一致”时，用 `python scripts/run_stage.py <阶段名> --full` 重跑所属阶段（直接运行 `experiments/*.py` 不会登记）。全量运行中向前回放（11）耗时最长，各阶段耗时见报告“运行环境”一节；系统休眠会暂停运行。

## 关键工程设计与业务取舍

- **按后缀批量写 SQL**：DuckDB 的 `COLUMNS(正则)` 让 P/A/D/M/L/T 各类列按规则批量聚合，少量业务特征引用具体列名；`00_macros.sql` 是公共日期标准化宏，`05_other_depth1_features.sql`、`06_depth2_features.sql` 覆盖其余 Depth=1 表与 Depth=2 表（Depth=2 由 04 在 Valid 上决定是否采用）。
- **周度 PSI 门槛**：单周样本少于 1000 行时不计周度 PSI，避免小样本空箱造成误报。
- **冠军选择**：按 Valid Gini Stability；Optuna 目标为 Valid AUC。15 个 OOT 周下斜率的标准误与斜率本身同量级，模型间的 Stability 差距需谨慎解读（报告第 8 节）。
- **分箱为自研**（决策树 + 单调合并），未引入 optbinning。
- **三种策略口径分开报告**：固定配额（OOT 内部排名）、冻结阈值（只在 Valid 拟合、逐笔执行，执行时不用任何 OOT 标签）、事后等坏账率曲线（用 OOT 标签反查，只作描述）。
- **概率与决策分离**：GBDT 原始概率不直接用于定价；EV 决策使用在 Valid 上校准后的概率。
- **模型差异带区间**：主比较（冠军 vs 评分卡 V1）事先指定；ΔAUC 同时给出配对 DeLong 与按连续周的移动块自助法区间，所有模型共用同一批周抽样，策略指标先配对求差再取分位数；探索性对照做 Holm 校正，区间跨零不解读为等效。
- **分群诊断不回流**：性别列只用于事后审计；分群校准、误拒率（P(拒绝 | 未违约, 组)）与风险拦截率（P(拒绝 | 违约, 组)）只作诊断，不进入模型、校准器或阈值。
- **一个窗口不承担全部选择**：向前回放的每折依次排出训练、选模、校准、策略拟合与外层回放窗口，窗口违约数不足时按事先规定的规则扩窗，不事后挑切法；77–91 已被多次查看，复查折不当作新的盲测。
- **漂移治理拆开因素**：同参数、同折下比较删除、只删覆盖变化、按重要度放回与同数量随机放回、时间衰减，可接受性按事先写入配置的损失上限判断；拆解只描述覆盖与取值变化，不推断原因。
- **`ieee_cis`** 为可选扩展：按交易周次比例切分，没有多表 SQL，报告模板未针对它定制。
