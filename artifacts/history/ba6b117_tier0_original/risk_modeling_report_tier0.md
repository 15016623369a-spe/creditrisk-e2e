# 跨周期消费信贷违约风险建模与稳定性治理复盘报告

## 1. 结论摘要

- OOT（WEEK_NUM ≥ 77）上，LR 评分卡 V1：AUC 0.7842、KS 0.4326、Gini Stability 0.5277；冠军 GBDT V4_xgb（xgb，单模型中 Valid Gini Stability 最高（OOT 不参与选择））：AUC 0.8713、KS 0.5829、Gini Stability 0.7184，逐周 Gini 斜率 +0.0022。
- 多表 SQL 特征使评分卡 OOT Gini Stability 从 0.4911（V0）变为 0.5277（V1）。
- 通过率固定 70%：坏账率 0.85% → 0.42%（-0.43pp）；坏账率锚定评分卡水平时，通过率 70.00% → 86.82%（+16.82pp）。
- 通过率固定 80%：坏账率 1.08% → 0.63%（-0.45pp）；坏账率锚定评分卡水平时，通过率 80.00% → 91.38%（+11.38pp）。
- 通过率固定 85%：坏账率 1.23% → 0.78%（-0.45pp）；坏账率锚定评分卡水平时，通过率 85.00% → 93.59%（+8.59pp）。
- 利润数字依赖第 7 节的人工假设，只能做相对比较，不是财务预测。

## 2. 数据与真时间切分

- 样本：1,526,659 行，92 周（全量），整体违约率 3.14%，单周违约率区间 1.77%–5.21%。
- 切分：WEEK_NUM 严格升序（真时间 OOT）；`WEEK_NUM`、`MONTH`、`date_decision` 只用于切分、日期差与逐周评估，不入模。

| 切分 | 周次 | 样本数 | 违约率 |
|---|---|---|---|
| train | 0–63 | 1,282,082 | 3.32% |
| valid | 64–76 | 85,116 | 2.42% |
| oot | 77–91 | 159,461 | 2.14% |

多层表覆盖（当前样本内）：

| 表 | Depth | 分片数 | 记录数 | 覆盖客户数 |
|---|---|---|---|---|
| static_0 | 0 | 2 | 1,526,659 | 1,526,659 |
| static_cb_0 | 0 | 1 | 1,500,476 | 1,500,476 |
| applprev_1 | 1 | 2 | 6,525,979 | 1,221,522 |
| credit_bureau_a_1 | 1 | 4 | 15,940,537 | 1,386,273 |
| credit_bureau_b_1 | 1 | 1 | 85,791 | 36,500 |
| person_1 | 1 | 1 | 2,973,991 | 1,526,659 |
| tax_registry_a_1 | 1 | 1 | 3,275,770 | 457,934 |
| tax_registry_b_1 | 1 | 1 | 1,107,933 | 150,732 |
| tax_registry_c_1 | 1 | 1 | 3,343,800 | 482,265 |
| debitcard_1 | 1 | 1 | 157,302 | 111,772 |
| deposit_1 | 1 | 1 | 145,086 | 105,111 |
| other_1 | 1 | 1 | 51,109 | 51,109 |
| applprev_2 | 2 | 1 | 14,075,487 | 1,221,522 |
| person_2 | 2 | 1 | 1,643,410 | 1,435,105 |
| credit_bureau_a_2 | 2 | 11 | 188,298,452 | 1,385,288 |
| credit_bureau_b_2 | 2 | 1 | 1,286,755 | 36,447 |

**未来日期治理**：非白名单 D 日期列中晚于审批日的值与白名单列中的哨兵占位值合计 14,844,945 个，已在 SQL 标准化时置为缺失；晚于审批日超过 50 年的极端占位值（所有列）共 815 个。

| 表 | D 日期列数 | 置空值数 | 涉及列（未来值数 / 最远天数） |
|---|---|---|---|
| static_0 | 15 | 502,038 | datefirstoffer_1144D: 1,942 / 13, datelastunpaid_3546854D: 28,221 / 13, dtlastpmtallstes_4499206D: 126,627 / 13, firstclxcampaign_1125D: 37,006 / 14, firstdatedue_489D: 6,912 / 47, lastactivateddate_801D: 15,219 / 14, lastapplicationdate_877D: 114,236 / 14, lastapprdate_640D: 34,241 / 14, lastdelinqdate_224D: 29,245 / 13, lastrejectdate_50D: 38,799 / 14, lastrepayingdate_696D: 1,979 / 13, maxdpdinstldate_3546855D: 12,710 / 13, payvacationpostpone_4187118D: 212 / 12, validfrom_1069D: 54,689 / 14 |
| static_cb_0 | 9 | 1,737,856 | assignmentdate_238D: 20,489 / 14, assignmentdate_4527235D: 114,978 / 14, assignmentdate_4955616D: 2 / 4, responsedate_1012D: 718,048 / 14, responsedate_4527233D: 660,327 / 14, responsedate_4917613D: 224,012 / 14 |
| applprev_1 | 7 | 804,430 | approvaldate_319D: 37,383 / 14, creationdate_885D: 140,040 / 14, dateactivated_425D: 16,669 / 14, dtlastpmt_581D: 42,009 / 14, dtlastpmtallstes_3545839D: 355,368 / 14, employedfrom_700D: 4 / 12, firstnonzeroinstldate_307D: 212,957 / 47 |
| credit_bureau_a_1 | 12 | 7,635,187 | dateofcredend_289D（白名单）: 2,630,412 / 28697, dateofcredend_353D（白名单）: 462,148 / 28796, dateofcredstart_181D: 2,472 / 14, dateofcredstart_739D: 22,501 / 316, dateofrealrepmt_138D: 32,224 / 28658, lastupdate_1112D: 1,769,226 / 14, lastupdate_388D: 69,482 / 14, numberofoverdueinstlmaxdat_148D: 1,024 / 13, numberofoverdueinstlmaxdat_641D: 33,376 / 14, overdueamountmax2date_1002D: 806 / 13, overdueamountmax2date_1142D: 24,203 / 14, refreshdate_3813885D: 5,679,066 / 14 |
| credit_bureau_b_1 | 3 | 73,494 | contractdate_551D: 741 / 14, contractmaturitydate_151D（白名单）: 79,359 / 9138, lastupdate_260D: 72,753 / 14 |
| person_1 | 3 | 316 | empl_employedfrom_271D: 316 / 13 |
| tax_registry_a_1 | 1 | 3,275,770 | recorddate_4527225D: 3,275,770 / 14 |
| tax_registry_b_1 | 1 | 80,672 | deductiondate_4917603D: 80,672 / 13 |
| tax_registry_c_1 | 1 | 726,355 | processingdate_168D: 726,355 / 14 |
| debitcard_1 | 1 | 0 | - |
| deposit_1 | 2 | 509 | contractenddate_991D: 509 / 424 |
| person_2 | 1 | 0 | - |
| credit_bureau_b_2 | 1 | 8,318 | pmts_date_1107D: 8,318 / 14 |

**未来日期白名单**（经用户确认，是对 AGENTS.md 2.2 未来日期拦截规则的显式例外）：非白名单 D 列晚于审批日一律置空；白名单列为审批时已知的合同计划到期日，保留为带符号天数（负值 = 距计划到期的剩余天数），晚于审批日超过 50 年的哨兵占位值置空。白名单列共保留未来值 3,171,112 个。

| 列 | 业务含义 | 未来值数 | 哨兵置空数 | 最远天数 |
|---|---|---|---|---|
| dateofcredend_289D | 征信 A 表：在贷（active）合同的计划到期日，审批时已知，负天数=存量合同剩余期限 | 2,630,412 | 6 | 28697 |
| dateofcredend_353D | 征信 A 表：已结清（closed）合同的原定到期日，提前结清时晚于审批日，负天数=原定剩余期限 | 462,148 | 801 | 28796 |
| contractmaturitydate_151D | 征信 B 表：在贷合同的到期日，审批时已知，负天数=存量合同剩余期限 | 79,359 | 0 | 9138 |

- 非白名单列中，晚于审批日的值最远为 28658 天（共 45 列），全部已置空。

## 3. DuckDB 多表特征与防穿越审计

| SQL | 分组 | 特征数 | 覆盖率 | 耗时(s) |
|---|---|---|---|---|
| 01_static_and_date_norm.sql | static | 219 | 100.00% | 14.4 |
| 02_applprev_features.sql | depth1 | 82 | 80.01% | 4.5 |
| 03_credit_bureau_features.sql | depth1 | 229 | 90.98% | 21.6 |
| 04_tax_person_features.sql | depth1 | 57 | 100.00% | 9.1 |
| 05_other_depth1_features.sql | depth1 | 36 | 9.23% | 3.7 |
| 06_depth2_features.sql | depth2 | 45 | 99.80% | 15.5 |

- 初筛（仅 Train，不用标签）：681 → 414；常量 53、缺失率 > 阈值 153、高相关 61。最终分组：static 163、depth1 221、depth2 28。
- 高 IV 拦截（阈值 0.5，基于 200,000 行 Train 抽样）：

| 特征 | IV | 处置 | 理由 |
|---|---|---|---|
| PER0_registaddr_zipcode_184M | 0.6741 | blocked | 未经人工核查，自动剔除 |
| PER0_contaddr_zipcode_807M | 0.6711 | blocked | 未经人工核查，自动剔除 |

- Train→Valid 缺失率突变告警 105 个（仅告警）。

## 4. 评分卡（V1）

筛选漏斗：候选 384 → 去高缺失 371 → 可分箱 354 → IV 达标 220 → 相关性筛选 111 → 入模 18。最大 VIF 3.09；系数全部为正：True；因系数反号剔除 11 个。打分明细见 `artifacts/scorecard_table.csv`。

**刻度**：Base Score 600、Base Odds 1/15（bad:good）、PDO 20；分数 = A − B·ln(bad:good odds)，B = PDO/ln2 = 28.8539，A = 521.8622。分数越高风险越低，每高 20 分 bad:good 赔率减半。

OOT 分数分布：

| 模型 | 样本数 | min | P5 | P25 | P50 | P75 | P95 | max |
|---|---|---|---|---|---|---|---|---|
| V0 | 159,461 | 522.0 | 581.6 | 611.8 | 629.1 | 638.0 | 655.6 | 675.0 |
| V1 | 159,461 | 515.3 | 580.0 | 613.2 | 633.2 | 648.1 | 662.5 | 680.3 |

**评分卡 V1 核心入模变量摘要表**（全部 18 个，按 IV 降序；分值跨度 = 该变量各箱分值的 max − min）：

| 排名 | 特征 | 分组 | IV | LR 系数 | 箱数 | 分值跨度 |
|---|---|---|---|---|---|---|
| 1 | `avgdpdtolclosure24_3658938P` | static | 0.3048 | 0.1020 | 5 | 5.04 |
| 2 | `APP_maxdpdtolerance_577P_mean` | depth1 | 0.2836 | 0.2447 | 6 | 12.42 |
| 3 | `CBA_dpdmax_757P_mean` | depth1 | 0.2798 | 0.4613 | 7 | 22.60 |
| 4 | `CBA_dpdmax_139P_max` | depth1 | 0.2658 | 0.5109 | 6 | 23.89 |
| 5 | `maxdbddpdtollast12m_3658940P` | static | 0.2471 | 0.2139 | 7 | 12.56 |
| 6 | `CBA_overdueamountmax2_14A_mean` | depth1 | 0.2075 | 0.1083 | 7 | 4.05 |
| 7 | `APP_STATUS_D_RATE` | depth1 | 0.2046 | 0.1380 | 6 | 4.28 |
| 8 | `CBA_numberofoverdueinstlmaxdat_148_DAYS_min` | depth1 | 0.1898 | 0.1592 | 7 | 7.97 |
| 9 | `APP_REJECT_REASON_RATE` | depth1 | 0.1805 | 0.2705 | 6 | 8.50 |
| 10 | `maxdbddpdtollast6m_4187119P` | static | 0.1801 | 0.0707 | 6 | 3.66 |
| 11 | `lastst_736L` | static | 0.1525 | 0.1359 | 5 | 3.76 |
| 12 | `avgmaxdpdlast9m_3716943P` | static | 0.1473 | 0.0596 | 3 | 2.05 |
| 13 | `APP_STATUS_D_CNT_W365` | depth1 | 0.1438 | 0.0449 | 4 | 1.51 |
| 14 | `avgdbdtollast24m_4525197P` | static | 0.1428 | 0.0650 | 5 | 2.90 |
| 15 | `numinstlallpaidearly3d_817L` | static | 0.1210 | 0.6690 | 7 | 26.58 |
| 16 | `avgdbddpdlast3m_4187120P` | static | 0.1097 | 0.1039 | 5 | 3.72 |
| 17 | `days120_123L` | static | 0.1087 | 0.6035 | 7 | 19.67 |
| 18 | `mobilephncnt_593L` | static | 0.1022 | 0.3158 | 4 | 8.55 |

## 5. 模型演进阶梯（对照 C）

| 版本 | 模型 | 特征数² | Train AUC | Valid AUC | OOT AUC | OOT KS | OOT Lift@10% | Valid Stability | OOT Stability | OOT 斜率 | OOT PSI | 训练耗时(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 | LR scorecard | 22（候选 163） | 0.7395 | 0.7514 | 0.7632 | 0.4043 | 3.72 | 0.4700 | 0.4911 | +0.0032 | 0.0545 | 36.3 |
| V1 | LR scorecard | 18（候选 384） | 0.7541 | 0.7739 | 0.7842 | 0.4326 | 4.02 | 0.5106 | 0.5277 | +0.0055 | 0.0512 | 88.0 |
| V2 | lgb_default | 412 | 0.9104 | 0.8583 | 0.8683 | 0.5825 | 5.68 | 0.6791 | 0.7132 | +0.0021 | 0.0454 | 90.2 |
| V3 | lgb_tuned | 323 | 0.9160 | 0.8623 | 0.8733 | 0.5871 | 5.82 | 0.6898 | 0.7214 | +0.0029 | 0.0332 | 189.0 |
| V4_xgb | xgb | 412 | 0.8954 | 0.8608 | 0.8713 | 0.5829 | 5.80 | 0.6924 | 0.7184 | +0.0022 | 0.0610 | 206.8 |
| V4_cat | cat | 412 | 0.8710 | 0.8596 | 0.8696 | 0.5846 | 5.75 | 0.6896 | 0.7148 | +0.0025 | 0.0589 | 2395.7 |
| V4_rank_avg | rank average (V3 + XGB + CatBoost) | - | 0.8973 | 0.8642 | 0.8752 | 0.5934 | 5.89 | 0.6976 | 0.7258 | +0.0026 | n/a¹ | 2791.5 |

- Depth=2 特征（28 个）：Valid Gini Stability 0.6790 → 0.6791，采用。
- V3：Optuna 15 轮（目标 Valid AUC），搜索 1786 秒，特征 412 → 323。
- Rank Averaging 相对冠军：OOT AUC +0.0038，OOT Gini Stability +0.0075。
- Valid 用于早停、调参与冠军选择，其指标对 GBDT 偏乐观，以 OOT 为准。
- ¹ Rank Averaging 的分数是各切分内部的百分位秩，分布按构造恒为均匀，模型分 PSI 不可比，故不列出；它也不参与冠军选择（冠军只在单模型中选）。
- ² 评分卡 V0/V1 的特征数为最终实际入模数，括号内为进入评分卡筛选的候选数；筛选依次为 Train 缺失率 > 90% 剔除、单调分箱、IV ≥ 0.02、|r| > 0.75 的特征对保留高 IV 者、VIF < 5 与系数反号剔除（见第 4 节）。GBDT 各行为输入特征数。

**冠军模型 V4_xgb（xgb）Top 10 SHAP 特征贡献表**：

| 排名 | 特征 | 分组 | 平均绝对 SHAP 值 |
|---|---|---|---|
| 1 | `PER0_sex_738L` | depth1 | 0.2185 |
| 2 | `pmtnum_254L` | static | 0.1358 |
| 3 | `avgdpdtolclosure24_3658938P` | static | 0.1284 |
| 4 | `D2CBA_pmts_dpd_303P_mean` | depth2 | 0.1281 |
| 5 | `PER0_incometype_1044T` | depth1 | 0.1179 |
| 6 | `mobilephncnt_593L` | static | 0.1028 |
| 7 | `CBA_dateofcredstart_739_DAYS_max` | depth1 | 0.1006 |
| 8 | `D2CBA_pmts_dpd_1073P_mean` | depth2 | 0.0921 |
| 9 | `APP_STATUS_D_RATE` | depth1 | 0.0912 |
| 10 | `D2CBA_pmts_overdue_1140A_mean` | depth2 | 0.0801 |

> 计算口径：Valid 随机抽样 5,000 行；原生 TreeSHAP 贡献（LightGBM pred_contrib / XGBoost pred_contribs / CatBoost ShapValues），截断到 best_iter；SHAP 值为 log-odds 尺度，可加性校验（贡献和 + 基准值 = 预测 log-odds）最大误差 1.5e-05。

## 6. 消融实验

参照模型：LightGBM 默认参数（同 V2 特征集）。

### A. 日期 / WOE 穿越危害（沙盒）

差值 = 错误做法 − 正确做法（OOT）。

| 实验 | 指标 | 错误做法 | 正确做法 | 差值 |
|---|---|---|---|---|
| 保留绝对日历日期 | auc | 0.8686 | 0.8683 | +0.0003 |
| 保留绝对日历日期 | ks | 0.5780 | 0.5825 | -0.0045 |
| 保留绝对日历日期 | stability | 0.7123 | 0.7132 | -0.0009 |
| 保留绝对日历日期 | slope_a | 0.0023 | 0.0021 | +0.0002 |
| 保留绝对日历日期 | psi_vs_train | 0.0613 | 0.0454 | +0.0160 |
| 全量先拟合 WOE | auc | 0.7943 | 0.7926 | +0.0017 |
| 全量先拟合 WOE | ks | 0.4463 | 0.4475 | -0.0011 |
| 全量先拟合 WOE | stability | 0.5533 | 0.5488 | +0.0044 |
| 全量先拟合 WOE | slope_a | 0.0059 | 0.0057 | +0.0003 |
| 全量先拟合 WOE | psi_vs_train | 0.0682 | 0.0615 | +0.0067 |

> 保留绝对日历日期（错误做法）：额外加入 WEEK_NUM、审批日与静态表日期的绝对日历值（epoch 天数）；全量先拟合 WOE（错误做法）：分箱/WOE/IV 筛选在 Train+Valid+OOT 全部行上拟合，LR 均只在 Train 上训练（400,000 行）。

### B. 随机切分 vs 真时间 OOT

| 指标 | 随机分层留出集 | WEEK_NUM OOT | 随机 − 真时间 |
|---|---|---|---|
| auc | 0.8597 | 0.8683 | -0.0086 |
| ks | 0.5613 | 0.5825 | -0.0212 |
| stability | 0.6886 | 0.7132 | -0.0246 |
| slope_a | 0.0011 | 0.0021 | -0.0010 |
| psi_vs_train | 0.0000 | 0.0454 | -0.0453 |

> 随机切分的“OOT”为随机 15% 留出集（横跨全部周次）；差值为正即随机切分高估了上线表现

### D. Train→Valid 漂移特征剔除治理

识别规则：Train→Valid CSI > 0.25 或单周 PSI > 0.25（单周样本 ≥ 1,000 才计，本次计入 12 周）。剔除 124 个，前 15 个：`CBA_refreshdate_3813885_DAYS_max`, `APP_postype_4733339M_nuniq`, `birthdate_574_DAYS`, `pmtscount_423L`, `pmtssum_45A`, `TAXC_employername_160M_nuniq`, `TAXC_CNT`, `TAXC_pmtamount_36A_max`, `TAXC_pmtamount_36A_mean`, `TAXC_pmtamount_36A_sum`, `TAXC_processingdate_168_DAYS_min`, `TAXC_processingdate_168_DAYS_max`, `CBA_refreshdate_3813885_DAYS_min`, `PER0_contaddr_district_15M`, `PER0_registaddr_district_1083M` 等（完整列表见 `ablation_summary.json` 与 `drift_train_vs_valid.csv`）。OOT 只用于事后评估。

| 切分 | 指标 | 剔除前 | 剔除后 | 变化 |
|---|---|---|---|---|
| valid | auc | 0.8583 | 0.8525 | -0.0058 |
| valid | ks | 0.5577 | 0.5543 | -0.0035 |
| valid | stability | 0.6791 | 0.6618 | -0.0174 |
| valid | slope_a | 0.0066 | 0.0085 | +0.0019 |
| valid | residual_std | 0.0421 | 0.0469 | +0.0048 |
| valid | psi_vs_train | 0.0300 | 0.0076 | -0.0224 |
| oot | auc | 0.8683 | 0.8642 | -0.0041 |
| oot | ks | 0.5825 | 0.5721 | -0.0103 |
| oot | stability | 0.7132 | 0.7057 | -0.0075 |
| oot | slope_a | 0.0021 | 0.0013 | -0.0008 |
| oot | residual_std | 0.0330 | 0.0322 | -0.0008 |
| oot | psi_vs_train | 0.0454 | 0.0041 | -0.0412 |

- 监控（不参与决策）：Train→OOT 最大 CSI 11.3956，超过阈值 117 个；前 3 位：`CBA_refreshdate_3813885_DAYS_max`（11.40）、`APP_postype_4733339M_nuniq`（6.89）、`birthdate_574_DAYS`（5.41）（见 `csi_train_vs_oot_monitor.csv`）。

## 7. 策略仿真（OOT）

冠军模型：V4_xgb；放款额字段：`credamount_770A`。

| 通过率 | Swap-in 人数 | Swap-in 坏账率 | Swap-out 人数 | Swap-out 坏账率 | LR 坏账率 | GBDT 坏账率 | 同坏账率通过率提升 |
|---|---|---|---|---|---|---|---|
| 70% | 14,386 | 0.68% | 14,386 | 4.02% | 0.85% | 0.42% | +16.82pp（相对 24.03%） |
| 80% | 11,630 | 1.25% | 11,630 | 6.17% | 1.08% | 0.63% | +11.38pp（相对 14.23%） |
| 85% | 9,857 | 1.76% | 9,857 | 7.88% | 1.23% | 0.78% | +8.59pp（相对 10.11%） |

**假设**：利润单位为数据集原始金额单位；利率、LGD、EAD 为人工设定假设，非数据推断；好客收益 = 放款额 × 净利率；坏客损失 = 放款额 × EAD × LGD；未计资金/获客/运营成本；利润最优阈值只在 Valid 上寻优，固定后应用到 OOT；样本均为历史已放款客户，Swap-in 客群存在拒绝推断偏差，实际效果需小流量验证。

| 模型 | OOT 通过率 | 坏账率 | 利润 | 全批利润 |
|---|---|---|---|---|
| lr | 98.14% | 1.93% | 881,210,511 | 879,832,724 |
| gbdt | 96.03% | 1.45% | 907,167,735 | 879,832,724 |

| 净利率 | LGD | LR 利润 | GBDT 利润 | 提升 | 相对提升 |
|---|---|---|---|---|---|
| 8% | 65% | 557,498,879 | 583,652,087 | 26,153,208 | 4.69% |
| 8% | 70% | 548,321,951 | 577,709,491 | 29,387,540 | 5.36% |
| 8% | 75% | 539,399,126 | 570,726,092 | 31,326,966 | 5.81% |
| 8% | 80% | 530,476,300 | 565,032,208 | 34,555,908 | 6.51% |
| 8% | 85% | 521,447,605 | 558,667,972 | 37,220,367 | 7.14% |
| 12% | 65% | 904,270,334 | 920,561,658 | 16,291,324 | 1.80% |
| 12% | 70% | 893,484,821 | 913,864,696 | 20,379,876 | 2.28% |
| 12% | 75% | 881,210,511 | 907,167,735 | 25,957,224 | 2.95% |
| 12% | 80% | 870,844,711 | 900,470,774 | 29,626,063 | 3.40% |
| 12% | 85% | 860,478,911 | 893,773,813 | 33,294,902 | 3.87% |
| 16% | 65% | 1,253,660,961 | 1,265,858,966 | 12,198,005 | 0.97% |
| 16% | 70% | 1,241,880,984 | 1,257,487,733 | 15,606,749 | 1.26% |
| 16% | 75% | 1,231,038,083 | 1,244,636,850 | 13,598,767 | 1.10% |
| 16% | 80% | 1,220,074,464 | 1,237,561,492 | 17,487,028 | 1.43% |
| 16% | 85% | 1,209,288,950 | 1,230,302,453 | 21,013,503 | 1.74% |

## 8. 负结果、权衡与局限

1. 对照 D 负结果：按 Train→Valid 规则剔除 124 个漂移特征后，OOT Gini Stability 0.7132 → 0.7057（-0.0075），OOT KS -0.0103，Valid AUC -0.0058；只有模型分 PSI 0.0454 → 0.0041 明显下降。剔除漂移特征换来的是分数分布稳定，而不是跨周排序能力的稳定。
2. 对照 A：保留绝对日历日期使 OOT AUC 仅变化 +0.0003，没有出现“虚高后崩塌”；代价主要体现在模型分 PSI （+0.0160）。全量先拟合 WOE 的 OOT AUC 变化 +0.0017，同样很小。日期治理在本数据上的价值主要是合规与分数分布稳定，而不是 AUC。
3. 对照 B：随机切分没有高估上线表现（随机留出 AUC 0.8597 低于真时间 OOT 0.8683）。OOT 期违约率 2.14% 低于 Train 3.32%，客群构成变化可能使 OOT 更容易区分；真时间切分暴露的是分布漂移（模型分 PSI 0.0454 vs 随机 0.0000），而不是 AUC 落差。佐证：GBDT（V2/V3/V4_xgb/V4_cat）的 Train→OOT AUC 落差为 0.1–4.3 个百分点（V2 4.2、V3 4.3、V4_xgb 2.4、V4_cat 0.1），真时间 OOT 的模型分 PSI（0.0454）明显高于随机留出集（0.0000）。这与时间穿越的典型表现（OOT 接近甚至超过 Train、分数分布无漂移）不一致，可作为未发生时间穿越的旁证（不构成证明）。评分卡 V0 的 OOT AUC 高于 Train（0.7632 vs 0.7395）、V1 的 OOT AUC 高于 Train（0.7842 vs 0.7541），且所有模型的 OOT AUC 都高于 Valid；OOT 绝对指标偏高可能与后期违约率下降（3.32% → 2.14%）及客群/字段覆盖变化（Train→Valid 缺失率突变告警 105 个）有关。
4. Gini Stability 对周次噪声敏感：冠军 15 个 OOT 周的斜率标准误约 0.0022（由 `gbdt_metrics.json` 中 weekly_gini 计算），与斜率本身（+0.0022）同量级。本次各单模型 OOT 斜率均为正，88·min(0, a) 惩罚项未触发；但只要噪声让斜率转负，每 1 个标准误的负斜率就对应约 0.192 的扣分，远大于 4 个单模型 OOT Stability 的极差 0.0082，因此该指标下的模型排序对周次噪声不稳健。按 Valid 选出的冠军 V4_xgb 在 OOT 上并非最优单模型（V3 为 0.7214，冠军 0.7184），模型排序不应过度解读。
5. Depth=2 聚合特征（28 个）使 Valid Gini Stability 只变化 +0.0001，按规则采用，但提升在噪声范围内。
6. Rank Averaging 相对冠军 OOT Gini Stability +0.0075、AUC +0.0038，但训练成本约为 V3 的 14.8 倍（主要来自 CatBoost）。
7. 训练耗时：CatBoost 2395.7 秒，XGBoost 206.8 秒，LightGBM 默认 90.2 秒；CatBoost 的 OOT 指标没有相应优势。
8. Valid 只有 85,116 行（占 5.58%），其中 6 周样本 < 5,000 行（最少 825 行，原始数据周次分布如此），早停、调参与冠军选择的统计功效有限。
9. 未来日期：经用户确认，3 个合同计划到期日列作为对规范的例外保留为负天数（保留 3,171,112 个未来值，超过 50 年的哨兵值置空）；其余 45 个含未来值的列一律置空，其中 40 列最远不超过审批后 14 天，更像数据拉取/处理时间戳，而非真实事件日期。
10. 样本均为已放款客户，Swap-in 坏账率是在已放款人群内模拟得到的，存在拒绝推断偏差，上线前需小流量验证。
11. 高 IV 拦截的 2 个特征（PER0_registaddr_zipcode_184M, PER0_contaddr_zipcode_807M）按规则自动剔除（未经人工核查）；如需放行，须在 `iv_review_whitelist` 中写明理由。数据复核（`report_supplement.json`）：Train 唯一取值分别为 3,509、3,503 个，其中单值占比 < 1% 的长尾取值 3,493、3,487 个，合计覆盖 58.9%、58.3% 的样本。在与审计同规模的 200,000 行 Train 抽样上，真实标签 IV 为 0.6715、0.6508（审计值 0.6741、0.6711，抽样不同略有差异）；随机打乱标签后 IV 仍有 0.6167、0.6234（5 次均值）；长尾合并后 IV 降至 0.0252、0.0185。高 IV 源于高基数类别未合并长尾分箱导致的有限样本 IV 过拟合虚高（打乱标签后 IV 几乎不变），而非目标穿越；自动拦截起到了防过拟合作用。

## 9. 运行环境

macOS-15.6-arm64-arm-64bit，10 核，内存 17 GB，Python 3.11.18。

| 阶段 | 耗时(s) | 峰值内存(GB) |
|---|---|---|
| 01_data_audit_and_split | 4 | 1.3 |
| 02_duckdb_feature_eng | 104 | 7.5 |
| 03_baseline_scorecard | 133 | 6.7 |
| 04_gbdt_benchmark | 4913 | 7.1 |
| 05_stability_and_ablation | 672 | 7.9 |
| 06_policy_simulation | 1 | 0.8 |

## 10. 图表

- `approval_bad_rate_profit.png`
- `champion_lift.png`
- `champion_roc_ks.png`
- `drift_csi_train_valid_top15.png`
- `drift_removal_before_after.png`
- `iv_top20.png`
- `oot_weekly_gini.png`
- `score_psi.png`
- `scorecard_roc_ks.png`
- `shap_beeswarm.png`（V4_xgb xgb）
- `shap_global_bar.png`（V4_xgb xgb）
- `shap_local_waterfall.png`（V4_xgb xgb）
- `swap_heat_table.png`
- `weekly_bad_rate.png`
