# 跨周期消费信贷违约风险建模与稳定性治理复盘报告

## 1. 结论摘要

- OOT（WEEK_NUM ≥ 77）上，LR 评分卡 V1：AUC 0.7842、KS 0.4326、Gini Stability 0.5277；冠军 GBDT V3（lgb_tuned，单模型中 Valid Gini Stability 最高（OOT 不参与选择））：AUC 0.8690、KS 0.5820、Gini Stability 0.7172，逐周 Gini 斜率 +0.0027。
- 多表 SQL 特征使评分卡 OOT Gini Stability 从 0.4911（V0）变为 0.5277（V1）。
- 通过率固定 70%：坏账率 0.85% → 0.41%（-0.44pp）；坏账率锚定评分卡水平时，通过率 70.00% → 86.20%（+16.20pp）。
- 通过率固定 80%：坏账率 1.08% → 0.64%（-0.44pp）；坏账率锚定评分卡水平时，通过率 80.00% → 90.81%（+10.81pp）。
- 通过率固定 85%：坏账率 1.23% → 0.80%（-0.43pp）；坏账率锚定评分卡水平时，通过率 85.00% → 93.24%（+8.24pp）。
- 合规：主流程已剔除 7 个性别/婚姻/家庭状况相关特征（见第 6 节对照 E）；XGBoost OOT AUC 0.8713 → 0.8686，OOT 80% 通过率下性别 DIR 0.8746 → 0.9614；生产冠军 V3 的 DIR 为 0.9530。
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
| 01_static_and_date_norm.sql | static | 219 | 100.00% | 19.0 |
| 02_applprev_features.sql | depth1 | 82 | 80.01% | 7.3 |
| 03_credit_bureau_features.sql | depth1 | 229 | 90.98% | 38.3 |
| 04_tax_person_features.sql | depth1 | 57 | 100.00% | 17.4 |
| 05_other_depth1_features.sql | depth1 | 36 | 9.23% | 6.1 |
| 06_depth2_features.sql | depth2 | 45 | 99.80% | 30.5 |

- 初筛（仅 Train，不用标签）：674 → 411；常量 51、缺失率 > 阈值 151、高相关 61。最终分组：static 162、depth1 219、depth2 28。
- 高 IV 拦截（阈值 0.5，基于 200,000 行 Train 抽样）：

| 特征 | IV | 处置 | 理由 |
|---|---|---|---|
| PER0_registaddr_zipcode_184M | 0.6741 | blocked | 未经人工核查，自动剔除 |
| PER0_contaddr_zipcode_807M | 0.6711 | blocked | 未经人工核查，自动剔除 |

- Train→Valid 缺失率突变告警 103 个（仅告警）。
- 受保护属性合规：按 `protected_attributes_dropped` 的 7 个原始列，在构建业务特征与初筛之前剔除 7 个特征（明细见第 6 节对照 E）；年龄类特征保留 4 个，仅在 Tier 2 消融中剔除；8 个相关/代理变量未剔除，列入人工复核：

| 原始列 | 复核理由 |
|---|---|
| `childnum_185L` | 子女数量（家庭构成，非婚姻状况本身） |
| `childnum_21L` | 历史申请中的子女数量 |
| `lastdependentsnum_448L` | 上次申请的受抚养人数 |
| `equalitydataagreement_891L` | 社会人口信息（含家庭状况）是否突变的标志，非状况本身 |
| `relatedpersons_role_762T` | 关联人关系类型，可能间接反映婚姻关系 |
| `relationshiptoclient_415T` | 与客户的关系，可能间接反映婚姻关系 |
| `relationshiptoclient_642T` | 与客户的关系，可能间接反映婚姻关系 |
| `language1_981M` | 首选语言，可能是民族/籍贯的代理变量 |

## 4. 评分卡（V1）

筛选漏斗：候选 381 → 去高缺失 368 → 可分箱 351 → IV 达标 218 → 相关性筛选 109 → 入模 18。最大 VIF 3.09；系数全部为正：True；因系数反号剔除 11 个。打分明细见 `artifacts/scorecard_table.csv`。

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
| V0 | LR scorecard | 22（候选 162） | 0.7395 | 0.7514 | 0.7632 | 0.4043 | 3.72 | 0.4700 | 0.4911 | +0.0032 | 0.0545 | 69.0 |
| V1 | LR scorecard | 18（候选 381） | 0.7541 | 0.7739 | 0.7842 | 0.4326 | 4.02 | 0.5106 | 0.5277 | +0.0055 | 0.0512 | 151.2 |
| V2 | lgb_default | 409 | 0.8951 | 0.8527 | 0.8643 | 0.5721 | 5.56 | 0.6721 | 0.7047 | +0.0029 | 0.0461 | 158.2 |
| V3 | lgb_tuned | 314 | 0.9075 | 0.8590 | 0.8690 | 0.5820 | 5.64 | 0.6870 | 0.7172 | +0.0027 | 0.0352 | 169.8 |
| V4_xgb | xgb | 409 | 0.9013 | 0.8576 | 0.8686 | 0.5821 | 5.71 | 0.6828 | 0.7121 | +0.0030 | 0.0363 | 316.1 |
| V4_cat | cat | 409 | 0.8733 | 0.8551 | 0.8667 | 0.5802 | 5.57 | 0.6823 | 0.7117 | +0.0027 | 0.0568 | 3723.8 |
| V4_rank_avg | rank average (V3 + XGB + CatBoost) | - | 0.8965 | 0.8600 | 0.8713 | 0.5900 | 5.74 | 0.6899 | 0.7206 | +0.0029 | n/a¹ | 4209.7 |

- Depth=2 特征（28 个）：Valid Gini Stability 0.6695 → 0.6721，采用。
- V3：Optuna 15 轮（目标 Valid AUC），搜索 3007 秒，特征 409 → 314。
- Rank Averaging 相对冠军：OOT AUC +0.0024，OOT Gini Stability +0.0033。
- Valid 用于早停、调参与冠军选择，其指标对 GBDT 偏乐观，以 OOT 为准。
- ¹ Rank Averaging 的分数是各切分内部的百分位秩，分布按构造恒为均匀，模型分 PSI 不可比，故不列出；它也不参与冠军选择（冠军只在单模型中选）。
- ² 评分卡 V0/V1 的特征数为最终实际入模数，括号内为进入评分卡筛选的候选数；筛选依次为 Train 缺失率 > 90% 剔除、单调分箱、IV ≥ 0.02、|r| > 0.75 的特征对保留高 IV 者、VIF < 5 与系数反号剔除（见第 4 节）。GBDT 各行为输入特征数。

**冠军模型 V3（lgb_tuned）Top 10 SHAP 特征贡献表**：

| 排名 | 特征 | 分组 | 平均绝对 SHAP 值 |
|---|---|---|---|
| 1 | `PER0_incometype_1044T` | depth1 | 0.2033 |
| 2 | `D2CBA_pmts_dpd_303P_mean` | depth2 | 0.1327 |
| 3 | `pmtnum_254L` | static | 0.1277 |
| 4 | `CBA_dateofcredstart_739_DAYS_max` | depth1 | 0.1203 |
| 5 | `mobilephncnt_593L` | static | 0.1136 |
| 6 | `avgdpdtolclosure24_3658938P` | static | 0.1118 |
| 7 | `DOM_CREDIT_ANNUITY_RATIO` | static | 0.1100 |
| 8 | `D2CBA_pmts_overdue_1140A_mean` | depth2 | 0.0953 |
| 9 | `CBA_residualamount_856A_mean` | depth1 | 0.0877 |
| 10 | `D2CBA_pmts_dpd_1073P_mean` | depth2 | 0.0806 |

> 计算口径：Valid 随机抽样 5,000 行；原生 TreeSHAP 贡献（LightGBM pred_contrib / XGBoost pred_contribs / CatBoost ShapValues），截断到 best_iter；SHAP 值为 log-odds 尺度，可加性校验（贡献和 + 基准值 = 预测 log-odds）最大误差 3.0e-14。

## 6. 消融实验

参照模型：LightGBM 默认参数（同 V2 特征集）。

### A. 日期 / WOE 穿越危害（沙盒）

差值 = 错误做法 − 正确做法（OOT）。

| 实验 | 指标 | 错误做法 | 正确做法 | 差值 |
|---|---|---|---|---|
| 保留绝对日历日期 | auc | 0.8652 | 0.8643 | +0.0009 |
| 保留绝对日历日期 | ks | 0.5730 | 0.5721 | +0.0009 |
| 保留绝对日历日期 | stability | 0.7067 | 0.7047 | +0.0020 |
| 保留绝对日历日期 | slope_a | 0.0026 | 0.0029 | -0.0003 |
| 保留绝对日历日期 | psi_vs_train | 0.0541 | 0.0461 | +0.0080 |
| 全量先拟合 WOE | auc | 0.7943 | 0.7926 | +0.0017 |
| 全量先拟合 WOE | ks | 0.4463 | 0.4475 | -0.0011 |
| 全量先拟合 WOE | stability | 0.5533 | 0.5488 | +0.0044 |
| 全量先拟合 WOE | slope_a | 0.0059 | 0.0057 | +0.0003 |
| 全量先拟合 WOE | psi_vs_train | 0.0682 | 0.0615 | +0.0067 |

> 保留绝对日历日期（错误做法）：额外加入 WEEK_NUM、审批日与静态表日期的绝对日历值（epoch 天数）；全量先拟合 WOE（错误做法）：分箱/WOE/IV 筛选在 Train+Valid+OOT 全部行上拟合，LR 均只在 Train 上训练（400,000 行）。

### B. 随机切分 vs 真时间 OOT

| 指标 | 随机分层留出集 | WEEK_NUM OOT | 随机 − 真时间 |
|---|---|---|---|
| auc | 0.8557 | 0.8643 | -0.0086 |
| ks | 0.5541 | 0.5721 | -0.0180 |
| stability | 0.6758 | 0.7047 | -0.0289 |
| slope_a | 0.0009 | 0.0029 | -0.0020 |
| psi_vs_train | 0.0001 | 0.0461 | -0.0460 |

> 随机切分的“OOT”为随机 15% 留出集（横跨全部周次）；差值为正即随机切分高估了上线表现

### D. Train→Valid 漂移特征剔除治理

识别规则：Train→Valid CSI > 0.25 或单周 PSI > 0.25（单周样本 ≥ 1,000 才计，本次计入 12 周）。剔除 124 个，前 15 个：`CBA_refreshdate_3813885_DAYS_max`, `APP_postype_4733339M_nuniq`, `birthdate_574_DAYS`, `pmtscount_423L`, `pmtssum_45A`, `TAXC_employername_160M_nuniq`, `TAXC_CNT`, `TAXC_pmtamount_36A_max`, `TAXC_pmtamount_36A_mean`, `TAXC_pmtamount_36A_sum`, `TAXC_processingdate_168_DAYS_min`, `TAXC_processingdate_168_DAYS_max`, `CBA_refreshdate_3813885_DAYS_min`, `PER0_contaddr_district_15M`, `PER0_registaddr_district_1083M` 等（完整列表见 `ablation_summary.json` 与 `drift_train_vs_valid.csv`）。OOT 只用于事后评估。

| 切分 | 指标 | 剔除前 | 剔除后 | 变化 |
|---|---|---|---|---|
| valid | auc | 0.8527 | 0.8471 | -0.0056 |
| valid | ks | 0.5485 | 0.5483 | -0.0002 |
| valid | stability | 0.6721 | 0.6570 | -0.0151 |
| valid | slope_a | 0.0065 | 0.0075 | +0.0010 |
| valid | residual_std | 0.0391 | 0.0428 | +0.0037 |
| valid | psi_vs_train | 0.0342 | 0.0104 | -0.0238 |
| oot | auc | 0.8643 | 0.8597 | -0.0046 |
| oot | ks | 0.5721 | 0.5646 | -0.0075 |
| oot | stability | 0.7047 | 0.6971 | -0.0076 |
| oot | slope_a | 0.0029 | 0.0017 | -0.0012 |
| oot | residual_std | 0.0312 | 0.0309 | -0.0003 |
| oot | psi_vs_train | 0.0461 | 0.0067 | -0.0394 |

- 监控（不参与决策）：Train→OOT 最大 CSI 11.3956，超过阈值 116 个；前 3 位：`CBA_refreshdate_3813885_DAYS_max`（11.40）、`APP_postype_4733339M_nuniq`（6.89）、`birthdate_574_DAYS`（5.41）（见 `csi_train_vs_oot_monitor.csv`）。

### E. 受保护属性合规与公平性治理

- **Tier 1（主流程）** 在 02 阶段、构建业务特征与初筛之前剔除 7 个性别/婚姻/家庭状况相关特征：`maritalst_385M`、`maritalst_893M`、`APP_familystate_726L_mean`、`PER0_familystate_447L`、`PER0_gender_992L`、`PER0_maritalst_703L`、`PER0_sex_738L`；`leakage_guard` 在训练前对其做硬拦截。
- **Tier 2（严格合规消融）** 在 Tier 1 基础上再剔除 4 个出生日期/年龄类特征：`birthdate_574_DAYS`、`dateofbirth_337_DAYS`、`PER0_birth_259_DAYS`、`DOM_EMPLOYED_AGE_RATIO`。Tier 2 的 V1 与 XGBoost 按与 03/04 相同的流程和固定参数重训；CatBoost 与 Optuna 未重跑。
- Tier 1 冠军为 V3；三档统一比较 V1（LR 评分卡 V1）、V4_xgb（XGBoost，与 04 的 V4_xgb 同配置固定参数）。

| 档位 | 模型 | 入模特征数 | OOT AUC | OOT KS | OOT Gini Stability | OOT 斜率 | 模型分 PSI |
|---|---|---|---|---|---|---|---|
| Tier 0 原版 | V1 | 18 | 0.7842 | 0.4326 | 0.5277 | +0.0055 | 0.0512 |
| Tier 0 原版 | V4_xgb | 412 | 0.8713 | 0.5829 | 0.7184 | +0.0022 | 0.0610 |
| Tier 1 主流程 | V1 | 18 | 0.7842 | 0.4326 | 0.5277 | +0.0055 | 0.0512 |
| Tier 1 主流程 | V4_xgb | 409 | 0.8686 | 0.5821 | 0.7121 | +0.0030 | 0.0363 |
| Tier 2 严格 | V1 | 18 | 0.7842 | 0.4326 | 0.5277 | +0.0055 | 0.0512 |
| Tier 2 严格 | V4_xgb | 405 | 0.8654 | 0.5733 | 0.7070 | +0.0023 | 0.0346 |

**公平性审计**：OOT 固定通过率 80%，按 `sex_738L`（person_1 申请人行（num_group1 = 0），仅事后审计，未入模）分组。Disparate Impact Ratio（DIR）= 低通过率组通过率 / 高通过率组通过率，四五规则参考线 0.8。OOT 实际违约率：女（F） 1.76%（103,321 人）、男（M） 2.84%（56,140 人）。

| 档位 | 模型 | 女（F） 通过率 | 男（M） 通过率 | 通过率差（pp） | DIR | 女（F） 通过客群坏账率 | 男（M） 通过客群坏账率 |
|---|---|---|---|---|---|---|---|
| Tier 0 原版 | V1 | 79.70% | 80.55% | 0.85 | 0.9895 | 0.82% | 1.54% |
| Tier 0 原版 | V4_xgb | 83.70% | 73.20% | 10.50 | 0.8746 | 0.59% | 0.70% |
| Tier 1 主流程 | V1 | 79.70% | 80.55% | 0.85 | 0.9895 | 0.82% | 1.54% |
| Tier 1 主流程 | V4_xgb | 81.10% | 77.97% | 3.13 | 0.9614 | 0.53% | 0.87% |
| Tier 2 严格 | V1 | 79.70% | 80.55% | 0.85 | 0.9895 | 0.82% | 1.54% |
| Tier 2 严格 | V4_xgb | 80.79% | 78.54% | 2.25 | 0.9721 | 0.54% | 0.94% |

**生产冠军模型的公平性**（`report_supplement.json`，由已落盘预测计算，未重训）：Tier 0 冠军 V4_xgb（xgb）DIR 0.8746、通过率差 10.50pp；Tier 1 冠军 V3（lgb_tuned）DIR 0.9530、通过率差 3.82pp（低通过率组：均为 男（M））。

- 三档变化：V1：OOT AUC 0.7842 → 0.7842 → 0.7842（Tier 0→1 +0.0000，Tier 1→2 +0.0000），DIR 0.9895 → 0.9895 → 0.9895；V4_xgb：OOT AUC 0.8713 → 0.8686 → 0.8654（Tier 0→1 -0.0028，Tier 1→2 -0.0032），DIR 0.8746 → 0.9614 → 0.9721；V1 三档完全相同，因为其 18 个入模变量本就不含性别/婚姻/家庭状况或年龄类特征，剔除候选后筛选结果不变。
- 剔除受保护属性后模型仍可能通过相关变量间接反映性别（代理效应），DIR 是否改善需以上表为准；`protected_attributes_review` 中的相关/代理变量未剔除，需人工复核。

### F. 性别代理变量检测（07）

用 409 个 Tier 1 合规特征训练审计模型预测性别（sex_738L（1 = M，0 = F），person_1 申请人行，仅用于本审计；Train 拟合、Valid 早停、OOT 评估）。AUC 0.5 表示不含性别信息。

| 对象 | Train AUC | Valid AUC | OOT AUC |
|---|---|---|---|
| 审计模型：合规特征整体 → 性别 | 0.8907 | 0.8340 | 0.8167 |
| 冠军 V3 的模型分 → 性别 | - | - | 0.5366 |

- 单变量 OOT AUC ≥ 0.6 的强代理 2 个：`PER0_incometype_1044T`（0.6424，风险模型 SHAP 排名 1）、`CBA_totalamount_6A_mean`（0.6024，风险模型 SHAP 排名 94）。
- 既在审计模型 SHAP 前 20、又在冠军风险模型 SHAP 前 20 的复核优先项 3 个：`PER0_incometype_1044T`（代理排名 1，风险排名 1）、`PER0_birth_259_DAYS`（代理排名 2，风险排名 12）、`PER0_language1_981M`（代理排名 14，风险排名 20）。

审计模型 SHAP 前 15 的性别代理（完整表见 `proxy_audit_features.csv`）：

| 代理排名 | 特征 | 分组 | 审计模型平均绝对 SHAP | 单变量 OOT AUC | 冠军风险模型 SHAP 排名 |
|---|---|---|---|---|---|
| 1 | `PER0_incometype_1044T` | depth1 | 0.6168 | 0.6424 | 1 |
| 2 | `PER0_birth_259_DAYS` | depth1 | 0.5021 | 0.5967 | 12 |
| 3 | `CBA_totalamount_6A_max` | depth1 | 0.1307 | 0.5968 | 123 |
| 4 | `dateofbirth_337_DAYS` | static | 0.1299 | 0.5977 | 57 |
| 5 | `APP_mainoccupationinc_437A_mean` | depth1 | 0.1256 | 0.5487 | 179 |
| 6 | `APP_employedfrom_700_DAYS_min` | depth1 | 0.1136 | 0.5469 | 36 |
| 7 | `APP_employedfrom_700_DAYS_max` | depth1 | 0.1124 | 0.5484 | 139 |
| 8 | `TAXC_pmtamount_36A_mean` | depth1 | 0.1026 | 0.5000 | 272 |
| 9 | `CBA_refreshdate_3813885_DAYS_max` | depth1 | 0.0997 | 0.5082 | 42 |
| 10 | `CBA_totalamount_6A_mean` | depth1 | 0.0988 | 0.6024 | 94 |
| 11 | `CBA_instlamount_768A_sum` | depth1 | 0.0934 | 0.5215 | 168 |
| 12 | `DOM_PRICE_CREDIT_RATIO` | static | 0.0928 | 0.5344 | 121 |
| 13 | `TAXA_amount_4527230A_mean` | depth1 | 0.0871 | 0.5012 | 240 |
| 14 | `PER0_language1_981M` | depth1 | 0.0778 | 0.5020 | 20 |
| 15 | `APP_childnum_21L_mean` | depth1 | 0.0766 | 0.5405 | 47 |

人工复核清单中相关/代理变量的检测结果：

| 原始列 | 复核理由 | 候选特征数 | 最大单变量 OOT AUC | 最佳代理排名 | 进入冠军的特征 |
|---|---|---|---|---|---|
| `childnum_185L` | 子女数量（家庭构成，非婚姻状况本身） | 0 | - | - | - |
| `childnum_21L` | 历史申请中的子女数量 | 1 | 0.5405 | 15 | `APP_childnum_21L_mean` |
| `lastdependentsnum_448L` | 上次申请的受抚养人数 | 0 | - | - | - |
| `equalitydataagreement_891L` | 社会人口信息（含家庭状况）是否突变的标志，非状况本身 | 1 | 0.5042 | 388 | - |
| `relatedpersons_role_762T` | 关联人关系类型，可能间接反映婚姻关系 | 1 | 0.5092 | 220 | - |
| `relationshiptoclient_415T` | 与客户的关系，可能间接反映婚姻关系 | 0 | - | - | - |
| `relationshiptoclient_642T` | 与客户的关系，可能间接反映婚姻关系 | 0 | - | - | - |
| `language1_981M` | 首选语言，可能是民族/籍贯的代理变量 | 1 | 0.5020 | 14 | `PER0_language1_981M` |

**收入类型（`PER0_incometype_1044T`）合规审计**（Train 申请人行描述统计，整体女性占比 62.1%、违约率 3.32%）：

| 收入类型 | 样本数 | 占比 | 女性占比 | 违约率 |
|---|---|---|---|---|
| `PRIVATE_SECTOR_EMPLOYEE` | 444,777 | 34.69% | 52.0% | 3.98% |
| `SALARIED_GOVT` | 301,508 | 23.52% | 75.5% | 2.88% |
| `EMPLOYED` | 253,742 | 19.79% | 51.7% | 3.95% |
| `RETIRED_PENSIONER` | 235,889 | 18.40% | 77.5% | 2.01% |
| `SELFEMPLOYED` | 25,027 | 1.95% | 63.0% | 3.23% |
| `OTHER` | 9,514 | 0.74% | 15.2% | 1.68% |
| `HANDICAPPED_2` | 6,837 | 0.53% | 53.3% | 3.50% |
| `HANDICAPPED_3` | 4,787 | 0.37% | 52.4% | 3.47% |
| `HANDICAPPED` | 1 | 0.00% | 100.0% | 0.00% |

- **发现 1（性别代理，同时是合法风险信号）**：主要收入类型间女性占比从 51.7%（`EMPLOYED`）到 77.5%（`RETIRED_PENSIONER`），违约率从 2.01% 到 3.98%；该特征既是性别代理排名第 1，也是冠军风险模型 SHAP 排名第 1。
- **发现 2（残障状态）**：收入类型含残障枚举值 `HANDICAPPED`、`HANDICAPPED_2`、`HANDICAPPED_3`，Train 中 11,625 人（0.91%），全样本 12,630 人（0.83%；Valid 346、OOT 659）。残障状态在多数司法辖区属于受保护属性。
- **生产上线前整改方案**（`config.yaml` 中 `pending_production_remediation`，状态 `pending`）：保留其余收入类型的合法风险信号；在特征清洗层把以 `HANDICAPPED` 开头的残障枚举值统一合并归入 `OTHER`（当前 `OTHER` 共 9,514 人、女性占比 15.2%，合并后其构成会改变）；完成后重跑 02–06，复核 OOT AUC、Gini Stability 与性别 DIR。**本版报告的全部模型与指标均为整改前结果。**

- 解读：合规特征整体仍可在 OOT 上以 AUC 0.8167 还原性别，即性别信息并未随直接剔除而消失；但冠军模型分区分性别的 AUC 只有 0.5366（比审计模型低 0.2800），说明风险分数只携带了其中很少一部分。该检测只做识别、不自动剔除；是否进一步剔除或约束上述复核优先项，需结合业务必要性与合规意见决定。

## 7. 策略仿真（OOT）

冠军模型：V3；放款额字段：`credamount_770A`。

| 通过率 | Swap-in 人数 | Swap-in 坏账率 | Swap-out 人数 | Swap-out 坏账率 | LR 坏账率 | GBDT 坏账率 | 同坏账率通过率提升 |
|---|---|---|---|---|---|---|---|
| 70% | 14,904 | 0.74% | 14,904 | 4.03% | 0.85% | 0.41% | +16.20pp（相对 23.14%） |
| 80% | 12,148 | 1.37% | 12,148 | 5.95% | 1.08% | 0.64% | +10.81pp（相对 13.51%） |
| 85% | 10,288 | 2.12% | 10,288 | 7.80% | 1.23% | 0.80% | +8.24pp（相对 9.70%） |

**假设**：利润单位为数据集原始金额单位；利率、LGD、EAD 为人工设定假设，非数据推断；好客收益 = 放款额 × 净利率；坏客损失 = 放款额 × EAD × LGD；未计资金/获客/运营成本；利润最优阈值只在 Valid 上寻优，固定后应用到 OOT；样本均为历史已放款客户，Swap-in 客群存在拒绝推断偏差，实际效果需小流量验证。

| 模型 | OOT 通过率 | 坏账率 | 利润 | 全批利润 |
|---|---|---|---|---|
| lr | 98.14% | 1.93% | 881,210,511 | 879,832,724 |
| gbdt | 96.46% | 1.50% | 905,738,988 | 879,832,724 |

| 净利率 | LGD | LR 利润 | GBDT 利润 | 提升 | 相对提升 |
|---|---|---|---|---|---|
| 8% | 65% | 557,498,879 | 583,228,775 | 25,729,895 | 4.62% |
| 8% | 70% | 548,321,951 | 577,054,603 | 28,732,651 | 5.24% |
| 8% | 75% | 539,399,126 | 570,741,449 | 31,342,323 | 5.81% |
| 8% | 80% | 530,476,300 | 562,832,134 | 32,355,834 | 6.10% |
| 8% | 85% | 521,447,605 | 556,740,496 | 35,292,891 | 6.77% |
| 12% | 65% | 904,270,334 | 921,477,453 | 17,207,119 | 1.90% |
| 12% | 70% | 893,484,821 | 912,634,441 | 19,149,620 | 2.14% |
| 12% | 75% | 881,210,511 | 905,738,988 | 24,528,477 | 2.78% |
| 12% | 80% | 870,844,711 | 898,843,535 | 27,998,825 | 3.22% |
| 12% | 85% | 860,478,911 | 892,052,597 | 31,573,686 | 3.67% |
| 16% | 65% | 1,253,660,961 | 1,265,601,202 | 11,940,241 | 0.95% |
| 16% | 70% | 1,241,880,984 | 1,257,439,141 | 15,558,157 | 1.25% |
| 16% | 75% | 1,231,038,083 | 1,249,397,726 | 18,359,643 | 1.49% |
| 16% | 80% | 1,220,074,464 | 1,238,277,875 | 18,203,411 | 1.49% |
| 16% | 85% | 1,209,288,950 | 1,231,046,922 | 21,757,972 | 1.80% |

## 8. 负结果、权衡与局限

1. 对照 D 负结果：按 Train→Valid 规则剔除 124 个漂移特征后，OOT Gini Stability 0.7047 → 0.6971（-0.0076），OOT KS -0.0075，Valid AUC -0.0056；只有模型分 PSI 0.0461 → 0.0067 明显下降。剔除漂移特征换来的是分数分布稳定，而不是跨周排序能力的稳定。
2. 对照 A：保留绝对日历日期使 OOT AUC 仅变化 +0.0009，没有出现“虚高后崩塌”；代价主要体现在模型分 PSI （+0.0080）。全量先拟合 WOE 的 OOT AUC 变化 +0.0017，同样很小。日期治理在本数据上的价值主要是合规与分数分布稳定，而不是 AUC。
3. 对照 B：随机切分没有高估上线表现（随机留出 AUC 0.8557 低于真时间 OOT 0.8643）。OOT 期违约率 2.14% 低于 Train 3.32%，客群构成变化可能使 OOT 更容易区分；真时间切分暴露的是分布漂移（模型分 PSI 0.0461 vs 随机 0.0001），而不是 AUC 落差。佐证：GBDT（V2/V3/V4_xgb/V4_cat）的 Train→OOT AUC 落差为 0.7–3.9 个百分点（V2 3.1、V3 3.9、V4_xgb 3.3、V4_cat 0.7），真时间 OOT 的模型分 PSI（0.0461）明显高于随机留出集（0.0001）。这与时间穿越的典型表现（OOT 接近甚至超过 Train、分数分布无漂移）不一致，可作为未发生时间穿越的旁证（不构成证明）。评分卡 V0 的 OOT AUC 高于 Train（0.7632 vs 0.7395）、V1 的 OOT AUC 高于 Train（0.7842 vs 0.7541），且所有模型的 OOT AUC 都高于 Valid；OOT 绝对指标偏高可能与后期违约率下降（3.32% → 2.14%）及客群/字段覆盖变化（Train→Valid 缺失率突变告警 103 个）有关。
4. Gini Stability 对周次噪声敏感：冠军 15 个 OOT 周的斜率标准误约 0.0018（由 `gbdt_metrics.json` 中 weekly_gini 计算），与斜率本身（+0.0027）同量级。本次各单模型 OOT 斜率均为正，88·min(0, a) 惩罚项未触发；但只要噪声让斜率转负，每 1 个标准误的负斜率就对应约 0.155 的扣分，远大于 4 个单模型 OOT Stability 的极差 0.0125，因此该指标下的模型排序对周次噪声不稳健。
5. Rank Averaging 相对冠军 OOT Gini Stability +0.0033、AUC +0.0024，但训练成本约为 V3 的 24.8 倍（主要来自 CatBoost）。
6. 训练耗时：CatBoost 3723.8 秒，XGBoost 316.1 秒，LightGBM 默认 158.2 秒；CatBoost 的 OOT 指标没有相应优势。
7. Valid 只有 85,116 行（占 5.58%），其中 6 周样本 < 5,000 行（最少 825 行，原始数据周次分布如此），早停、调参与冠军选择的统计功效有限。
8. 未来日期：经用户确认，3 个合同计划到期日列作为对规范的例外保留为负天数（保留 3,171,112 个未来值，超过 50 年的哨兵值置空）；其余 45 个含未来值的列一律置空，其中 40 列最远不超过审批后 14 天，更像数据拉取/处理时间戳，而非真实事件日期。
9. 合规权衡（对照 E，XGBoost）：剔除性别/婚姻/家庭状况使 OOT AUC -0.0028、再剔除年龄类特征 -0.0032；80% 通过率下性别通过率差 10.50 → 3.13 → 2.25 个百分点。剔除后仍有差距，方向与 OOT 实际违约率一致（男（M） 2.84%、女（F） 1.76%）；代理检测（第 6 节 F）显示合规特征整体仍能以 OOT AUC 0.8167 还原性别，冠军模型分区分性别的 AUC 为 0.5366，复核优先项 3 个。
10. 合规审计发现（待上线整改，见第 6 节 F）：①收入类型 `PER0_incometype_1044T` 是性别代理排名第 1、风险模型 SHAP 排名第 1 的特征，主要类别女性占比 51.7%–77.5%，同时承载真实风险差异（违约率 2.01%–3.98%），予以保留并持续监控性别 DIR；②其中残障枚举值 `HANDICAPPED`、`HANDICAPPED_2`、`HANDICAPPED_3` 共 12,630 人（全样本 0.83%），属受保护属性，上线前在特征清洗层合并归入 `OTHER` 并重跑 02–06；本版模型尚未应用该整改。
11. 样本均为已放款客户，Swap-in 坏账率是在已放款人群内模拟得到的，存在拒绝推断偏差，上线前需小流量验证。
12. 高 IV 拦截的 2 个特征（PER0_registaddr_zipcode_184M, PER0_contaddr_zipcode_807M）按规则自动剔除（未经人工核查）；如需放行，须在 `iv_review_whitelist` 中写明理由。数据复核（`report_supplement.json`）：Train 唯一取值分别为 3,509、3,503 个，其中单值占比 < 1% 的长尾取值 3,493、3,487 个，合计覆盖 58.9%、58.3% 的样本。在与审计同规模的 200,000 行 Train 抽样上，真实标签 IV 为 0.6715、0.6508（审计值 0.6741、0.6711，抽样不同略有差异）；随机打乱标签后 IV 仍有 0.6167、0.6234（5 次均值）；长尾合并后 IV 降至 0.0252、0.0185。高 IV 源于高基数类别未合并长尾分箱导致的有限样本 IV 过拟合虚高（打乱标签后 IV 几乎不变），而非目标穿越；自动拦截起到了防过拟合作用。

## 9. 运行环境

macOS-15.6-arm64-arm-64bit，10 核，内存 17 GB，Python 3.11.18。

| 阶段 | 耗时(s) | 峰值内存(GB) |
|---|---|---|
| 01_data_audit_and_split | 4 | 1.3 |
| 02_duckdb_feature_eng | 183 | 6.9 |
| 03_baseline_scorecard | 234 | 5.8 |
| 04_gbdt_benchmark | 7768 | 7.0 |
| 05_stability_and_ablation | 961 | 8.0 |
| 06_policy_simulation | 1 | 0.8 |
| 07_proxy_audit | 381 | 5.8 |

## 10. 图表

- `approval_bad_rate_profit.png`
- `champion_lift.png`
- `champion_roc_ks.png`
- `drift_csi_train_valid_top15.png`
- `drift_removal_before_after.png`
- `iv_top20.png`
- `oot_weekly_gini.png`
- `proxy_sex_shap_top15.png`
- `score_psi.png`
- `scorecard_roc_ks.png`
- `shap_beeswarm.png`（V3 lgb_tuned）
- `shap_global_bar.png`（V3 lgb_tuned）
- `shap_local_waterfall.png`（V3 lgb_tuned）
- `swap_heat_table.png`
- `weekly_bad_rate.png`
