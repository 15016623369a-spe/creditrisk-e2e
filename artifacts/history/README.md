# 历史快照（只读，供复查）

这些文件来自提交 `ba6b117` 时的全量运行，在审批时可用性规则（`configs/feature_availability.yaml`）与研究基准重建（`experiments/build_references.py`）引入之前生成。当前流水线不再读取它们，新实验也不会覆盖它们。

| 目录 | 内容 |
|---|---|
| `ba6b117_tier0_original/` | 剔除受保护属性之前的原版结果（含当时的报告 `risk_modeling_report_tier0.md`） |
| `ba6b117_tier1_pre_merge/` | 剔除性别/婚姻/家庭状况、但残障枚举值尚未归并时的结果 |

当时的完整报告见 `reports/history/risk_modeling_report_ba6b117.md`。客户级预测与模型未入库。
