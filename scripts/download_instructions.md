# 数据获取说明：Home Credit - Credit Risk Model Stability（Kaggle 2024）

本项目不附带原始数据，也不会替你下载：需要你的 Kaggle 账号，并在比赛页接受规则。

## 1. 加入比赛
打开 https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data ，点 **Join the competition** 接受规则。

## 2. 下载（三选一）
**A. 浏览器**：在 Data 页点 **Download All**。页面标注 26.77 GB，是 csv_files 与 parquet_files 两套格式解压后的合计；本项目只用 Parquet。

**B. Kaggle CLI**（需先在 Kaggle Settings → API 生成令牌，放到 `~/.kaggle/kaggle.json`）：
```bash
kaggle competitions download -c home-credit-credit-risk-model-stability -p ~/Downloads
```

**C. kagglehub**（同样需要令牌；默认下载全部文件到 `~/.cache/kagglehub`）：
```python
import kagglehub
path = kagglehub.competition_download("home-credit-credit-risk-model-stability")
```

## 3. 只解压需要的部分
```bash
cd project1-risk-modeling
unzip -o ~/Downloads/home-credit-credit-risk-model-stability.zip 'parquet_files/train/*' feature_definitions.csv -d data/raw
```

## 4. 预期文件树
```
data/raw/
├── feature_definitions.csv
└── parquet_files/train/
    ├── train_base.parquet                      # case_id, date_decision, MONTH, WEEK_NUM, target
    ├── train_static_0_*.parquet                # Depth=0（多个分片）
    ├── train_static_cb_0.parquet
    ├── train_applprev_1_*.parquet              # Depth=1
    ├── train_credit_bureau_a_1_*.parquet
    ├── train_credit_bureau_b_1.parquet
    ├── train_person_1.parquet
    ├── train_tax_registry_{a,b,c}_1.parquet
    ├── train_debitcard_1.parquet / train_deposit_1.parquet / train_other_1.parquet
    ├── train_applprev_2.parquet                # Depth=2
    ├── train_person_2.parquet
    ├── train_credit_bureau_a_2_*.parquet
    └── train_credit_bureau_b_2.parquet
```
代码会依次在 `data/raw/parquet_files/train/`、`data/raw/train/`、`data/raw/` 中查找 `train_base.parquet`。
SQL 01–04 依赖的表缺失时直接报错并列出已找到的表；05（其余 Depth=1）与 06（Depth=2）缺表时跳过并记录。

## 没有真实数据时
`--smoke` 会自动生成 `data/synthetic/home_credit_2024/` 合成多周夹具（表名、列后缀与真实数据同构，数值随机），仅用于验证代码。
`--dev` / `--full` 拒绝合成数据；所有 JSON 产物带 `_meta.data_source`，报告生成器拒绝为 `synthetic` 产物出正式报告。
