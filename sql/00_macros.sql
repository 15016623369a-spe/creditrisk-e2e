-- 公共宏（所有特征 SQL 共用，不输出特征）。
-- norm(t)：对原始表 t 做标准化，并限定到当前样本 cohort：
--   1. D 后缀日历日期 -> 相对审批日天数 date_diff('day', date_col, date_decision)，列名改为 *_DAYS；
--      晚于审批日（天数 < 0）的未来日期置 NULL（数量已在 01 阶段审计落盘）；
--   2. 未来日期白名单列（configs/config.yaml: leakage.future_date_whitelist，审批时已知的合同计划到期日）
--      在原始视图中已被改名为 *D_WL，不匹配第 1 条规则；它们保留带符号天数（负值 = 距到期剩余天数），
--      但晚于 date_decision 超过 sentinel_future_years 年的哨兵占位日期置 NULL；
--   3. M 后缀掩码类别中的缺失编码 -> NULL；
--   4. 其余列原样保留；date_decision 不输出。
-- 引擎为每张原始视图补了一组全 NULL 的 ZPAD_* 占位列，保证每类正则至少匹配一列（DuckDB 对零匹配报错），
-- 占位列产出的特征在 Python 侧统一删除。
CREATE OR REPLACE MACRO norm(tname) AS TABLE
SELECT COLUMNS(lambda c: NOT regexp_matches(c, '_\d+[DM]$|_\d+D_WL$') AND c <> 'date_decision'),
       NULLIF(CAST(COLUMNS('^(.+_\d+M)$') AS VARCHAR), getvariable('masked_null')) AS '\1',
       CASE WHEN date_diff('day', TRY_CAST(COLUMNS('^(.+_\d+)D$') AS DATE), k.date_decision) >= 0
            THEN date_diff('day', TRY_CAST(COLUMNS('^(.+_\d+)D$') AS DATE), k.date_decision) END AS '\1_DAYS',
       CASE WHEN TRY_CAST(COLUMNS('^(.+_\d+)D_WL$') AS DATE) <= k.date_decision + to_years(getvariable('sentinel_years'))
            THEN date_diff('day', TRY_CAST(COLUMNS('^(.+_\d+)D_WL$') AS DATE), k.date_decision) END AS '\1_DAYS'
FROM query_table(tname) t
JOIN cohort k USING (case_id);
