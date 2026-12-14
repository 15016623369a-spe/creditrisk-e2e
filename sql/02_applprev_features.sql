-- requires: applprev_1
-- Depth=1 历史申请：多窗口申请计数、拒贷占比、金额比率、最近一次申请距今天数 + 按后缀的通用聚合。
WITH a AS (SELECT * FROM norm('raw_applprev_1'))
SELECT case_id,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 30)             AS APP_CNT_W30,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 90)             AS APP_CNT_W90,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 180)            AS APP_CNT_W180,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 365)            AS APP_CNT_W365,
       -- 比例类特征只在审批时结果已可见的记录上计算（AVAIL_RESULT_KNOWN，见 configs/feature_availability.yaml），
       -- 未知状态不并入非 D 状态：分子分母同步排除；全部未知时为缺失
       avg(CASE WHEN AVAIL_RESULT_KNOWN AND status_219L IS NOT NULL THEN CAST(CAST(status_219L AS VARCHAR) = 'D' AS DOUBLE) END) AS APP_STATUS_D_RATE,
       avg(CASE WHEN AVAIL_RESULT_KNOWN THEN CAST(rejectreason_755M IS NOT NULL AS DOUBLE) END)                                AS APP_REJECT_REASON_RATE,
       count(*) FILTER (WHERE CAST(status_219L AS VARCHAR) = 'D' AND creationdate_885_DAYS <= 365) AS APP_STATUS_D_CNT_W365,
       avg(credamount_590A / NULLIF(annuity_853A, 0))                  AS APP_CREDIT_ANNUITY_RATIO_MEAN,
       min(creationdate_885_DAYS)                                       AS APP_DAYS_SINCE_LAST,
       -- 最近一次申请：创建日相同时按 num_group1 稳定排序，金额与逾期天数取自同一条记录
       arg_min(credamount_590A, CASE WHEN creationdate_885_DAYS IS NOT NULL THEN [creationdate_885_DAYS, num_group1] END) AS APP_LAST_CREDAMOUNT,
       arg_min(actualdpd_943P,  CASE WHEN creationdate_885_DAYS IS NOT NULL THEN [creationdate_885_DAYS, num_group1] END) AS APP_LAST_ACTUALDPD,
       count(*)                                                        AS APP_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'APP_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'APP_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'APP_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'APP_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'APP_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'APP_\1_nuniq'
FROM a
GROUP BY case_id;
