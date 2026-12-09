-- requires: applprev_1
-- Depth=1 历史申请：多窗口申请计数、拒贷占比、金额比率、最近一次申请距今天数 + 按后缀的通用聚合。
WITH a AS (SELECT * FROM norm('raw_applprev_1'))
SELECT case_id,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 30)             AS APP_CNT_W30,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 90)             AS APP_CNT_W90,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 180)            AS APP_CNT_W180,
       count(*) FILTER (WHERE creationdate_885_DAYS <= 365)            AS APP_CNT_W365,
       avg(CASE WHEN CAST(status_219L AS VARCHAR) = 'D' THEN 1.0 ELSE 0 END)      AS APP_STATUS_D_RATE,
       avg(CASE WHEN rejectreason_755M IS NOT NULL THEN 1.0 ELSE 0 END)           AS APP_REJECT_REASON_RATE,
       count(*) FILTER (WHERE CAST(status_219L AS VARCHAR) = 'D' AND creationdate_885_DAYS <= 365) AS APP_STATUS_D_CNT_W365,
       avg(credamount_590A / NULLIF(annuity_853A, 0))                  AS APP_CREDIT_ANNUITY_RATIO_MEAN,
       min(creationdate_885_DAYS)                                       AS APP_DAYS_SINCE_LAST,
       arg_min(credamount_590A, creationdate_885_DAYS)                  AS APP_LAST_CREDAMOUNT,
       arg_min(actualdpd_943P, creationdate_885_DAYS)                   AS APP_LAST_ACTUALDPD,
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
