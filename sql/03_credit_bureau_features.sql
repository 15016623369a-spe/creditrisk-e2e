-- requires: credit_bureau_a_1, credit_bureau_b_1
-- Depth=1 征信局：DPD 极值/均值、授信使用率、活跃合同数、近 365 天 vs 更早的 DPD 趋势 + 通用聚合。
WITH a AS (SELECT * FROM norm('raw_credit_bureau_a_1')),
fa AS (
    SELECT case_id,
           count(*) FILTER (WHERE dpdmax_139P IS NOT NULL OR credlmt_935A IS NOT NULL
                              OR outstandingamount_362A IS NOT NULL)    AS CBA_ACTIVE_CNT,
           sum(outstandingamount_362A) / NULLIF(sum(credlmt_935A), 0)   AS CBA_UTILIZATION,
           sum(overdueamount_31A) / NULLIF(sum(outstandingamount_362A), 0) AS CBA_OVERDUE_SHARE,
           max(dpdmax_139P) FILTER (WHERE dateofcredstart_739_DAYS <= 365) AS CBA_DPD_MAX_RECENT_W365,
           max(dpdmax_139P) FILTER (WHERE dateofcredstart_739_DAYS > 365)  AS CBA_DPD_MAX_OLDER,
           max(dpdmax_139P) FILTER (WHERE dateofcredstart_739_DAYS <= 365)
             - max(dpdmax_139P) FILTER (WHERE dateofcredstart_739_DAYS > 365) AS CBA_DPD_TREND,
       count(*)                                                        AS CBA_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'CBA_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBA_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBA_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'CBA_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'CBA_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'CBA_\1_nuniq'
    FROM a
    GROUP BY case_id
),
fb AS (
    SELECT case_id,
       count(*)                                                        AS CBB_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'CBB_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBB_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'CBB_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'CBB_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'CBB_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'CBB_\1_nuniq'
    FROM norm('raw_credit_bureau_b_1')
    GROUP BY case_id
)
SELECT * FROM fa FULL JOIN fb USING (case_id);
