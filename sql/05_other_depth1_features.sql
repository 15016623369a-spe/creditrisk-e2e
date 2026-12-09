-- requires: debitcard_1, deposit_1, other_1
-- 其余 Depth=1 表（借记卡/存款/其他账户）：按后缀通用聚合。
WITH f_DEB AS (
    SELECT case_id,
       count(*)                                                        AS DEB_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'DEB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'DEB_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEB_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEB_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'DEB_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'DEB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'DEB_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'DEB_\1_nuniq'
    FROM norm('raw_debitcard_1')
    GROUP BY case_id
),
f_DEP AS (
    SELECT case_id,
       count(*)                                                        AS DEP_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'DEP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'DEP_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEP_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'DEP_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'DEP_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'DEP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'DEP_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'DEP_\1_nuniq'
    FROM norm('raw_deposit_1')
    GROUP BY case_id
),
f_OTH AS (
    SELECT case_id,
       count(*)                                                        AS OTH_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'OTH_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'OTH_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'OTH_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'OTH_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'OTH_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'OTH_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'OTH_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'OTH_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'OTH_\1_nuniq'
    FROM norm('raw_other_1')
    GROUP BY case_id
)
SELECT * FROM f_DEB FULL JOIN f_DEP USING (case_id) FULL JOIN f_OTH USING (case_id);
