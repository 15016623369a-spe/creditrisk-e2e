-- requires: applprev_2, person_2, credit_bureau_a_2, credit_bureau_b_2
-- Depth=2 嵌套表：直接按 case_id 汇总到客户粒度（不与 Depth=1 明细做笛卡尔积）。
-- 是否采用由 04 阶段仅凭 Valid 决定。
WITH f_D2APP AS (
    SELECT case_id,
       count(*)                                                        AS D2APP_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2APP_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2APP_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2APP_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2APP_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2APP_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'D2APP_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'D2APP_\1_nuniq'
    FROM norm('raw_applprev_2')
    GROUP BY case_id
),
f_D2PER AS (
    SELECT case_id,
       count(*)                                                        AS D2PER_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2PER_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2PER_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2PER_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2PER_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2PER_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2PER_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2PER_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'D2PER_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'D2PER_\1_nuniq'
    FROM norm('raw_person_2')
    GROUP BY case_id
),
f_D2CBA AS (
    SELECT case_id,
       count(*)                                                        AS D2CBA_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2CBA_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBA_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBA_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2CBA_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2CBA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'D2CBA_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'D2CBA_\1_nuniq'
    FROM norm('raw_credit_bureau_a_2')
    GROUP BY case_id
),
f_D2CBB AS (
    SELECT case_id,
       count(*)                                                        AS D2CBB_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'D2CBB_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBB_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'D2CBB_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2CBB_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'D2CBB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'D2CBB_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'D2CBB_\1_nuniq'
    FROM norm('raw_credit_bureau_b_2')
    GROUP BY case_id
)
SELECT * FROM f_D2APP FULL JOIN f_D2PER USING (case_id) FULL JOIN f_D2CBA USING (case_id) FULL JOIN f_D2CBB USING (case_id);
