-- requires: tax_registry_a_1, tax_registry_b_1, tax_registry_c_1, person_1
-- 税务流水（三个来源）的笔数/金额/时间跨度聚合 + 申请人本人（num_group1 = 0）基础信息与关联人数量。
WITH ta AS (SELECT case_id,
       count(*)                                                        AS TAXA_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXA_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXA_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXA_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXA_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXA_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'TAXA_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'TAXA_\1_nuniq'
            FROM norm('raw_tax_registry_a_1') GROUP BY case_id),
tb AS (SELECT case_id,
       count(*)                                                        AS TAXB_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXB_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXB_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXB_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXB_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXB_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'TAXB_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'TAXB_\1_nuniq'
            FROM norm('raw_tax_registry_b_1') GROUP BY case_id),
tc AS (SELECT case_id,
       count(*)                                                        AS TAXC_CNT,
       max(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXC_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+P)$') AS DOUBLE))                AS 'TAXC_\1_mean',
       max(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXC_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXC_\1_mean',
       sum(TRY_CAST(COLUMNS('^(.+_\d+A)$') AS DOUBLE))                AS 'TAXC_\1_sum',
       min(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXC_\1_min',
       max(COLUMNS('^(.+_\d+_DAYS)$'))                               AS 'TAXC_\1_max',
       avg(TRY_CAST(COLUMNS('^(.+_\d+L)$') AS DOUBLE))                AS 'TAXC_\1_mean',
       count(DISTINCT COLUMNS('^(.+_\d+[MT])$'))                     AS 'TAXC_\1_nuniq'
            FROM norm('raw_tax_registry_c_1') GROUP BY case_id),
p0 AS (SELECT case_id, COLUMNS('^(.+_\d+(?:[A-Z]|_DAYS))$') AS 'PER0_\1'
       FROM norm('raw_person_1') WHERE num_group1 = 0),
pn AS (SELECT case_id, count(*) AS PER_CNT FROM norm('raw_person_1') GROUP BY case_id)
SELECT *
FROM ta FULL JOIN tb USING (case_id) FULL JOIN tc USING (case_id)
        FULL JOIN p0 USING (case_id) FULL JOIN pn USING (case_id);
