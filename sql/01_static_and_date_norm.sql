-- requires: static_0, static_cb_0
-- Depth=0 静态表（1:1）合并；所有 D 日期列经 norm() 转为相对 date_decision 的天数差。
SELECT * EXCLUDE (date_decision)
FROM cohort k
LEFT JOIN norm('raw_static_0') s USING (case_id)
LEFT JOIN norm('raw_static_cb_0') c USING (case_id);
