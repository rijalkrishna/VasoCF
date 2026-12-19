-- A component passes only if its source is present and every relevant
-- specimen in the rolling interval has a result available by the landmark.
SELECT c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score,
       COUNTIF(l.itemid = @platelet) > 0 AND
       COUNTIF(l.itemid = @platelet AND
               (l.storetime IS NULL OR l.storetime > c.landmark_time)) = 0
           AS platelet_available,
       COUNTIF(l.itemid = @bilirubin) > 0 AND
       COUNTIF(l.itemid = @bilirubin AND
               (l.storetime IS NULL OR l.storetime > c.landmark_time)) = 0
           AS bilirubin_available,
       COUNTIF(l.itemid = @creatinine) > 0 AND
       COUNTIF(l.itemid = @creatinine AND
               (l.storetime IS NULL OR l.storetime > c.landmark_time)) = 0
           AS creatinine_available,
       COUNTIF(l.itemid = @specimen) > 0 AND COUNTIF(l.itemid = @pao2) > 0
       AND COUNTIF(l.itemid IN (@specimen, @pao2, @lab_fio2) AND
                    (l.storetime IS NULL OR l.storetime > c.landmark_time)) = 0
           AS blood_gas_available,
       COUNTIF(l.itemid = @lab_fio2) > 0 AS lab_fio2_present
FROM candidates AS c
LEFT JOIN {hosp.labevents} AS l
  ON l.subject_id = c.subject_id
 AND (
     (l.hadm_id = c.hadm_id AND l.itemid IN (@platelet, @bilirubin, @creatinine))
     OR l.itemid IN (@specimen, @pao2, @lab_fio2)
 )
 AND l.charttime > DATETIME_SUB(c.sofa_time, INTERVAL @window_hours HOUR)
 AND l.charttime <= c.sofa_time
GROUP BY c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score
