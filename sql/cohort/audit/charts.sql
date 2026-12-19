-- Include earlier GCS documentation because the concept carries prior scores.
SELECT c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score,
       COUNTIF(v.itemid IN UNNEST(@gcs_ids) AND
               v.charttime > DATETIME_SUB(c.sofa_time, INTERVAL @window_hours HOUR)) > 0
       AND COUNTIF(v.itemid IN UNNEST(@gcs_ids) AND
                   (v.storetime IS NULL OR v.storetime > c.landmark_time)) = 0
           AS gcs_available,
       COUNTIF(v.itemid IN UNNEST(@map_ids) AND
               v.charttime > DATETIME_SUB(c.sofa_time, INTERVAL @window_hours HOUR)) > 0
       AND COUNTIF(v.itemid IN UNNEST(@map_ids) AND
                   (v.storetime IS NULL OR v.storetime > c.landmark_time)) = 0
           AS map_available,
       COUNTIF(v.itemid = @chart_fio2) > 0 AS chart_fio2_present,
       COUNTIF(v.itemid = @chart_fio2 AND
               (v.storetime IS NULL OR v.storetime > c.landmark_time)) = 0
           AS chart_fio2_timely
FROM candidates AS c
LEFT JOIN {icu.chartevents} AS v
  ON v.subject_id = c.subject_id
 AND (
     (v.stay_id = c.stay_id AND
         (v.itemid IN UNNEST(@gcs_ids) OR v.itemid IN UNNEST(@map_ids)))
     OR (v.itemid = @chart_fio2
         AND v.charttime > DATETIME_SUB(c.sofa_time, INTERVAL @oxygen_hours HOUR))
 )
 AND v.charttime <= c.sofa_time
GROUP BY c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score
