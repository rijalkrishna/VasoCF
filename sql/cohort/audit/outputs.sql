-- Urine rates can depend on earlier output intervals. Check all output records
-- linked to the stay through the selected SOFA endpoint.
SELECT c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score,
       COUNT(o.charttime) > 0 AND
       COUNTIF(o.charttime IS NOT NULL AND
               (o.storetime IS NULL OR o.storetime > c.landmark_time)) = 0
           AS output_available
FROM candidates AS c
LEFT JOIN {icu.outputevents} AS o
  ON o.stay_id = c.stay_id AND o.charttime <= c.sofa_time
GROUP BY c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score
