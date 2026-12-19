-- Recreate the 24 hourly endpoints used by MIT-LCP. A positive qualifying
-- rate counts when the endpoint falls in (starttime, endtime].
SELECT c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score,
       COUNTIF(DATETIME_SUB(c.sofa_time, INTERVAL hours_back HOUR) > v.starttime
           AND DATETIME_SUB(c.sofa_time, INTERVAL hours_back HOUR) <= v.endtime) > 0
           AS infusion_available
FROM candidates AS c
LEFT JOIN {icu.inputevents} AS v
  ON v.stay_id = c.stay_id
 AND v.itemid IN UNNEST(@infusion_ids)
 AND v.rate > 0
 AND v.statusdescription IN ('Changed', 'Paused', 'FinishedRunning', 'Stopped')
 AND v.starttime < c.sofa_time
 AND v.endtime > DATETIME_SUB(c.sofa_time, INTERVAL @window_hours HOUR)
 AND v.storetime <= c.landmark_time
CROSS JOIN UNNEST(GENERATE_ARRAY(0, @window_hours - 1)) AS hours_back
GROUP BY c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score
