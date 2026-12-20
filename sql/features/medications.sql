-- Reproduce the index-stay rule without sending local patient keys to BigQuery.
-- The caller supplies the cohort candidate and treatment CTEs.
, index_stays AS (
    SELECT c.stay_id, c.intime, c.landmark_time
    FROM candidates AS c
    JOIN treatments AS t ON t.stay_id = c.stay_id
    WHERE c.deathtime > c.landmark_time
       OR (c.deathtime IS NULL AND
           (c.dod IS NULL OR CAST(c.dod AS DATE) > CAST(c.landmark_time AS DATE)))
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY c.subject_id ORDER BY c.intime, c.stay_id
    ) = 1
)
, drugs AS (
    SELECT itemid, REGEXP_EXTRACT(LOWER(TRIM(label)), r'^[a-z]+') AS drug
    FROM {icu.d_items}
    WHERE linksto = 'inputevents'
      AND REGEXP_EXTRACT(LOWER(TRIM(label)), r'^[a-z]+') IN UNNEST(@drug_names)
)
-- Clip ongoing infusions to observation. Never download a future completion
-- time or a final infusion amount from beyond the prediction horizon.
SELECT i.stay_id, v.itemid, GREATEST(i.intime, v.starttime) AS charttime,
       v.storetime, FALSE AS is_output, d.drug,
       IF(v.endtime <= i.landmark_time, v.endtime, NULL) AS endtime,
       v.endtime > i.landmark_time AS ongoing,
       CASE
           WHEN v.rate IS NULL THEN v.amount
           WHEN v.endtime <= i.landmark_time AND v.starttime >= i.intime
               THEN v.amount
           WHEN v.endtime <= i.landmark_time THEN v.amount * SAFE_DIVIDE(
               DATETIME_DIFF(v.endtime, i.intime, MICROSECOND),
               DATETIME_DIFF(v.endtime, v.starttime, MICROSECOND))
       END AS amount,
       LOWER(TRIM(v.amountuom)) AS amountuom,
       v.rate, LOWER(TRIM(v.rateuom)) AS rateuom,
       IF(v.itemid IN UNNEST(@pressor_ids), v.patientweight, NULL) AS weight_kg
FROM index_stays AS i
JOIN {icu.inputevents} AS v ON v.stay_id = i.stay_id
LEFT JOIN drugs AS d ON v.itemid = d.itemid
WHERE v.starttime <= i.landmark_time AND v.storetime <= i.landmark_time
  AND (v.starttime >= i.intime OR (v.rate > 0 AND v.endtime > i.intime))
  AND v.statusdescription IN ('Changed', 'Paused', 'FinishedRunning', 'Stopped')
  AND (v.rate > 0 OR (v.rate IS NULL AND v.amount > 0))
  AND (v.itemid IN UNNEST(@pressor_ids) OR d.itemid IS NOT NULL
       OR LOWER(TRIM(v.amountuom)) IN ('ml', 'l')
       OR REGEXP_CONTAINS(LOWER(TRIM(v.rateuom)), r'^(ml|l)/'))
UNION ALL
SELECT i.stay_id, o.itemid, o.charttime, o.storetime, TRUE, NULL,
       NULL, FALSE, o.value, LOWER(TRIM(o.valueuom)), NULL, NULL, NULL
FROM index_stays AS i
JOIN {icu.outputevents} AS o ON o.stay_id = i.stay_id
WHERE o.charttime BETWEEN i.intime AND i.landmark_time
  AND o.storetime <= i.landmark_time AND o.value IS NOT NULL
