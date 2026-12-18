-- Collapse inputevents before joining to infection evidence. Keep pre-ICU
-- pressors until after ranking so a continuation cannot become a new start.
WITH stays AS (
    SELECT stay_id, intime,
           DATETIME_ADD(intime, INTERVAL @landmark_hours HOUR) AS landmark_time,
           DATETIME_ADD(intime, INTERVAL @fluid_hours HOUR) AS fluid_end
    FROM {icu.icustays}
),
events AS (
    SELECT i.*, v.itemid, v.starttime, v.endtime, v.storetime, v.rate,
           v.itemid IN UNNEST(@pressor_ids) AS is_pressor,
           CASE WHEN v.patientweight > 1 THEN v.patientweight END AS weight_kg,
           CASE
               WHEN LOWER(v.amountuom) = 'ml' THEN v.amount
               WHEN LOWER(v.amountuom) = 'l' THEN 1000.0 * v.amount
           END AS amount_ml
    FROM stays AS i
    JOIN {icu.inputevents} AS v ON v.stay_id = i.stay_id
    WHERE v.itemid IN UNNEST(@item_ids)
      AND v.storetime <= i.landmark_time
      AND v.starttime <= i.landmark_time
      AND v.statusdescription IN ('Changed', 'Paused', 'FinishedRunning', 'Stopped')
      AND (v.rate > 0 OR (v.rate IS NULL AND v.amount > 0))
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY stay_id
               ORDER BY is_pressor DESC, starttime, itemid, storetime
           ) AS drug_rank,
           ROW_NUMBER() OVER (
               PARTITION BY stay_id
               ORDER BY CASE WHEN weight_kg IS NULL THEN 1 ELSE 0 END,
                        storetime, starttime, itemid, weight_kg
           ) AS weight_rank,
           CASE
               WHEN is_pressor OR starttime > fluid_end THEN 0.0
               WHEN rate IS NULL AND starttime < intime THEN 0.0
               WHEN endtime <= intime AND starttime < intime THEN 0.0
               WHEN amount_ml IS NULL OR amount_ml <= 0 THEN NULL
               -- Boluses have no rate. Attribute the dose to its start.
               WHEN rate IS NULL THEN amount_ml
               WHEN endtime IS NULL OR endtime <= starttime
                    OR endtime > landmark_time THEN NULL
               ELSE amount_ml * DATETIME_DIFF(
                        LEAST(endtime, fluid_end), GREATEST(starttime, intime), MICROSECOND
                    ) / DATETIME_DIFF(endtime, starttime, MICROSECOND)
           END AS fluid_ml
    FROM events
)
SELECT stay_id,
       MAX(CASE WHEN drug_rank = 1 THEN itemid END) AS first_vasopressor_itemid,
       MAX(CASE WHEN drug_rank = 1 THEN starttime END) AS first_vasopressor_time,
       MAX(CASE WHEN drug_rank = 1 THEN storetime END) AS vasopressor_storetime,
       MAX(CASE WHEN weight_rank = 1 THEN weight_kg END) AS weight_kg,
       SUM(COALESCE(fluid_ml, 0.0)) AS crystalloid_ml,
       COUNT(*) - COUNT(fluid_ml) AS unquantified_fluid_events
FROM ranked
GROUP BY stay_id
HAVING MAX(CASE WHEN drug_rank = 1 AND is_pressor AND starttime >= intime
                THEN 1 ELSE 0 END) = 1
