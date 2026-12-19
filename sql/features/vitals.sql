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
-- A stay without measurements must still be accounted for during local replay.
SELECT i.stay_id, v.itemid, v.charttime, v.storetime, v.valuenum
FROM index_stays AS i
LEFT JOIN {icu.chartevents} AS v
  ON v.stay_id = i.stay_id
 AND v.itemid IN UNNEST(@vital_ids)
 AND v.charttime BETWEEN i.intime AND i.landmark_time
 AND v.storetime <= i.landmark_time
