-- Match the cohort's first eligible stay and retain its admission for lab linkage.
, index_stays AS (
    SELECT c.stay_id, c.subject_id, c.hadm_id, c.intime, c.landmark_time
    FROM candidates AS c
    JOIN treatments AS t ON t.stay_id = c.stay_id
    WHERE c.deathtime > c.landmark_time
       OR (c.deathtime IS NULL AND
           (c.dod IS NULL OR CAST(c.dod AS DATE) > CAST(c.landmark_time AS DATE)))
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY c.subject_id ORDER BY c.intime, c.stay_id
    ) = 1
)
-- Retain a null marker for a stay without timely laboratory records.
-- Reduce the specimen label to an arterial flag before downloading data.
SELECT i.stay_id, l.itemid, l.charttime, l.storetime, l.valuenum,
       l.valueuom, l.specimen_id,
       CASE WHEN l.itemid = @specimen_itemid
            THEN UPPER(TRIM(l.value)) IN ('ART.', 'ART', 'ARTERIAL')
       END AS is_arterial
FROM index_stays AS i
LEFT JOIN {hosp.labevents} AS l
  ON l.subject_id = i.subject_id
 AND l.hadm_id = i.hadm_id
 AND l.itemid IN UNNEST(@lab_ids)
 AND l.charttime BETWEEN i.intime AND i.landmark_time
 AND l.storetime <= i.landmark_time
