-- MIT-LCP Sepsis-3 concept and project-specific landmark rules. See sql/README.md.
-- Re-evaluate pairs before ranking. The retrospective sepsis3 table keeps only
-- one pair, which may rely on a culture or antibiotic after the landmark.
WITH stays AS (
    SELECT i.stay_id, i.subject_id, i.hadm_id, i.intime, i.outtime,
           i.first_careunit, p.gender, p.dod,
           p.anchor_age + EXTRACT(YEAR FROM i.intime) - p.anchor_year AS age,
           DATETIME_ADD(i.intime, INTERVAL @landmark_hours HOUR) AS landmark_time
    FROM {icu.icustays} AS i
    JOIN {hosp.patients} AS p ON p.subject_id = i.subject_id
),
evidence AS (
    SELECT i.*, inf.suspected_infection_time, inf.antibiotic_time, inf.culture_time,
           s.endtime AS sofa_time, s.sofa_24hours AS sofa_score,
           ROW_NUMBER() OVER (
               PARTITION BY i.stay_id
               ORDER BY inf.suspected_infection_time, inf.antibiotic_time,
                        inf.culture_time, s.endtime, s.sofa_24hours DESC
           ) AS pair_number
    FROM stays AS i
    JOIN {derived.suspicion_of_infection} AS inf ON inf.stay_id = i.stay_id
    JOIN {derived.sofa} AS s ON s.stay_id = i.stay_id
    WHERE i.age >= @min_age
      AND i.outtime > i.landmark_time
      AND inf.suspected_infection = 1
      AND inf.suspected_infection_time <= i.landmark_time
      AND inf.antibiotic_time <= i.landmark_time
      AND inf.culture_time <= i.landmark_time
      AND s.sofa_24hours >= @min_sofa
      AND s.endtime BETWEEN i.intime AND i.landmark_time
      AND s.endtime BETWEEN
          DATETIME_SUB(inf.suspected_infection_time, INTERVAL @before_hours HOUR)
          AND DATETIME_ADD(inf.suspected_infection_time, INTERVAL @after_hours HOUR)
),
hospital_followup AS (
    -- Compute these windows over all hospitalizations, including readmissions.
    SELECT subject_id, hadm_id, admission_type, admittime, dischtime,
           hospital_expire_flag,
           MIN(deathtime) OVER (PARTITION BY subject_id) AS deathtime,
           MAX(dischtime) OVER (PARTITION BY subject_id) AS last_discharge
    FROM {hosp.admissions}
)
SELECT e.subject_id, e.hadm_id, e.stay_id, e.age, e.gender, e.first_careunit,
       e.intime, e.outtime, e.landmark_time, e.suspected_infection_time,
       e.antibiotic_time, e.culture_time, e.sofa_time, e.sofa_score,
       a.admittime, a.dischtime, a.admission_type, a.hospital_expire_flag,
       a.deathtime, e.dod, a.last_discharge
FROM evidence AS e
JOIN hospital_followup AS a ON a.subject_id = e.subject_id AND a.hadm_id = e.hadm_id
WHERE e.pair_number = 1
