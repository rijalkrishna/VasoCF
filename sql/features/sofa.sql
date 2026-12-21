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
-- Keep published hourly fields on separate rows for the scoring audit.
-- No retrospective derived values are used as bedside measurements.
SELECT i.stay_id, s.endtime AS charttime, NULL AS storetime, NULL AS itemid,
       NULL AS valuenum, NULL AS support,
       s.pao2fio2ratio_novent, s.pao2fio2ratio_vent,
       s.rate_epinephrine, s.rate_norepinephrine, s.rate_dopamine,
       s.rate_dobutamine, s.meanbp_min, s.gcs_min, s.uo_24hr,
       s.bilirubin_max, s.creatinine_max, s.platelet_min,
       s.respiration, s.coagulation, s.liver, s.cardiovascular, s.cns, s.renal,
       s.respiration_24hours, s.coagulation_24hours, s.liver_24hours,
       s.cardiovascular_24hours, s.cns_24hours, s.renal_24hours, s.sofa_24hours
FROM index_stays AS i
JOIN {derived.sofa} AS s ON s.stay_id = i.stay_id
 AND s.endtime BETWEEN i.intime AND i.landmark_time
UNION ALL
-- Reduce categorical chart text to the required signals before transfer.
SELECT i.stay_id, v.charttime, v.storetime, v.itemid,
       CASE WHEN v.itemid = @verbal AND v.value = 'No Response-ETT' THEN 0
            ELSE v.valuenum END,
       CASE
           WHEN v.itemid = @device THEN
               CASE TRIM(v.value)
                   WHEN 'Tracheostomy tube' THEN 'tracheostomy'
                   WHEN 'Trach mask' THEN 'tracheostomy'
                   WHEN 'Endotracheal tube' THEN 'invasive'
                   WHEN 'Bipap mask' THEN 'noninvasive'
                   WHEN 'CPAP mask' THEN 'noninvasive'
                   WHEN 'High flow nasal cannula' THEN 'high_flow'
                   WHEN 'None' THEN 'none'
                   ELSE IF(TRIM(v.value) IN (
                       'Non-rebreather', 'Face tent', 'Aerosol-cool', 'Venti mask',
                       'Medium conc mask', 'Ultrasonic neb', 'Vapomist', 'Oxymizer',
                       'High flow neb', 'Nasal cannula'
                   ), 'oxygen', NULL)
               END
           WHEN v.itemid = @vent_mode AND TRIM(v.value) IN (
               '(S) CMV', 'APRV', 'APRV/Biphasic+ApnPress', 'APRV/Biphasic+ApnVol',
               'APV (cmv)', 'Ambient', 'Apnea Ventilation', 'CMV', 'CMV/ASSIST',
               'CMV/ASSIST/AutoFlow', 'CMV/AutoFlow', 'CPAP/PPS', 'CPAP/PSV',
               'CPAP/PSV+Apn TCPL', 'CPAP/PSV+ApnPres', 'CPAP/PSV+ApnVol',
               'MMV', 'MMV/AutoFlow', 'MMV/PSV', 'MMV/PSV/AutoFlow', 'P-CMV',
               'PCV+', 'PCV+/PSV', 'PCV+Assist', 'PRES/AC', 'PRVC/AC', 'PRVC/SIMV',
               'PSV/SBT', 'SIMV', 'SIMV/AutoFlow', 'SIMV/PRES', 'SIMV/PSV',
               'SIMV/PSV/AutoFlow', 'SIMV/VOL', 'SYNCHRON MASTER',
               'SYNCHRON SLAVE', 'VOL/AC'
           ) THEN 'invasive'
           WHEN v.itemid = @hamilton AND TRIM(v.value) IN (
               'APRV', 'APV (cmv)', 'Ambient', '(S) CMV', 'P-CMV', 'SIMV',
               'APV (simv)', 'P-SIMV', 'VS', 'ASV'
           ) THEN 'invasive'
           WHEN v.itemid = @hamilton AND TRIM(v.value) IN ('DuoPaP', 'NIV', 'NIV-ST')
               THEN 'noninvasive'
       END,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
       NULL, NULL, NULL, NULL, NULL, NULL,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL
FROM index_stays AS i
JOIN {icu.chartevents} AS v ON v.stay_id = i.stay_id
WHERE v.itemid IN UNNEST(@chart_ids)
  AND v.charttime BETWEEN i.intime AND i.landmark_time
  AND v.storetime <= i.landmark_time
