-- Match the exact hourly row used by the candidate query.
SELECT c.stay_id, c.sofa_time, c.landmark_time, c.sofa_score,
       s.cardiovascular_24hours AS cardiovascular,
       s.coagulation_24hours AS coagulation,
       s.liver_24hours AS liver, s.renal_24hours AS renal,
       s.cns_24hours AS cns, s.respiration_24hours AS respiration
FROM candidates AS c
JOIN {derived.sofa} AS s
  ON s.stay_id = c.stay_id AND s.endtime = c.sofa_time
