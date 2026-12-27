# MIMIC-IV SQL references

The project uses MIMIC-IV [v3.1](https://physionet.org/content/mimiciv/3.1/) on BigQuery. On 2026-12-18 the table `physionet-data.mimiciv_3_1_derived._metadata` reported these build identifiers.

| Metadata attribute | Expected value |
| --- | --- |
| `mimic_version` | `3.1` |
| `mimic_code_version` | [`v3.0.0`](https://github.com/MIT-LCP/mimic-code/releases/tag/v3.0.0) |
| `mimic_code_commit_hash` | [`f968e7a9ea660351cfbc784e902e39c67da2b92a`](https://github.com/MIT-LCP/mimic-code/commit/f968e7a9ea660351cfbc784e902e39c67da2b92a) |

The [MIT-LCP build script](https://github.com/MIT-LCP/mimic-code/commit/f968e7a9ea660351cfbc784e902e39c67da2b92a) recorded the most recent reachable Git tag and the current commit independently. The `v3.0.0` tag points to `e8658d5`. Use the full recorded build SHA when tracing this snapshot.

The clinical SQL links below refer to the reviewed [MIT-LCP/mimic-code v3.0.1 release](https://github.com/MIT-LCP/mimic-code/releases/tag/v3.0.1), commit [`c7e0756`](https://github.com/MIT-LCP/mimic-code/commit/c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e). [Pull request #1889](https://github.com/MIT-LCP/mimic-code/pull/1889/files) includes `f968e7a` and the later rename of `_version` to `_metadata`. The changes between the two releases concerned build automation and metadata. The clinical concept SQL files were unchanged.

Use the versioned `physionet-data.mimiciv_3_1_hosp` and `physionet-data.mimiciv_3_1_icu` datasets for the source tables. The project uses [MIT-LCP's release-specific dataset](https://github.com/MIT-LCP/mimic-code/blob/main/README.md), `physionet-data.mimiciv_3_1_derived`, for precomputed concepts. The live check compares the data version, code tag and commit in `_metadata` with the configuration. Investigate mismatches before using the concepts.

MIT-LCP [documented missing tables in the versioned snapshot](https://github.com/MIT-LCP/mimic-code/issues/1909), including SOFA and ventilation. Verify each required table separately. Access to the shared `physionet-data.mimiciv_derived` dataset may differ. The checker uses one configured dataset throughout, so the metadata and concepts come from the same source.

| Reference SQL in the pinned release | Project use |
| --- | --- |
| [Suspicion of infection](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/sepsis/suspicion_of_infection.sql) and [Sepsis-3](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/sepsis/sepsis3.sql) | Check the antibiotic, culture and SOFA times against the project's landmark before defining cohort eligibility. |
| [SOFA](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/score/sofa.sql) | Compare time intervals and the rolling score. |
| [Ventilation](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/treatment/ventilation.sql) | Review interval boundaries and ventilation status. |
| [Vasoactive agents](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/vasoactive_agent.sql) | Review overlapping infusion intervals and units for the five study agents. |

The configured item IDs agree with the upstream medication scripts for [norepinephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/norepinephrine.sql) (221906), [epinephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/epinephrine.sql) (221289), [vasopressin](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/vasopressin.sql) (222315), [dopamine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/dopamine.sql) (221662) and [phenylephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/phenylephrine.sql) (221749). Confirm against the live ICU dictionary before extraction. The derived vasopressin rate uses units/hour. The project target is units/minute. Check the source unit before conversion.

The project references upstream SQL by link. Preserve the [MIT copyright and permission notice](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/LICENSE) with any future copies or adaptations. Document changes and develop the study-specific cohort, time windows and features separately. The older sepsis3-mimic implementation is a historical reference for MIMIC-III.

For an optional local checkout of the reviewed SQL on a connected computer, run from the project root.

```bash
git clone --depth 1 --branch v3.0.1 https://github.com/MIT-LCP/mimic-code.git external/mimic-code
git -C external/mimic-code rev-parse HEAD
```

The checkout should report the reviewed release commit `c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e`. Use `bash scripts/setup_task1.sh --release-only` to verify the BigQuery snapshot independently.

## Landmark cohort queries

These read-only GoogleSQL queries use the full, versioned MIMIC-IV datasets. The [original sepsis3-mimic work](https://github.com/alistairewj/sepsis3-mimic) targets MIMIC-III. This study uses the published MIT-LCP MIMIC-IV concepts linked above and applies its own eligibility rules. The [MIT license](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/LICENSE) credits the MIT Laboratory for Computational Physiology.

| Query | Inputs and result |
| --- | --- |
| [Dictionary](cohort/dictionary.sql) | Check the label and source table of each study drug and crystalloid in `d_items` before retrieving clinical records. |
| [Candidates](cohort/candidates.sql) | Combine adult ICU stays, patients, infection evidence, rolling SOFA and hospital admissions. Limit evidence to the landmark before choosing the earliest qualifying pair. Include follow-up across readmissions. |
| [Treatments](cohort/treatments.sql) | Identify the earliest eligible administered drug and estimate fluid volume by stay. Aggregate before joining to avoid counting overlapping infection evidence as additional administrations. |

### Interpretation

- The operational study definition requires suspected infection, SOFA ≥2 and vasopressor initiation. Both antibiotic and specimen collection timestamps must be available by hour 24. An earlier suspicion time alone is insufficient. A qualifying SOFA interval ends in the ICU by hour 24 and falls between 48 hours before and 24 hours after suspicion.
- The [upstream SOFA computation](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/score/sofa.sql) uses chart times. Its interval endpoint cannot verify the storage times of all underlying results. A separate source-level availability audit is needed before claiming point-in-time validation.
- Vasopressor initiation includes hours 0 and 24. Orders must have a positive rate or a positive bolus amount and be recorded by the landmark. A linked earlier pressor start excludes the stay. Simultaneous starts use the lowest item ID for the displayed drug.
- The fluid flag measures documentation of at least 30 mL/kg of normal saline or lactated Ringer’s in the first three ICU hours. Completed infusions are prorated to their overlap with that window. Boluses count at their start. The first recorded usable weight on a selected input is used. Missing weights and unquantified events are flagged separately. Fluid and lactate do not determine eligibility.
- Each patient contributes the earliest qualifying stay. ICU departure or death at the landmark excludes a stay. Date-only deaths on the landmark day are ambiguous and excluded. The primary outcome uses an exact death timestamp when available, otherwise an inclusive calendar-date comparison at day 28. Without a death date, the [MIMIC-IV follow-up convention](https://physionet.org/content/mimiciv/3.1/) uses one year after last discharge. Unknown outcomes stay missing and are excluded from the mortality denominator.
- The private cohort includes outcomes, discharge and length of stay for reporting. Exclude these from predictors.

### Running locally

With the local configuration and Google Application Default Credentials in place, run the following commands from the project root. Review estimated bytes before the live step. The cap applies to each job. The live command repeats the cost checks and verifies the snapshot and item dictionary. Tests use the existing private extract and do not submit queries.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --dry-run
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --live
venv/bin/python -m pytest -q -rs tests/test_cohort.py
```

The extraction writes an owner-only CSV and compressed Parquet in the configured data directory, a JSON summary in the results directory and a timing histogram in the figures directory. Keep these outputs private.

### Reviewing an existing cohort

Use the saved Parquet and summary to check the selected stays without repeating the extraction.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --review-local
```

The review checks each saved stay against the configured eligibility window, recomputes follow-up and compares the results with the existing export. It cannot reassess earlier stays omitted from the extract. ICU exit and death determine survival at the landmark. Keep a hospital discharge conflict flag for sensitivity analysis because the [MIMIC admissions documentation](https://mimic.mit.edu/docs/iv/modules/hosp/admissions.html) describes discrepancies between discharge and death times.

When both full SOFA audit files are present, `--review-local` also replays the threshold screen. It checks the source build, selected stays, timestamps, component scores and reported totals. A partial audit cannot substitute for the full source checks. The private `sofa_review.json` summarizes supported points, overlapping infusion and renal evidence gaps, and differences in mortality and first vasopressor timing between groups. The outcome is used only for reporting.

The audit examines one selected SOFA endpoint per stay. An infusion gap means the cardiovascular component scored at least two points and the screen found no qualifying infusion at an hourly endpoint. A renal gap means a positive renal component lacked one or both of the required checks. These flags do not establish why evidence was unavailable. Keep unresolved stays identifiable for sensitivity analyses. The review leaves the original cohort unchanged.

The supplementary `cohort_review_24h.parquet` stores flags keyed by stay. The private `cohort_review.json` reports aggregate counts. The original binary fluid proxy records observed attainment. The supplementary `fluid_proxy_reviewed` uses the configured weight review interval and three possible results.

| Value | Interpretation |
| --- | --- |
| 1 | Recorded volume already meets the threshold with a weight inside the review interval. Additional unmeasured volume cannot reverse this. |
| 0 | Recorded volume falls below the threshold, the weight is within range and all selected fluid events were quantified. |
| Missing | Weight is missing or flagged, or the known volume is below threshold and there is unquantified fluid. |

The weight interval is a sensitivity assumption. These flags do not change cohort membership. Hospital discharge, mortality and quality checks that depend on future events must stay out of predictors.

### Observation and prediction windows

Build the schedule from the saved cohort and replay the local source audit when available. This command runs offline.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-windows
venv/bin/python -m pytest -q tests/test_windows.py
```

| Study time | Rule |
| --- | --- |
| ICU admission | Start the clock at the exact admission timestamp, including minutes and seconds. |
| ICU hours 0 through 24 | Include both endpoints. The hourly history contains 25 checkpoints per stay. |
| ICU hour 24 | Make the prediction and start mortality follow-up. |
| ICU hours 48 and 72 | Schedule hemodynamic stability at hour 48 and SOFA at hour 72, both measured from admission. |
| Day 28 after prediction | End mortality follow-up at ICU hour 696. |

The assessment times describe the study schedule. Outcome ascertainment must account for death, discharge and missing measurements before each assessment. A scheduled time alone establishes neither survival nor an observed measurement.

For ICU measurements, match by stay. For hospital labs, match by patient and admission to the selected ICU window. Pass each source through [align_events](../src/preprocessing/windows.py) before aggregation or imputation. It requires both `charttime` and `storetime`, rejects missing times, and excludes events outside the observation interval or recorded after prediction. Assign each accepted result to the first checkpoint at or after both times, measured relative to ICU admission. The treatment history uses administration start as the event time.

| First vasopressor dose | Hourly encoding |
| --- | --- |
| At admission | Initiation is visible at hour zero when already recorded. |
| During observation | Both features remain zero until the first checkpoint where the administration is documented. Elapsed hours then count from the actual start, retaining fractional hours. |
| Exactly at prediction | A dose recorded by the cutoff contributes an initiation flag of one and zero elapsed hours at the final checkpoint. |
| Before admission, after prediction or lacking timely documentation | The cohort requires a qualifying first start in the closed window. A missing eligible start in a saved stay stops the build. |

The private `observation_windows_24h.parquet` contains linkage keys, scheduled times and the nullable SOFA evidence flag for sensitivity analyses. An absent full audit leaves support unknown. The private `treatment_history_24h.parquet` uses `stay_id` and `icu_hour` as keys. Its two features are `vasopressor_initiated` and `time_since_treatment_hours`. Initiation records whether a start is known. Determining whether an infusion is currently running requires administration intervals. Keep identifiers, audit flags, future outcomes and calendar dates out of model inputs.

`observation_windows.json` summarizes coverage and recording delays. The private `observation_windows.png` uses relative hours for one observed stay per populated start group. Within each group the diagram selects the middle record ordered by start time and first visible hour.

### Hourly vital signs

Build the observation windows first. The [vital sign query](features/vitals.sql)
reuses the candidate and treatment queries to select the same index stays.
It sends study parameters to BigQuery without sending local identifiers.
The left join preserves stays with no timely readings. The local process
checks the returned stay set against the saved cohort before publishing features.

Use the [MIT-LCP vital sign item groups](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/vitalsign.sql)
in `features.vital_sign_itemids`. The last column gives this study's inclusive
`preprocessing.clinical_ranges` in the output units.

| Feature | ICU item IDs | Accepted values |
| --- | --- | --- |
| `heart_rate` | 220045 | 20–300 beats/min |
| `map` | 220052, 220181, 225312 | 20–200 mmHg |
| `sbp` | 220050, 220179, 225309 | 40–300 mmHg |
| `dbp` | 220051, 220180, 225310 | 20–200 mmHg |
| `spo2` | 220277 | 50–100% |
| `temperature` | 223762 in °C, `temperature_f` 223761 in °F | 30–45 °C after conversion |
| `resp_rate` | 220210, 224690 | 5–60 breaths/min |

The study uses [chart and entry times](https://mimic.mit.edu/docs/iv/modules/icu/chartevents.html)
from `chartevents`. An observation must occur from ICU admission through the
landmark, including both endpoints. Both timestamps must exist and be at or
before the checkpoint. Each reading enters exactly one mean, at the first
eligible checkpoint. A reading at hour 2.3 recorded at hour 3.1 enters the
hour 4 mean. Convert Fahrenheit to Celsius and remove out-of-range values
before averaging. Each valid reading has equal weight across item IDs and
download batches.

For every sign, `<feature>_missing` is 1 when that checkpoint had no valid
reading, including when a prior mean fills the gap. `preprocessing.imputation_limits`
defaults to six subsequent checkpoints per sign. Fill only within the same
stay. Leading gaps and longer gaps remain null. A value first available at
hour 4 can carry through hour 10 if no newer value arrives.

Start with a dry run. It checks one SELECT including cohort selection.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --extract-vitals --dry-run
```

If the estimate fits the configured cap, replace `--dry-run` with `--live`.
If it exceeds the cap, review the estimate and choose a whole GiB allowance.
Pass `--vitals-budget-gib N` with the chosen number on the dry run and on the
live invocation. It applies to this SELECT only. No SOFA audit allowance
carries over. The live command first saves the private source, then builds
the following local files for a 24-hour landmark.

| Private file | Contents |
| --- | --- |
| `data/vital_events_24h.parquet` | Source stay keys, item IDs, timestamps, numerical values and release metadata |
| `data/vital_signs_24h.parquet` | Hours 0 through 24 keyed by `stay_id` and `icu_hour`, seven features and seven missingness flags |
| `results/vital_signs.json` | Measurement, range, delay, aggregation and fill counts |
| `figures/vital_signs.png` | Relative-hour traces from stays near the 10th, 50th and 90th percentiles of observed coverage |

Once the source is saved, rebuild locally and verify it with no cloud access.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-vitals
venv/bin/python -m pytest -q -rs tests/test_windows.py tests/test_vitals.py
```

If the first download was interrupted, run the following with the original
log on the same computer, account and job project. It checks personal job
metadata. Add `--live` to retrieve an existing completed result and build
features. Recovery requires a unique match for the query, parameters,
location and cap. It never submits a replacement SELECT.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml \
  --resume-vitals logs/cohort_extraction_YYYYMMDD_HHMMSS.log
```

### Hourly laboratory values

The [lab query](features/labs.sql) matches the selected ICU stays to
[hospital lab records](https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html)
by both patient and admission. Results without a matching admission are
excluded. Collection must fall within the closed observation interval and
storage must occur by prediction. Each value enters the first hourly
checkpoint at or after both collection and storage. A left join preserves
the full set of stay keys.

Set the following item IDs under `features.lab_itemids`. The final column
shows the study's inclusive `preprocessing.clinical_ranges` after conversion.

| Feature | Item ID | Unit | Study filter |
| --- | --- | --- | --- |
| `lactate` | 50813 | mmol/L | 0.5–20 |
| `creatinine` | 50912 | mg/dL | 0.1–15 |
| `wbc` | 51301 | 10³/µL | 0.1–100 |
| `platelet` | 51265 | 10³/µL | 1–1,000 |
| `bilirubin` | 50885 | mg/dL, total | 0.1–50 |
| `ph` | 50820 | blood gas pH | 6.5–8.0 |
| `pao2` | 50821 | mmHg, arterial | 10–800 |
| `fio2` | 50816 | fraction | 0.21–1.0 |
| `specimen` | 52033 | blood gas specimen type | arterial confirmation only |

The mappings follow MIT-LCP's [blood gas](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/bg.sql),
[chemistry](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/chemistry.sql),
[complete blood count](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/complete_blood_count.sql)
and [enzyme](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/enzyme.sql)
queries. Numeric conversions include [laboratory SI factors](https://www.labcorp.com/test-menu/resources/si-unit-conversion-table)
and [pressure conversion](https://physics.nist.gov/PhysRefData/wavenum/html/appendix.html).
Check unusable values and units in the private report. Unitless pH and FiO₂
are accepted for their specific items. FiO₂ can be recorded as a fraction
or percentage. Oxygen flow in L/min is excluded.

PaO₂ becomes visible when the pressure and an arterial specimen annotation
are both available. The derived `pao2_fio2` feature divides PaO₂ by the
oxygen fraction on the same specimen and stay, once both are known.
The query uses laboratory FiO₂ only. Each hourly ratio is the median of
the newly available specimen ratios. Independently compute the median of
each measured feature. Set `<feature>_missing` before carrying values within
the stay for up to `preprocessing.imputation_limits.labs_max_hours` (24 by
default). Leading gaps remain null.

After building the observation windows, estimate the single SELECT.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --extract-labs --dry-run
```

Review the estimate before using `--live` in place of `--dry-run`. If needed,
give this query a one-run allowance with `--labs-budget-gib N` in whole GiB.
For an interrupted download, use `--resume-labs LOG` with the original
extraction log to check the completed job. Add `--live` to retrieve its
existing results. Once the source is saved, rebuild and test offline.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-labs
venv/bin/python -m pytest -q -rs tests/test_windows.py tests/test_labs.py
```

For the 24-hour landmark, the private outputs are `data/lab_events_24h.parquet`,
`data/lab_values_24h.parquet`, `results/lab_values.json` and
`figures/lab_values.png`. The feature table uses the same `stay_id` and
`icu_hour` keys as vital signs and treatment history. Keep specimen IDs
and timestamps in the source file only.

### Hourly medications and recorded fluid balance

[Medication and volume SQL](features/medications.sql) reuses the index-stay
selection. It combines ICU [input records](https://mimic.mit.edu/docs/iv/modules/icu/inputevents.html)
and [output records](https://mimic.mit.edu/docs/iv/modules/icu/outputevents.html)
in one capped query. Estimate the scan before a new download. The example
live command allows up to 2 GiB for that SELECT only. Review the estimate
and choose the cap for your run.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --extract-medications --dry-run
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --extract-medications --medications-budget-gib 2 --live
```

For a download interruption, use `--resume-medications LOG` with the
original live log to check the completed job and append `--live` to retrieve
its existing results. After the private source has been saved, rebuild offline.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-medications
venv/bin/python -m pytest -q -rs tests/test_medications.py
```

Each stay has one row at admission and each subsequent whole hour through
the landmark. The first usable checkpoint is the first one at or after
both the administration or measurement and its storage time.

- `vasopressor_status` indicates a documented infusion running at that
  checkpoint. A start is inclusive and a stop is exclusive. The five
  `*_active` flags identify agents. `*_recorded` marks a newly available
  administration record, including boluses, changes and courses that ended
  between checkpoints. Sedatives, opioids and inotropes have the same two
  flags by group. The configured labels match the first word of the
  lowercased ICU input dictionary label.
- A zero status can also mean a course finished between checkpoints or
  documentation arrived too late to observe a running infusion. The private
  report separates these cases for stays with no active checkpoints. This
  retrospective review never changes an earlier feature.
- `vasopressor_initiated` includes eligible boluses and stays on after a
  stop. `time_since_treatment_hours` is zero before initiation is known.
  It uses the earliest start documented **by that checkpoint**. A delayed
  earlier record may extend elapsed time when it arrives. Use these columns
  for the combined feature table. The earlier treatment-history file tracks
  only the cohort's first administration and may miss other records that
  became available sooner.
- Concurrent `*_rate` values sum within each drug. Vasopressin uses units/min
  and the other agents use mcg/kg/min. Weight-dependent conversions use
  weight on the same record. An inactive rate is zero. An unsupported
  active rate leaves the total missing.
- `cumulative_input_ml` counts positive mL or L components, including
  solutions and boluses. Infusions crossing admission contribute only
  the in-window portion. While running, only a documented volumetric rate
  accrues volume. `input_volume_pending` flags incomplete rate information.
  A final amount replaces the running estimate only after completion and
  documentation. Late records can change the cumulative estimate.
- `cumulative_output_ml` includes recorded signed volumes such as urine
  and drains. GU irrigant item 227488 contributes to intake, consistent
  with the direction used by the [MIT-LCP urine concept](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/urine_output.sql).
  `fluid_balance_ml` is recorded input minus output. Check `input_documented`
  and `output_documented` before interpreting zeros. Unmeasured losses and
  records without usable units cannot be inferred.

At 24 hours the private outputs are `data/medication_events_24h.parquet`,
`data/medications_24h.parquet`, `results/medications.json` and
`figures/medications.png`. The plot selects stays near the 20th, 50th and
80th percentiles of first administration time. The dashed line marks the
actual start. Markers show what was documented at each checkpoint.

### Hourly SOFA scores and ventilation parameters

[SOFA and ventilation SQL](features/sofa.sql) combines two separate row types
in one capped query using the same index-stay selection: published hourly rows
from `derived.sofa` (with `itemid` null, retained strictly for independent
scoring checks) and reduced ICU `chartevents` rows for Glasgow Coma Scale,
oxygen delivery device, ventilator mode, Hamilton mode, charted FiO₂ and PEEP.
Categorical chart strings are mapped to study support classes before transfer.

The feature rules follow MIT-LCP's
[SOFA](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/score/sofa.sql),
[GCS](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/gcs.sql),
[oxygen delivery](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/oxygen_delivery.sql),
[ventilator settings](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/ventilator_setting.sql),
[ventilation](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/treatment/ventilation.sql)
and
[urine output](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/urine_output.sql)
concepts, while reconstructing model inputs strictly from raw events stored
at or before each hourly checkpoint:

- **Configured inputs** — `sofa_features.chart` selects PEEP (`220339`,
  `224700`), ventilator mode (`223849`), Hamilton mode (`229314`) and oxygen
  delivery device (`226732`). `sofa_audit` supplies GCS (`220739`, `223900`,
  `223901`), charted FiO₂ (`223835`), MAP, platelet, bilirubin, creatinine,
  dobutamine and blood gas items. `sofa_features.urine` selects the 12 urine
  output and GU irrigant items (item `227488` subtracts as inflow).
- **Point-in-time GCS and gas exchange** — GCS uses the worst visible total
  with a 6-hour prior-component lookback (`verbal = 'No Response-ETT'` maps to
  `0` and scores `15`). Arterial PaO₂ uses same-specimen laboratory FiO₂ first,
  otherwise the most recent visible charted FiO₂ within 4 hours before the
  draw, stratified by whether invasive support was active at draw time.
- **Ventilation settings and device resets** — Support states expire after
  `sofa_features.support_gap_hours` (14 hours). Tracheostomy alone leaves
  mechanical and noninvasive ventilation flags missing. Carried FiO₂ and PEEP
  expire after `sofa_features.setting_max_hours` (4 hours), on any documented
  device category change, on `none` (FiO₂) or on non-pressure support (`high_flow`,
  `oxygen`, `none` for PEEP); a fresh reading at the transition timestamp takes
  precedence.
- **Cardiovascular and renal evidence** — Vasopressor and dobutamine rates come
  from the saved medication extract, sampled at hourly endpoints strictly after
  start and at or before stop, normalized to the configured units. Urine output
  uses only timely urine items with the published 22–30 hour duration gate.
- **Totals and endpoints** — Component scores are nullable (`0–4`) when
  unobserved; `sofa_score` sums observed components only when at least one
  component exists (`sofa_components_observed`). `delta_sofa` subtracts exact
  admission (`icu_hour = 0`) from the landmark, while
  `delta_sofa_from_first_hour` compares hour 1 to the landmark separately.
- **Reference comparison** — Every published `derived.sofa` row is rescored
  independently from its own inputs, and complete 24-hour rolling windows are
  verified against `sofa_24hours`. Landmark comparisons align only exact
  `endtime == prediction_time` rows because the published series uses a
  different clock and lacks underlying `storetime` filters.

Estimate the query before any new download. Use `--sofa-budget-gib N` only for
an approved one-run allowance above the 1 GiB default, or `--resume-sofa LOG`
to recover an interrupted completed job. Once the source is saved, rebuild and
test offline.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --extract-sofa --dry-run
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-sofa
venv/bin/python -m pytest -q -rs tests/test_sofa.py
```

For a 24-hour landmark, the private outputs are `data/sofa_events_24h.parquet`,
`data/sofa_ventilation_24h.parquet`, `data/sofa_endpoints_24h.parquet`,
`results/sofa_ventilation.json` and `figures/sofa_ventilation.png`. The figure
shows three de-identified stays at admission, hour 1 and prediction, marking
missing components explicitly.

### Unified hourly time-series construction

Once the vital sign, laboratory, medication and SOFA/ventilation hourly tables
are built, merge them offline onto the verified `(stay_id, icu_hour)` grid.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --build-timeseries
venv/bin/python -m pytest -q -rs tests/test_timeseries.py
```

The builder ([timeseries.py](../src/preprocessing/timeseries.py)) enforces exact
index equality, consecutive checkpoints from hour `0` through the landmark,
zero duplicate or datetime columns, and exclusion of identifiers, demographics,
outcomes, future assessment dates, cohort-level timing summaries, endpoint
tables and SOFA audit flags.

- **Treatment timing source** — Uses `medications_24h.parquet` for
  `vasopressor_initiated`, `vasopressor_status` and
  `time_since_treatment_hours`, cross-checked against
  `treatment_history_24h.parquet` (confirming zero landmark mismatches and no
  regressions where a later dose was recorded before the chronologically first
  dose).
- **Separated modalities and missingness** — Keeps laboratory `fio2` distinct
  from charted `ventilator_fio2`, preserves all pre-fill binary `*_missing`
  flags, expands `ventilation_status` into mutually exclusive one-hot columns
  plus `vent_status_unknown` for post-fill nulls, and leaves residual gaps as
  `NaN` in the raw tensor so population-level imputation is deferred to the
  training split.
- **Outputs** — For a 24-hour landmark, writes private owner-only files:
  `data/time_series_24h.parquet` (unified 80-column table),
  `data/sequence_metadata_24h.parquet` (per-stay sequence lengths and coverage
  counts), `data/time_series_tensor_24h.pt` (`float32` tensor `[N, T, F]`,
  boolean `valid_mask`, `stay_ids`, `hours`, `sequence_lengths`,
  `feature_names`, `feature_groups`), `results/time_series.json` and
  `figures/time_series_overview.png` (three de-identified stays aligned on
  relative hours).

### Patient-level splitting and leakage-safe preprocessing

After building the unified raw time-series tensor, split unique patients and
fit imputation/scaling parameters strictly on the training split offline.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --split-preprocess
venv/bin/python -m pytest -q -rs tests/test_split_preprocess.py
```

The splitter ([split_preprocess.py](../src/preprocessing/split_preprocess.py))
reads `experiment.random_seed`, `train_fraction`, `val_fraction`,
`test_fraction` and `stratify_by` from the configuration:

- **Patient-level stratified split** — Assigns unique `subject_id` values to
  train, validation and test splits stratified by `mortality_28day`. Stores
  `sofa_threshold_supported` in the split CSV for sensitivity reporting only,
  never as a predictor.
- **Training-only fitting and transform** — Partitions the 84 tensor features
  into 35 continuous/ordinal features, 2 nullable binary ventilation indicators
  (`mechanical_ventilation`, `noninvasive_ventilation`) and 47 binary/one-hot/flag
  features. Imputes continuous gaps with training-set observed medians, fills
  the two nullable binary flags with `0.0`, and z-scores only the 35 continuous
  features using means and standard deviations computed on observed
  (pre-imputation) training cells. Binary and one-hot columns stay in `{0, 1}`.
  Validation and test splits are transformed without refitting, keeping the
  original `valid_mask` and pre-fill `*_missing` indicators intact.
- **Automated leakage audit** — Checks zero patient and stay overlap across
  splits, invariance of fitted parameters and transformed training values under
  extreme validation/test perturbations, finite outputs, unscaled binary
  columns, exclusion of forbidden non-predictor columns and hour bounds at or
  before the landmark.
- **Outputs** — Writes private owner-only files:
  `data/split_assignments_24h.csv`, `data/preprocessor_24h.pkl.gz`,
  `data/preprocessed_{train,val,test}_24h.pkl.gz` (gzipped pickles with
  `source_tensor_indices` referencing the raw tensor),
  `results/split_summary.json` and `results/leakage_audit.json`.

### Checking SOFA source timestamps

[Laboratory chart and storage times](https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html) describe different events. This check asks whether the selected SOFA threshold has supporting documentation by the landmark. Run the estimate first and review any sources that exceed the configured job cap.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --audit-sofa --dry-run
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --audit-sofa --live
venv/bin/python -m pytest -q -rs tests/test_cohort.py
```

Each [audit query](cohort/audit/) uses the candidate query and matches the private extract by stay, landmark, SOFA time and score. The live check reconciles the six published rolling components against the recorded total. It sums supported points at that endpoint using these conservative rules.

- [Infusions](cohort/audit/infusions.sql) support up to two cardiovascular points when a positive rate is active at a rolling hourly endpoint and stored by the landmark. A one-point pressure contribution requires timely mean pressure records.
- [Laboratory](cohort/audit/labs.sql) and [chart](cohort/audit/charts.sql) checks screen storage times for the component inputs. Renal points require both creatinine and [output](cohort/audit/outputs.sql) checks. GCS screening includes prior charting in the ICU stay.
- The [blood gas concept](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/measurement/bg.sql) can use charted inspired oxygen from the preceding four hours. Screen the specimen, oxygen measurements and charted values, and cap respiratory credit at two points because higher tiers depend on ventilation status.

By default the client skips source reads whose estimates are missing or above the per-job cap. It writes partial results under `sofa_audit_partial` to keep the complete audit files separate.

For a single audit covering every source, specify a combined budget in whole GiB with `--audit-budget-gib`. For example, with a 25 GiB budget, review the preflight before running the second command.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --audit-sofa --audit-budget-gib 25 --dry-run
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml --audit-sofa --audit-budget-gib 25 --live
```

This option permits individual scans above the default within the combined budget for this invocation. The preflight requires estimates for every source and rejects an over-budget total before retrieving records. The client allocates the remaining allowance across queries, keeps the default cap as an upper bound for jobs that already fit and sets [BigQuery’s maximum bytes billed](https://docs.cloud.google.com/bigquery/docs/best-practices-costs) on each live job. Every new invocation has its own budget.

Unchecked components contribute zero supported points. An unresolved stay may still qualify. The audit screens timestamps associated with the published components and does not reconstruct every score or verify when each antibiotic order was entered. Keep the private `sofa_audit_24h.parquet` and `sofa_audit.json` alongside the original extract. Inspect skipped sources and unresolved counts before interpreting the result. Rerun the review after replacing the extract.

### Recovering an interrupted SOFA audit

Use the original budgeted run's log on the same computer, with the same account and billing project. Replace the example filename with the original log. This checks [personal job history](https://docs.cloud.google.com/bigquery/docs/managing-jobs) without running SQL or retrieving patient rows.

```bash
venv/bin/python -m src.preprocessing.extract_cohort --config config.yaml \
  --resume-audit logs/cohort_extraction_YYYYMMDD_HHMMSS.log
```

After the original process has exited and the history check succeeds, append `--live --audit-budget-gib 25` if the original budget was 25 GiB. Completed jobs must match the SQL, parameters, location and caps. Recovery reads their existing results and submits only the remaining sources under their original limits. Keep using the first log if interrupted again. Missing billed jobs, ambiguous matches, active jobs and failed jobs block recovery. An unavailable result stops the run without automatically resubmitting that job.

Local settings `database.request_timeout_seconds` and `database.query_timeout_seconds` control API requests and the wait for query results. A client timeout leaves the server status uncertain. Check history before retrying.
