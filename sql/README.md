# MIMIC-IV SQL references

Task 1 uses MIMIC-IV [v3.1](https://physionet.org/content/mimiciv/3.1/) on BigQuery. On 2026-12-18 the table `physionet-data.mimiciv_3_1_derived._metadata` reported these build identifiers.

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
| [Suspicion of infection](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/sepsis/suspicion_of_infection.sql) and [Sepsis-3](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/sepsis/sepsis3.sql) | Check the antibiotic, culture and SOFA times against the project's landmark before defining eligibility in Task 2. |
| [SOFA](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/score/sofa.sql) | Compare time intervals and the rolling score. |
| [Ventilation](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/treatment/ventilation.sql) | Review interval boundaries and ventilation status. |
| [Vasoactive agents](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/vasoactive_agent.sql) | Review overlapping infusion intervals and units for the five study agents. |

The configured item IDs agree with the upstream medication scripts for [norepinephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/norepinephrine.sql) (221906), [epinephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/epinephrine.sql) (221289), [vasopressin](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/vasopressin.sql) (222315), [dopamine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/dopamine.sql) (221662) and [phenylephrine](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/mimic-iv/concepts/medication/phenylephrine.sql) (221749). Confirm against the live ICU dictionary before extraction. The derived vasopressin rate uses units/hour. The project target is units/minute. Check the source unit before conversion.

Task 1 references upstream SQL by link. Preserve the [MIT copyright and permission notice](https://github.com/MIT-LCP/mimic-code/blob/v3.0.1/LICENSE) with any future copies or adaptations. Document changes and develop the study-specific cohort, time windows and features separately. The older sepsis3-mimic implementation is a historical reference for MIMIC-III.

For an optional local checkout of the reviewed SQL on a connected computer, run from the project root.

```bash
git clone --depth 1 --branch v3.0.1 https://github.com/MIT-LCP/mimic-code.git external/mimic-code
git -C external/mimic-code rev-parse HEAD
```

The checkout should report the reviewed release commit `c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e`. Use `bash scripts/setup_task1.sh --release-only` to verify the BigQuery snapshot independently.
