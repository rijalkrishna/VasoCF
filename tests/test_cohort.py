"""Check real cohort outputs locally. Never create, download or log patient rows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("alias", ["hosp", "icu", "derived"])
def test_reject_substitute_dataset(alias: str) -> None:
    """Reject a substituted data source before connecting to BigQuery."""
    config = Config(ROOT / "config_template.yaml")
    config["database"]["datasets"][alias] += "_demo"
    with pytest.raises(ValueError, match="full versioned"):
        config.validate_config()


def test_invalid_settings() -> None:
    """Require a bounded fluid window and disjoint medication categories."""
    config = Config(ROOT / "config_template.yaml")
    config["experiment"]["fluid_window_hours"] = 25
    with pytest.raises(ValueError, match="fluid window"):
        config.validate_config()
    config["experiment"]["fluid_window_hours"] = 3
    bounds = config.get("reporting.weight_review_kg")
    config["reporting"]["weight_review_kg"] = bounds[::-1]
    with pytest.raises(ValueError, match="weight_review_kg"):
        config.validate_config()
    config["reporting"]["weight_review_kg"] = bounds
    config["features"]["crystalloid_itemids"]["LR"] = config.get(
        "features.vasopressor_itemids.norepinephrine"
    )
    with pytest.raises(ValueError, match="crystalloid"):
        config.validate_config()


@pytest.fixture(scope="module")
def extract() -> tuple[Config, pd.DataFrame, dict[str, Any]]:
    """Read only the private outputs of the authorized MIMIC-IV pipeline."""
    if not (ROOT / "config.yaml").exists():
        pytest.skip("Local MIMIC-IV configuration is unavailable.")
    config = Config(ROOT / "config.yaml")
    landmark = config.get("experiment.primary_landmark")
    data = ROOT / config.get("paths.data_dir") / f"cohort_landmark_{landmark}h"
    report = ROOT / config.get("paths.results_dir") / "cohort_summary.json"
    plot = ROOT / config.get("paths.figures_dir") / "time_to_vasopressor.png"
    paths = [data.with_suffix(".parquet"), data.with_suffix(".csv"), report, plot]
    if not any(p.exists() for p in paths):
        pytest.skip("Pending the authorized MIMIC-IV BigQuery extraction.")
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    assert all(p.stat().st_mode & 0o077 == 0 for p in paths)
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["source_datasets"] == config.get("database.datasets")
    assert summary["derived_build"] == config.expected_derived_build()
    assert summary["landmark_hours"] == landmark
    assert summary["followup_days"] == config.get("outcomes.followup_days")
    frame = pd.read_parquet(paths[0])
    assert len(frame) == summary["n"] > 0
    return config, frame, summary


def _require(condition: pd.Series, message: str) -> None:
    # Avoid placing patient values in pytest's assertion introspection.
    if not condition.fillna(False).all():
        pytest.fail(message, pytrace=False)


def test_real_exports_agree(extract: tuple) -> None:
    """Compare both private exports without exposing record values on failure."""
    config, frame, _ = extract
    data = ROOT / config.get("paths.data_dir")
    path = data / f"cohort_landmark_{config.get('experiment.primary_landmark')}h.csv"
    dates = frame.select_dtypes(include=["datetime"]).columns.tolist()
    csv = pd.read_csv(path, parse_dates=dates, float_precision="round_trip")
    if not csv.columns.equals(frame.columns) or len(csv) != len(frame):
        pytest.fail("Cohort export structure mismatch.", pytrace=False)
    for column in frame:
        a, b = frame[column], csv[column]
        _require(a.eq(b) | (a.isna() & b.isna()), f"Export mismatch in {column}.")


def test_real_quality_review(extract: tuple) -> None:
    """Recompute sensitivity counts independently from the saved index stays."""
    config, rows, summary = extract
    report = summary["quality_review"]
    conflict = rows["landmark_time"].ge(rows["dischtime"])
    assert report["hospital_discharge_by_landmark"] == int(conflict.sum())
    restricted = report["excluding_discharge_conflicts_from_saved_stays"]
    days = config.get("outcomes.followup_days")
    outcomes = rows.loc[~conflict, f"mortality_{days}day"].dropna()
    assert restricted["n"] == len(rows) - int(conflict.sum())
    assert restricted["known_outcomes"] == len(outcomes)
    assert restricted["deaths"] == int(outcomes.sum())
    assert restricted["mortality_rate"] == (
        float(outcomes.mean()) if len(outcomes) else None
    )
    low, high = report["weight_review_kg"]
    weight = rows["weight_kg"]
    outside = (weight < low) | (weight > high)
    assert report["outside_weight_range"] == int(outside.sum())
    assert report["missing_weight"] == int(weight.isna().sum())
    assert report["fluid_proxy_positive_outside_weight_range"] == int(
        (outside & rows["adequate_fluid_proxy"].eq(1)).sum()
    )


def test_real_landmark_and_exposure(extract: tuple) -> None:
    """Check age, unique index stays and closed treatment and ICU boundaries."""
    config, rows, _ = extract
    start = rows["intime"]
    end = start + pd.Timedelta(hours=config.get("experiment.primary_landmark"))
    _require(~rows["subject_id"].duplicated(), "Duplicate patients.")
    _require(~rows["stay_id"].duplicated(), "Duplicate ICU stays.")
    _require(rows["age"] >= config.get("experiment.min_age"), "Age below threshold.")
    _require((rows["landmark_time"] == end) & (rows["outtime"] > end), "ICU cutoff.")
    for key in ("first_vasopressor_time", "sofa_time"):
        _require(rows[key].between(start, end), f"Out-of-window {key}.")
    for key in (
        "vasopressor_storetime",
        "antibiotic_time",
        "culture_time",
        "suspected_infection_time",
    ):
        _require(rows[key] <= end, f"Missing or late {key}.")
    _require(
        (rows["first_vasopressor_time"] - start) / pd.Timedelta(hours=1)
        == rows["time_to_vasopressor_hours"],
        "Elapsed time mismatch.",
    )
    ids = config.get("features.vasopressor_itemids")
    _require(
        rows["first_vasopressor"].map(ids) == rows["first_vasopressor_itemid"],
        "Medication ID mismatch.",
    )


def test_real_sepsis_and_fluids(extract: tuple) -> None:
    """Verify the SOFA window and fluid threshold on the actual cohort."""
    config, rows, _ = extract
    settings = config["experiment"]
    delta = (rows["sofa_time"] - rows["suspected_infection_time"]) / pd.Timedelta(
        hours=1
    )
    _require(
        delta.between(
            -settings["sofa_hours_before_suspicion"],
            settings["sofa_hours_after_suspicion"],
        ),
        "SOFA timing mismatch.",
    )
    _require(rows["sofa_score"] >= settings["min_sofa"], "SOFA below threshold.")
    met = (
        rows["crystalloid_ml_per_kg"]
        .ge(settings["crystalloid_ml_per_kg"])
        .fillna(False)
    )
    _require(rows["adequate_fluid_proxy"] == met, "Fluid threshold mismatch.")
    _require(
        rows["weight_kg"].notna() | rows["fluid_proxy_incomplete"],
        "Unflagged missing fluid weight.",
    )


def test_real_mortality(extract: tuple) -> None:
    """Independently verify death precedence, horizon and follow-up coverage."""
    config, rows, summary = extract
    days = config.get("outcomes.followup_days")
    label = rows[f"mortality_{days}day"]
    landmark = rows["landmark_time"]
    horizon = landmark + pd.Timedelta(days=days)
    death, dod = rows["deathtime"], rows["dod"]
    exact = death.notna()
    dated = ~exact & dod.notna()
    _require(death[exact] > landmark[exact], "Death at or before landmark.")
    _require(dod[dated] > landmark[dated].dt.normalize(), "Ambiguous survival.")
    _require(label[exact] == (death[exact] <= horizon[exact]), "Exact death mismatch.")
    _require(
        label[dated] == (dod[dated] <= horizon[dated].dt.normalize()),
        "Death date mismatch.",
    )
    unknown = ~exact & ~dated
    coverage = rows["last_discharge"] + pd.DateOffset(
        years=config.get("outcomes.death_coverage_years")
    )
    sufficient = (coverage >= horizon) & (rows["hospital_expire_flag"] == 0)
    _require(label[unknown & sufficient] == 0, "Missing covered survivor.")
    _require(label[unknown & ~sufficient].isna(), "Unverified survival assigned.")
    assert summary["known_outcomes"] == int(label.count())
    assert summary["deaths"] == int(label.sum())
    assert summary["mortality_rate"] == (float(label.mean()) if label.count() else None)


def test_saved_cohort_review(extract: tuple) -> None:
    """Distinguish incomplete from negative evidence in the private extract."""
    from src.preprocessing.review_cohort import review_flags

    config, frame, summary = extract
    flags = review_flags(frame, config)
    _require(flags.stay_id.eq(frame.stay_id), "Review and cohort stay order differ.")
    _require(
        flags.hospital_discharge_conflict.eq(frame.dischtime <= frame.landmark_time),
        "Hospital timing flags differ.",
    )
    proxy = flags.fluid_proxy_reviewed
    usable = frame.weight_kg.between(*config.get("reporting.weight_review_kg"))
    enough = frame.crystalloid_ml_per_kg.ge(
        config.get("experiment.crystalloid_ml_per_kg")
    )
    known_positive = usable & enough
    known_negative = usable & ~enough & frame.unquantified_fluid_events.eq(0)
    _require(proxy[known_positive].eq(1), "Documented fluid threshold lost.")
    _require(proxy[known_negative].eq(0), "Complete low volume misclassified.")
    _require(
        proxy[~(known_positive | known_negative)].isna(),
        "Unknown fluid status imputed.",
    )
    assert len(flags) == summary["n"]


def test_cohort_replay(extract: tuple) -> None:
    """Reject a review when the configured evidence window conflicts with saved data."""
    from src.preprocessing.cohort import CohortError
    from src.preprocessing.review_cohort import load_verified_cohort

    config, frame, _ = extract
    local = Config(config.config_path)
    assert len(load_verified_cohort(local)) == len(frame)
    # Narrow only the study window. All measurements remain from the actual extract.
    local["experiment"]["sofa_hours_after_suspicion"] = 1
    with pytest.raises(CohortError, match="landmark evidence|summary"):
        load_verified_cohort(local)


def test_real_sofa_source_review(extract: tuple) -> None:
    """Check reconciliation and the effect of missing evidence on actual source data."""
    from src.preprocessing.sofa_audit import KEYS, screen_components

    config, rows, _ = extract
    hour = config.get("experiment.primary_landmark")
    path = ROOT / config.get("paths.data_dir") / f"sofa_audit_{hour}h.parquet"
    report = ROOT / config.get("paths.results_dir") / "sofa_audit.json"
    if not path.exists() and not report.exists():
        pytest.skip("Pending the live SOFA source audit.")
    assert path.stat().st_mode & 0o077 == 0
    assert report.stat().st_mode & 0o077 == 0
    flags = pd.read_parquet(path)
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert flags[KEYS].equals(rows[KEYS])
    assert summary["derived_build"] == config.expected_derived_build()
    assert summary["n"] == len(flags)
    min_sofa = config.get("experiment.min_sofa")
    _require(flags.supported_points.between(0, rows.sofa_score), "Invalid point bound.")
    _require(
        flags.sofa_threshold_supported.eq(flags.supported_points.ge(min_sofa)),
        "SOFA support does not match recorded evidence.",
    )
    assert summary["supported"] == int(flags.sofa_threshold_supported.sum())
    assert summary["unresolved"] == len(rows) - summary["supported"]
    no_sources = flags.drop(columns=flags.filter(regex="_available$").columns)
    assert not screen_components(no_sources, min_sofa).sofa_threshold_supported.any()


def test_sofa_review_replays_and_reconciles_groups(
    extract: tuple, tmp_path: Path
) -> None:
    """Verify group totals and evidence overlaps on the actual selected stays."""
    from src.preprocessing.review_sofa import review_sofa

    config, cohort, summary = extract
    results = ROOT / config.get("paths.results_dir")
    report = results / "sofa_audit.json"
    hour = config.get("experiment.primary_landmark")
    data = ROOT / config.get("paths.data_dir")
    audit = data / f"sofa_audit_{hour}h.parquet"
    if not report.exists() and not audit.exists():
        pytest.skip("Pending the live SOFA source audit.")
    local = Config(ROOT / "config.yaml")
    local["paths"]["results_dir"] = str(tmp_path)
    local["paths"]["data_dir"] = str(data)
    (tmp_path / report.name).write_bytes(report.read_bytes())
    review = review_sofa(local, cohort)
    target = tmp_path / "sofa_review.json"
    assert target.stat().st_mode & 0o077 == 0
    assert review is not None and review == json.loads(target.read_text())
    flags = pd.read_parquet(audit)
    for key in ("n", "known_outcomes", "deaths"):
        assert review["supported"][key] + review["unresolved"][key] == summary[key]
    unresolved = ~flags["sofa_threshold_supported"]
    assert review["unresolved"]["n"] == int(unresolved.sum())
    assert sum(review["unresolved_by_supported_points"].values()) == int(
        unresolved.sum()
    )
    gaps = review["unresolved_evidence"]
    assert (
        gaps["cardiovascular_without_matching_infusion"]
        + gaps["renal_without_both_checks"]
        - gaps["both_gaps"]
        + gaps["neither_gap"]
    ) == int(unresolved.sum())
    later = cohort["first_vasopressor_time"] > flags["sofa_time"]
    cv_gap = (flags["cardiovascular"] >= 2) & ~flags["infusion_available"]
    assert gaps["first_pressor_after_sofa_among_infusion_gaps"] == int(
        (unresolved & cv_gap & later).sum()
    )
    for group, mask in (("supported", ~unresolved), ("unresolved", unresolved)):
        rows = cohort.loc[mask]
        label = rows[f"mortality_{summary['followup_days']}day"]
        expected = float(label.mean()) if label.count() else None
        assert review[group]["mortality_rate"] == expected


def test_sofa_review_rejects_incomplete_evidence(extract: tuple) -> None:
    """Reject stale keys, missing checks or totals inconsistent with real evidence."""
    from src.preprocessing.cohort import CohortError
    from src.preprocessing.review_sofa import summarize_audit

    config, cohort, _ = extract
    report = ROOT / config.get("paths.results_dir") / "sofa_audit.json"
    hour = config.get("experiment.primary_landmark")
    audit = ROOT / config.get("paths.data_dir") / f"sofa_audit_{hour}h.parquet"
    if not report.exists() and not audit.exists():
        pytest.skip("Pending the live SOFA source audit.")
    meta = json.loads(report.read_text())
    flags = pd.read_parquet(audit)
    for other in (flags.iloc[:-1], flags.drop(columns=["output_available"])):
        with pytest.raises(CohortError):
            summarize_audit(cohort, other, meta, config)
    for change in (
        {"all_sources_checked": False},
        {"supported": meta["supported"] + 1},
    ):
        with pytest.raises(CohortError):
            summarize_audit(cohort, flags, {**meta, **change}, config)
