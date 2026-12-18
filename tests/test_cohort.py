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
