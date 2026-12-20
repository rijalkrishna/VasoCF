"""Validate landmark schedules and availability against the private MIMIC extract."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from src.preprocessing.cohort import CohortError
from src.preprocessing.review_cohort import load_verified_cohort
from src.preprocessing.measurement_source import _checked_batches
from src.preprocessing.windows import (
    align_events,
    fill_hourly,
    hourly_grid,
    load_verified_windows,
    observation_windows,
    treatment_history,
)
from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def saved() -> tuple[Config, pd.DataFrame]:
    """Use only the actual, verified index cohort when available."""
    settings = ROOT / "config.yaml"
    if not settings.exists():
        pytest.skip("Local MIMIC-IV configuration is unavailable.")
    config = Config(settings)
    for key in ("data_dir", "results_dir", "figures_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    hour = config.get("experiment.primary_landmark")
    if not (config["paths"]["data_dir"] / f"cohort_landmark_{hour}h.parquet").exists():
        pytest.skip("Pending the private MIMIC-IV extraction.")
    return config, load_verified_cohort(config)


def _check(condition: pd.Series, message: str) -> None:
    if not condition.fillna(False).all():
        pytest.fail(message, pytrace=False)


def test_assessments_follow_prediction() -> None:
    """Reject a secondary assessment scheduled at or before its lower bound."""
    config = Config(ROOT / "config_template.yaml")
    hour = config.get("experiment.primary_landmark")
    config["outcomes"]["stability_icu_hour"] = hour
    with pytest.raises(ValueError, match="stability"):
        config.validate_config()
    config["outcomes"]["stability_icu_hour"] = config.get("outcomes.sofa_icu_hour")
    with pytest.raises(ValueError, match="SOFA"):
        config.validate_config()


@pytest.mark.parametrize("keys", [["stay_id"], ["subject_id", "hadm_id"]])
def test_event_visibility_at_real_checkpoints(saved: tuple, keys: list[str]) -> None:
    """Exercise ICU and hospital joins using real administration and entry times."""
    config, cohort = saved
    windows = observation_windows(cohort, config)
    events = cohort[[*keys, "first_vasopressor_time", "vasopressor_storetime"]].rename(
        columns={
            "first_vasopressor_time": "charttime",
            "vasopressor_storetime": "storetime",
        }
    )
    landmark = config.get("experiment.primary_landmark")
    aligned = align_events(events, windows)
    assert len(aligned) == len(cohort)
    for hour in (0, landmark // 2, landmark):
        cutoff = cohort["intime"] + pd.Timedelta(hours=hour)
        expected = (events["charttime"] <= cutoff) & (events["storetime"] <= cutoff)
        limited = align_events(events, windows.assign(prediction_time=cutoff))
        selected = cohort.loc[expected, "stay_id"].reset_index(drop=True)
        if not limited["stay_id"].reset_index(drop=True).equals(selected):
            pytest.fail(
                "Event or documentation time escaped the cutoff.", pytrace=False
            )
        _check(aligned["icu_hour"].le(hour).eq(expected), "Wrong visibility hour.")

    # Narrow the interval to its final instant to exercise the lower boundary.
    at_end = align_events(
        events, windows.assign(observation_start=windows.prediction_time)
    )
    assert len(at_end) == int(events["charttime"].eq(windows.prediction_time).sum())
    for key in ("charttime", "storetime"):
        with pytest.raises(CohortError, match="both"):
            align_events(events.drop(columns=key), windows)
        redacted = events.copy()
        redacted[key] = pd.NaT
        assert align_events(redacted, windows).empty


def test_download_requires_exact_coverage(saved: tuple) -> None:
    """Check streamed counts and membership on the real cohort keys in memory."""
    _, cohort = saved
    keys = pa.Table.from_pandas(cohort[["stay_id"]], preserve_index=False)
    batches = keys.to_batches(max_chunksize=1024)
    expected = set(cohort.stay_id)
    assert sum(
        b.num_rows for b in _checked_batches(batches, len(cohort), expected)
    ) == len(cohort)
    truncated = batches[:-1]
    for total in (len(cohort), sum(b.num_rows for b in truncated)):
        with pytest.raises(CohortError, match="Previous file preserved"):
            list(_checked_batches(truncated, total, expected))


def test_bounded_hourly_fill_on_recorded_initiation_times(saved: tuple) -> None:
    """Check shared grid and fill mechanics using actual first-dose records."""
    config, cohort = saved
    landmark = config.get("experiment.primary_landmark")
    directory = config["paths"]["data_dir"]
    path = directory / f"treatment_history_{landmark}h.parquet"
    if (
        not path.exists()
        or not (directory / f"observation_windows_{landmark}h.parquet").exists()
    ):
        pytest.skip("Pending the real observation windows and treatment history.")
    windows = load_verified_windows(config)
    grid = hourly_grid(windows, landmark)
    timeline = pd.read_parquet(path, columns=["stay_id", "icu_hour"])
    if not grid.equals(pd.MultiIndex.from_frame(timeline)):
        pytest.fail("Hourly keys differ from the treatment timeline.", pytrace=False)
    events = cohort[
        ["stay_id", "first_vasopressor_time", "vasopressor_storetime"]
    ].rename(
        columns={
            "first_vasopressor_time": "charttime",
            "vasopressor_storetime": "storetime",
        }
    )
    starts = align_events(events, windows)
    sparse = starts.set_index(["stay_id", "icu_hour"])[["event_hour"]].reindex(grid)
    recorded = (
        starts.set_index("stay_id").reindex(timeline.stay_id).reset_index(drop=True)
    )
    lag = timeline.icu_hour - recorded.icu_hour
    for limit in (0, 6):
        filled = fill_hourly(sparse, {"event_hour": limit}).reset_index(drop=True)
        expected = recorded.event_hour.where(lag.between(0, limit))
        if not filled.event_hour.equals(expected):
            pytest.fail("Fill exceeded its time or stay boundary.", pytrace=False)
        _check(filled.event_hour_missing.eq(lag.ne(0)), "Fill changed missingness.")
    with pytest.raises(CohortError, match="consecutive"):
        fill_hourly(sparse.iloc[::-1], {"event_hour": 6})


def test_earlier_hour_never_uses_later_documentation(saved: tuple) -> None:
    """A full timeline must match re-querying only records known at each hour."""
    config, cohort = saved
    windows = observation_windows(cohort, config)
    events = cohort.rename(
        columns={
            "first_vasopressor_time": "charttime",
            "vasopressor_storetime": "storetime",
        }
    )
    starts = align_events(events, windows)
    assert set(starts) == {
        "stay_id",
        "charttime",
        "storetime",
        "event_hour",
        "icu_hour",
    }
    landmark = config.get("experiment.primary_landmark")
    history = treatment_history(starts, landmark)
    for hour, step in history.groupby("icu_hour"):
        as_of = cohort["intime"] + pd.Timedelta(hours=hour)
        available = events.charttime.le(as_of) & events.storetime.le(as_of)
        elapsed = (as_of - events.charttime) / pd.Timedelta(hours=1)
        step = step.reset_index(drop=True)
        _check(step.stay_id.eq(cohort.stay_id), "Hourly stay membership changed.")
        _check(step.vasopressor_initiated.eq(available), "Early or late initiation.")
        delta = step.time_since_treatment_hours - elapsed.where(available, 0)
        _check(delta.abs().lt(1e-10), "Elapsed time uses unavailable evidence.")


def test_saved_observation_windows(saved: tuple) -> None:
    """Verify the artifacts and independently replay all hourly features."""
    config, cohort = saved
    landmark = config.get("experiment.primary_landmark")
    data = config["paths"]["data_dir"]
    schedule = data / f"observation_windows_{landmark}h.parquet"
    history = data / f"treatment_history_{landmark}h.parquet"
    report = config["paths"]["results_dir"] / "observation_windows.json"
    plot = config["paths"]["figures_dir"] / "observation_windows.png"
    paths = [schedule, history, report, plot]
    if not any(path.exists() for path in paths):
        pytest.skip("Pending local window construction.")
    assert all(path.stat().st_mode & 0o077 == 0 for path in paths)
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    summary = json.loads(report.read_text())
    windows = pd.read_parquet(schedule)
    steps = pd.read_parquet(history)
    assert len(windows) == len(cohort) == summary["n"]
    assert summary["derived_build"] == config.expected_derived_build()
    _check(windows.stay_id.eq(cohort.stay_id), "Stay order changed.")
    _check(windows.observation_start.eq(cohort.intime), "Incorrect time origin.")
    _check(windows.observation_end.eq(windows.prediction_time), "Incorrect cutoff.")
    _check(windows.prediction_time.eq(cohort.landmark_time), "Prediction mismatch.")
    _check(windows.mortality_followup_end.eq(cohort.followup_end), "Horizon mismatch.")
    for name in ("stability", "sofa"):
        time = windows[f"{name}_assessment_time"]
        hours = config.get(f"outcomes.{name}_icu_hour")
        _check(time.eq(cohort.intime + pd.Timedelta(hours=hours)), "Assessment offset.")
        _check(time.gt(windows.prediction_time), "Assessment before prediction.")
    audit = data / f"sofa_audit_{landmark}h.parquet"
    supported = windows.sofa_threshold_supported
    if audit.exists():
        flags = pd.read_parquet(audit)
        _check(supported.eq(flags.sofa_threshold_supported), "Audit flag mismatch.")
    else:
        _check(supported.isna(), "Unaudited stays were classified.")
    assert summary["sofa_support"] == {
        "supported": int(supported.sum()),
        "unresolved": int((~supported).sum()),
        "unaudited": int(supported.isna().sum()),
    }

    assert list(steps) == [
        "stay_id",
        "icu_hour",
        "vasopressor_initiated",
        "time_since_treatment_hours",
    ]
    assert len(steps) == len(cohort) * (landmark + 1) == summary["hourly_rows"]
    _check(
        steps.stay_id.eq(cohort.stay_id.repeat(landmark + 1).reset_index(drop=True)),
        "Hourly stay mismatch.",
    )
    _check(steps.icu_hour.eq(steps.index % (landmark + 1)), "Hourly order mismatch.")
    starts = align_events(
        cohort.rename(
            columns={
                "first_vasopressor_time": "charttime",
                "vasopressor_storetime": "storetime",
            }
        ),
        windows,
    )
    if not steps.equals(treatment_history(starts, landmark)):
        pytest.fail("Saved treatment history failed replay.", pytrace=False)
    first_check = cohort.intime + (
        cohort.first_vasopressor_time - cohort.intime
    ).dt.ceil("h")
    assert summary["delayed_beyond_first_checkpoint"] == int(
        cohort.vasopressor_storetime.gt(first_check).sum()
    )
