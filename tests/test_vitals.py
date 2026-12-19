"""Check vital sign settings, SQL and real private MIMIC-IV outputs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.extract_cohort import _budget_bytes, _query_parameters, main
from src.preprocessing.vital_source import vital_batches, vital_events_path, vital_query
from src.preprocessing.vitals import clean_readings
from src.preprocessing.windows import load_verified_windows
from src.utils import Config
from src.utils.config import VITAL_SIGNS

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


def test_source_mapping_and_query_parameters() -> None:
    """Match the reviewed MIT-LCP measurement groups and bind each parameter once."""
    config = Config(TEMPLATE)
    ids = config.get("features.vital_sign_itemids")
    assert ids == {
        "heart_rate": [220045],
        "map": [220052, 220181, 225312],
        "sbp": [220050, 220179, 225309],
        "dbp": [220051, 220180, 225310],
        "spo2": [220277],
        "temperature": [223762],
        "temperature_f": [223761],
        "resp_rate": [220210, 224690],
    }
    directory = ROOT / config.get("paths.sql_dir")
    parameters = _query_parameters(config)

    def template(name: str) -> tuple:
        path = directory / "cohort" / f"{name}.sql"
        return path.read_text(encoding="utf-8"), parameters[name]

    body = (directory / "features" / "vitals.sql").read_text(encoding="utf-8")
    sql, params = vital_query(
        config, template("candidates"), template("treatments"), body
    )
    named = {p.name: p for p in params}
    assert len(named) == len(params)
    assert set(named) == set(re.findall(r"@(\w+)", sql))
    assert set(named["vital_ids"].values) == {
        i for group in ids.values() for i in group
    }
    assert not {"stay_id", "stay_ids", "subject_id"} & set(named)
    tables = set(re.findall(r"\{([a-z]+\.\w+)\}", sql))
    assert "icu.chartevents" in tables <= set(config.access_check_tables())
    assert "LEFT JOIN {icu.chartevents}" in body
    assert "v.charttime BETWEEN i.intime AND i.landmark_time" in body
    assert "v.storetime <= i.landmark_time" in body
    assert "v.itemid IN UNNEST(@vital_ids)" in body
    assert "QUALIFY ROW_NUMBER()" in body


def test_validate_vital_settings() -> None:
    """Reject ambiguous mappings, broken bounds and excessive carry duration."""
    config = Config(TEMPLATE)
    groups = config.get("features.vital_sign_itemids")
    groups["temperature_f"] = groups["temperature"]
    with pytest.raises(ValueError, match="distinct"):
        config.validate_config()
    config = Config(TEMPLATE)
    limits = config.get("preprocessing.imputation_limits")
    for value in (-1, True, 1.5, 7):
        limits["map"] = value
        with pytest.raises(ValueError, match="fill limit"):
            config.validate_config()
    limits["map"] = 0
    config.validate_config()
    config.get("preprocessing.clinical_ranges")["map"].reverse()
    with pytest.raises(ValueError, match="clinical bounds"):
        config.validate_config()


@pytest.mark.parametrize("name", VITAL_SIGNS)
def test_configured_range_endpoints(name: str) -> None:
    """Exercise numerical configuration boundaries without constructing records."""
    config = Config(TEMPLATE)
    lower, upper = config.get(f"preprocessing.clinical_ranges.{name}")
    bounds = pd.Series([lower, upper], dtype=float)
    assert clean_readings(bounds, name, config).equals(bounds)
    outside = pd.Series([np.nextafter(lower, -np.inf), np.nextafter(upper, np.inf)])
    assert clean_readings(outside, name, config).isna().all()
    if name == "temperature":
        fahrenheit = bounds * 1.8 + 32
        assert clean_readings(fahrenheit, "temperature_f", config).equals(bounds)


@pytest.mark.parametrize(
    "options",
    [
        "--build-vitals --live",
        "--build-vitals --dry-run",
        "--build-vitals --extract-vitals",
        "--extract-vitals --audit-sofa",
        "--extract-vitals --audit-budget-gib 25",
        "--vitals-budget-gib 2",
        "--extract-vitals --vitals-budget-gib 0",
        "--extract-vitals --vitals-budget-gib 8589934592",
        "--resume-vitals missing.log --vitals-budget-gib 2",
    ],
)
def test_invalid_vital_options(monkeypatch: pytest.MonkeyPatch, options: str) -> None:
    """Reject conflicting operations or unsafe budgets before cloud access."""
    assert _budget_bytes("1") == 2**30
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2


@pytest.fixture(scope="module")
def saved() -> tuple:
    """Require a real download for any chart-event or feature assertion."""
    settings = ROOT / "config.yaml"
    if not settings.is_file():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "results_dir", "figures_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    source = vital_events_path(config)
    if not source.is_file():
        pytest.skip("Pending the private MIMIC-IV vital sign download.")
    hour = config.get("experiment.primary_landmark")
    paths = config["paths"]
    data = paths["data_dir"] / f"vital_signs_{hour}h.parquet"
    report = paths["results_dir"] / "vital_signs.json"
    figure = paths["figures_dir"] / "vital_signs.png"
    for path in (source, data, report, figure):
        assert path.stat().st_mode & 0o077 == 0
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    windows = load_verified_windows(config).set_index("stay_id")
    hourly = pd.read_parquet(data).set_index(["stay_id", "icu_hour"])
    summary = json.loads(report.read_text(encoding="utf-8"))
    expected = pd.MultiIndex.from_product([windows.index, range(hour + 1)])
    if not hourly.index.equals(expected):
        pytest.fail("Incomplete or reordered vital sign checkpoints.", pytrace=False)
    assert set(hourly) == {*VITAL_SIGNS, *(f"{name}_missing" for name in VITAL_SIGNS)}
    assert len(windows) == summary["n"]
    assert len(hourly) == summary["hourly_rows"]
    assert summary["derived_build"] == config.expected_derived_build()
    assert summary["itemids"] == config.get("features.vital_sign_itemids")
    return config, windows, hourly, summary


def test_source_coverage_and_missing_stays(saved: tuple) -> None:
    """Reconcile the left join, delayed readings and stays without chart events."""
    config, windows, hourly, summary = saved
    measured = set()
    markers = []
    readings = delayed = 0
    for batch in vital_batches(config):
        frame = batch.to_pandas()
        empty = frame.itemid.isna()
        if frame.loc[empty, ["charttime", "storetime", "valuenum"]].notna().any().any():
            pytest.fail("Unexpected values in a no-event marker.", pytrace=False)
        markers.extend(frame.loc[empty, "stay_id"])
        events = frame.loc[~empty]
        measured.update(events.stay_id.unique())
        readings += len(events)
        start = events.stay_id.map(windows.observation_start)
        first_check = start + (events.charttime - start).dt.ceil("h")
        delayed += int(events.storetime.gt(first_check).sum())

    missing = set(markers)
    if missing & measured or missing | measured != set(windows.index):
        pytest.fail("Chart source and observation stays differ.", pytrace=False)
    assert len(missing) == len(markers) == summary["stays_without_events"]
    assert readings == sum(s["measurements"] for s in summary["vital_signs"].values())
    assert delayed == summary["readings_delayed_past_chart_checkpoint"]
    gaps = hourly.loc[hourly.index.isin(missing, level="stay_id")]
    assert len(gaps) == len(missing) * (summary["landmark_hours"] + 1)
    flags = [f"{name}_missing" for name in VITAL_SIGNS]
    if gaps[list(VITAL_SIGNS)].notna().any().any() or not gaps[flags].eq(1).all().all():
        pytest.fail("A stay without readings acquired a vital sign.", pytrace=False)


@pytest.mark.parametrize("name", VITAL_SIGNS)
def test_real_measurements_and_hourly_features(saved: tuple, name: str) -> None:
    """Independently recompute every sign, hourly mean, missing flag and fill."""
    config, windows, hourly, summary = saved
    groups = config.get("features.vital_sign_itemids")
    ids = list(groups[name])
    if name == "temperature":
        ids.extend(groups["temperature_f"])
    rows = pd.read_parquet(vital_events_path(config), filters=[("itemid", "in", ids)])
    start = rows.stay_id.map(windows.observation_start)
    cutoff = rows.stay_id.map(windows.prediction_time)
    timely = rows.charttime.between(start, cutoff) & rows.storetime.le(cutoff)
    if rows.empty or not timely.fillna(False).all():
        pytest.fail("Missing or late source evidence.", pytrace=False)
    available = rows[["charttime", "storetime"]].max(axis=1)
    rows["icu_hour"] = np.ceil((available - start) / pd.Timedelta(hours=1)).astype(int)
    fahrenheit = rows.itemid.isin(groups["temperature_f"])
    numeric = rows.valuenum.where(~fahrenheit, (rows.valuenum - 32) * 5 / 9)
    lower, upper = config.get(f"preprocessing.clinical_ranges.{name}")
    rows["valid"] = numeric.where(numeric.between(lower, upper))
    grouped = rows.groupby(["stay_id", "icu_hour"]).valid
    means = grouped.mean().reindex(hourly.index)
    counts = summary["vital_signs"][name]
    assert counts["measurements"] == len(rows)
    assert counts["valid_readings"] == int(rows.valid.count())
    assert counts["outside_range"] == int(numeric.count() - rows.valid.count())
    assert counts["checkpoints_with_multiple_readings"] == int(
        grouped.count().gt(1).sum()
    )
    flag = hourly[f"{name}_missing"]
    if not flag.eq(means.isna().astype("int8")).all():
        pytest.fail("Incorrect pre-fill missingness.", pytrace=False)
    expected = means.copy()
    limit = config.get(f"preprocessing.imputation_limits.{name}")
    for lag in range(1, limit + 1):
        expected = expected.fillna(means.groupby(level="stay_id").shift(lag))
    if not np.allclose(hourly[name], expected, rtol=1e-10, atol=1e-10, equal_nan=True):
        pytest.fail("Hourly measurement or carry-forward mismatch.", pytrace=False)
    assert counts["observed"] == int(means.count())
    assert counts["unfilled"] == int(expected.isna().sum())
    assert counts["forward_filled"] == int(expected.count() - means.count())
