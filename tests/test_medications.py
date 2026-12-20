"""Independent checks of medication and volume timing against the private source."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.cohort import CohortError
from src.preprocessing.extract_cohort import _query_parameters, main
from src.preprocessing.medication_source import MEDICATIONS, medication_query
from src.preprocessing.medications import standardize_rate
from src.preprocessing.windows import load_verified_windows
from src.utils.config import Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"
HOUR = pd.Timedelta(hours=1)


def test_medication_query() -> None:
    """Check the single parameterized SELECT and both event time restrictions."""
    config = Config(TEMPLATE)
    directory = ROOT / config.get("paths.sql_dir")
    parameters = _query_parameters(config)

    def template(name: str) -> tuple:
        path = directory / "cohort" / f"{name}.sql"
        return path.read_text(encoding="utf-8"), parameters[name]

    body = (directory / "features" / "medications.sql").read_text(encoding="utf-8")
    sql, params = medication_query(
        config, template("candidates"), template("treatments"), body
    )
    named = {p.name: p for p in params}
    assert len(named) == len(params)
    assert set(named) == set(re.findall(r"@(\w+)", sql))
    assert set(re.findall(r"\{([a-z]+\.\w+)\}", sql)) <= set(
        config.access_check_tables()
    )
    assert set(named["pressor_ids"].values) == set(
        config.get("features.vasopressor_itemids").values()
    )
    assert {
        "propofol",
        "midazolam",
        "dexmedetomidine",
        "fentanyl",
        "dobutamine",
    } <= set(named["drug_names"].values)
    assert config.get("features.irrigant_input_itemid") == 227488
    assert "v.starttime <= i.landmark_time AND v.storetime <= i.landmark_time" in body
    assert "o.charttime BETWEEN i.intime AND i.landmark_time" in body
    assert "o.storetime <= i.landmark_time" in body
    assert "GREATEST(i.intime, v.starttime)" in body
    assert "IF(v.endtime <= i.landmark_time, v.endtime, NULL)" in body
    assert (
        "v.statusdescription IN ('Changed', 'Paused', 'FinishedRunning', 'Stopped')"
        in body
    )
    assert "UNION ALL" in body


def test_medication_config() -> None:
    """Reject mismatched targets and overlapping medication definitions."""
    config = Config(TEMPLATE)
    config.get("features.dose_units")["vasopressin"] = "units/hour"
    with pytest.raises(ValueError, match="pressor rate"):
        config.validate_config()
    config = Config(TEMPLATE)
    config.get(MEDICATIONS.item_key)["sedative"].append("fentanyl")
    with pytest.raises(ValueError, match="co-medication"):
        config.validate_config()
    config = Config(TEMPLATE)
    config["features"]["irrigant_input_itemid"] = None
    with pytest.raises(ValueError, match="irrigant"):
        config.validate_config()


def test_rate_units() -> None:
    """Check unit identities with conversion constants and configured bounds."""
    kg = pd.Series(Config(TEMPLATE).get("reporting.weight_review_kg"), dtype=float)
    target = "mcg/kg/min"
    units = pd.Series(["mcg/min", "mg/min"])
    normalized = standardize_rate(target, kg / [1, 1000], units, kg)
    assert np.allclose(normalized, 1)
    assert standardize_rate(target, kg, units, kg * 0).isna().all()
    per_min = standardize_rate(
        "units/min", pd.Series([1, 60]), pd.Series(["units/min", "units/hour"]), kg
    )
    assert np.allclose(per_min, 1)
    assert standardize_rate("units/min", kg, units, kg).isna().all()


@pytest.mark.parametrize(
    "options",
    [
        "--medications-budget-gib 2",
        "--extract-medications --labs-budget-gib 2",
        "--extract-labs --medications-budget-gib 2",
        "--build-medications --live",
        "--build-medications --dry-run",
        "--extract-medications --build-vitals",
        "--extract-medications --medications-budget-gib 0",
        "--resume-medications missing.log --live",
    ],
)
def test_medication_options(monkeypatch: pytest.MonkeyPatch, options: str) -> None:
    """Reject unsafe combinations before any cloud access."""
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2


@pytest.fixture(scope="module")
def medications() -> tuple:
    """Check the full real source, its privacy and its hourly join keys."""
    settings = ROOT / "config.yaml"
    if not settings.is_file():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "results_dir", "figures_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    source = MEDICATIONS.path(config)
    if not source.is_file():
        pytest.skip("Pending the private MIMIC-IV medication download.")
    paths = config["paths"]
    last = config.get("experiment.primary_landmark")
    data = paths["data_dir"] / f"medications_{last}h.parquet"
    report = paths["results_dir"] / "medications.json"
    plot = paths["figures_dir"] / "medications.png"
    for path in (source, data, report, plot):
        assert path.stat().st_mode & 0o077 == 0
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    summary = json.loads(report.read_text(encoding="utf-8"))
    windows = load_verified_windows(config).set_index("stay_id")
    hourly = pd.read_parquet(data).set_index(["stay_id", "icu_hour"])
    expected = pd.MultiIndex.from_product([windows.index, range(last + 1)])
    if not hourly.index.equals(expected):
        pytest.fail("Medication keys do not match the cohort schedule.", pytrace=False)
    assert summary["n"] == len(windows)
    assert summary["hourly_rows"] == len(hourly)
    assert summary["derived_build"] == config.expected_derived_build()
    assert summary["active_checkpoints"] == int(hourly.vasopressor_status.sum())
    assert summary["dose_units"] == config.get("features.dose_units")
    source_rows = pd.read_parquet(source)
    assert len(source_rows) == summary["events"]["source_rows"]
    assert tuple(source_rows) == MEDICATIONS.fields
    if set(source_rows.stay_id) != set(windows.index):
        pytest.fail("Unexpected medication stay membership.", pytrace=False)
    admission = source_rows.stay_id.map(windows.observation_start)
    cutoff = admission + last * HOUR
    timely = (
        source_rows.charttime.between(admission, cutoff)
        & source_rows.storetime.le(cutoff)
        & (
            source_rows.endtime.isna()
            | source_rows.endtime.between(source_rows.charttime, cutoff)
        )
    )
    if not timely.fillna(False).all():
        pytest.fail("Source event falls outside observation.", pytrace=False)
    crossing = source_rows.rate.notna() & source_rows.ongoing.eq(True)
    if source_rows.loc[crossing, ["endtime", "amount"]].notna().any().any():
        pytest.fail("Future infusion information retained.", pytrace=False)
    source_rows["start"] = (source_rows.charttime - admission) / HOUR
    source_rows["stored"] = (source_rows.storetime - admission) / HOUR
    source_rows["end"] = (source_rows.endtime - admission) / HOUR
    source_rows["hour"] = np.ceil(
        np.maximum(source_rows.start, source_rows.stored)
    ).astype(int)
    return config, source_rows, hourly, summary


def _check(actual: pd.Series, expected: pd.Series, name: str) -> None:
    if not np.allclose(actual, expected, rtol=1e-9, atol=1e-8, equal_nan=True):
        pytest.fail(f"Hourly {name} differs from the private source.", pytrace=False)


def test_initiation_and_elapsed(medications: tuple) -> None:
    """Use the earliest start visible so far, including late documentation."""
    config, events, hourly, _ = medications
    ids = config.get("features.vasopressor_itemids")
    rows = events.loc[~events.is_output & events.itemid.isin(ids.values())]
    earliest = rows.groupby(["stay_id", "hour"]).start.min().reindex(hourly.index)
    first = earliest.groupby(level=0).cummin().groupby(level=0).ffill()
    _check(hourly.vasopressor_initiated, first.notna(), "initiation")
    elapsed = first.rsub(hourly.index.get_level_values("icu_hour")).fillna(0)
    _check(hourly.time_since_treatment_hours, elapsed, "elapsed time")
    last = config.get("experiment.primary_landmark")
    cohort = pd.read_parquet(
        config["paths"]["data_dir"] / f"cohort_landmark_{last}h.parquet"
    ).set_index("stay_id")
    earliest_record = (
        rows.sort_values(["charttime", "itemid", "storetime"])
        .drop_duplicates("stay_id")
        .set_index("stay_id")
        .reindex(cohort.index)
    )
    for actual, saved in (
        ("charttime", "first_vasopressor_time"),
        ("storetime", "vasopressor_storetime"),
        ("itemid", "first_vasopressor_itemid"),
    ):
        if not earliest_record[actual].eq(cohort[saved]).all():
            pytest.fail("First administration differs from the cohort.", pytrace=False)
    onset = first.xs(last, level=1)
    _check(onset, cohort.time_to_vasopressor_hours.reindex(onset.index), "cohort start")
    _check(
        hourly.vasopressor_status,
        hourly[[f"{n}_active" for n in ids]].max(axis=1),
        "status",
    )


def test_active_coverage(medications: tuple) -> None:
    """Separate short courses from intervals documented after the last active hour."""
    config, events, hourly, report = medications
    ids = config.get("features.vasopressor_itemids").values()
    infusions = events.loc[events.itemid.isin(ids) & events.rate.gt(0)]
    active = hourly.vasopressor_status.groupby(level=0).any()
    inactive = active.index[~active]
    overlap = set()
    for hour in range(config.get("experiment.primary_landmark") + 1):
        running = infusions.start.le(hour) & (
            infusions.end.gt(hour) | infusions.ongoing.eq(True)
        )
        overlap.update(infusions.stay_id[running])
    delayed = int(inactive.isin(overlap).sum())
    assert int(active.sum()) == report["stays_with_active_checkpoint"]
    assert report["stays_without_active_checkpoint"] == {
        "no_infusion_at_whole_hour": len(inactive) - delayed,
        "documentation_delay": delayed,
    }


def test_medication_intervals(medications: tuple) -> None:
    """Check each infusion against original times and every record's availability."""
    config, events, hourly, summary = medications
    drugs = config.get("features.vasopressor_itemids")
    groups = config.get(MEDICATIONS.item_key)
    for name in (*drugs, *groups):
        match = (
            events.itemid.eq(drugs[name])
            if name in drugs
            else events.drug.isin(groups[name])
        )
        rows = events.loc[match & ~events.is_output]
        assert len(rows) == summary["events"][name] > 0
        records = (
            rows.groupby(["stay_id", "hour"]).size().reindex(hourly.index, fill_value=0)
        )
        _check(hourly[f"{name}_recorded"], records.gt(0), name)
        for hour, output in hourly.groupby(level=1, sort=False):
            active = rows.loc[
                rows.rate.gt(0)
                & rows.start.le(hour)
                & rows.stored.le(hour)
                & (rows.end.gt(hour) | rows.ongoing.eq(True))
            ]
            stay = output.index.get_level_values(0)
            _check(output[f"{name}_active"], stay.isin(active.stay_id), name)
            if name not in drugs:
                continue
            target = config.get("features.dose_units")[name]
            rate = active.rate.where(active.rateuom.eq(target))
            if name == "vasopressin":
                rate = rate.mask(
                    active.rateuom.isin(["units/hour", "units/hr"]), active.rate / 60
                )
            else:
                kg = active.weight_kg.where(active.weight_kg.gt(1))
                for unit, factor in (
                    ("mcg/min", 1),
                    ("mg/min", 1000),
                    ("mg/hour", 1000 / 60),
                ):
                    rate = rate.mask(active.rateuom.eq(unit), active.rate * factor / kg)
                rate = rate.mask(active.rateuom.eq("mg/kg/min"), active.rate * 1000)
            sums = rate.groupby(active.stay_id).sum()
            sums.loc[active.loc[rate.isna(), "stay_id"].unique()] = np.nan
            _check(output[f"{name}_rate"], sums.reindex(stay, fill_value=0), name)


def test_recorded_fluid_totals(medications: tuple) -> None:
    """Recompute volumes at admission, interim hours and prediction."""
    config, events, hourly, summary = medications
    ml = events.amount * events.amountuom.map({"ml": 1, "l": 1000})
    rate = events.rate * events.rateuom.map(
        {
            "ml/hour": 1,
            "ml/hr": 1,
            "l/hour": 1000,
            "l/hr": 1000,
            "ml/min": 60,
            "l/min": 60000,
        }
    )
    irrigation = events.is_output & events.itemid.eq(
        config.get("features.irrigant_input_itemid")
    )
    incoming = ~events.is_output | irrigation
    outgoing = events.is_output & ~irrigation
    ml = ml.mask(irrigation, ml.abs())
    assert (
        int((outgoing & ml.isna()).sum())
        <= summary["events"]["unsupported_output_units"]
    )
    _check(
        hourly.fluid_balance_ml,
        hourly.cumulative_input_ml - hourly.cumulative_output_ml,
        "net balance",
    )
    last = config.get("experiment.primary_landmark")
    without_rate = incoming & events.amountuom.isin(["ml", "l"]) & rate.isna()
    assert (
        int(hourly.input_volume_pending.sum()) == summary["pending_input_checkpoints"]
    )
    assert (
        int((~hourly.xs(last, level=1).output_documented).sum())
        == summary["stays_without_output"]
    )
    for hour in range(last + 1):
        known = events.start.le(hour) & events.stored.le(hour)
        published = hourly.xs(hour, level=1)
        completed = events.rate.isna() | events.end.le(hour)
        pending = events.stay_id[known & ~completed & without_rate]
        _check(
            published.input_volume_pending,
            published.index.isin(pending),
            "pending volume",
        )
        infused = rate * (events.end.fillna(hour).clip(upper=hour) - events.start)
        amount = ml.where(completed & ml.gt(0), infused)
        for selector, values, kind in (
            (known & incoming, amount, "input"),
            (known & outgoing, ml, "output"),
        ):
            valid = selector & values.notna()
            grouped = values.loc[valid].groupby(events.stay_id[valid]).sum()
            _check(
                published[f"cumulative_{kind}_ml"],
                grouped.reindex(published.index, fill_value=0),
                kind,
            )
            _check(
                published[f"{kind}_documented"],
                published.index.isin(grouped.index),
                kind,
            )


def test_medication_replay_selection(medications: tuple) -> None:
    """Reject a saved extract when the configured drug selection changes."""
    config = Config(ROOT / "config.yaml")
    config["paths"]["data_dir"] = medications[0].get("paths.data_dir")
    config.get(MEDICATIONS.item_key)["sedative"].remove("propofol")
    with pytest.raises(CohortError, match="Source metadata"):
        next(MEDICATIONS.batches(config))
