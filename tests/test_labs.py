"""Laboratory query, unit arithmetic and independent private extract checks."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.extract_cohort import _query_parameters, main
from src.preprocessing.lab_source import LABS, lab_query
from src.preprocessing.labs import LAB_UNITS, standardize_lab
from src.preprocessing.windows import load_verified_windows
from src.utils.config import LAB_TESTS, Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


def test_lab_sql_and_mapping() -> None:
    """Check the reviewed lab IDs, single parameter bindings and timing conditions."""
    config = Config(TEMPLATE)
    ids = config.get("features.lab_itemids")
    assert ids == {
        "lactate": 50813,
        "creatinine": 50912,
        "wbc": 51301,
        "platelet": 51265,
        "bilirubin": 50885,
        "ph": 50820,
        "pao2": 50821,
        "fio2": 50816,
        "specimen": 52033,
    }
    directory = ROOT / config.get("paths.sql_dir")
    parameters = _query_parameters(config)

    def template(name: str) -> tuple:
        path = directory / "cohort" / f"{name}.sql"
        return path.read_text(encoding="utf-8"), parameters[name]

    body = (directory / "features" / "labs.sql").read_text(encoding="utf-8")
    sql, params = lab_query(
        config, template("candidates"), template("treatments"), body
    )
    named = {p.name: p for p in params}
    assert len(named) == len(params)
    assert set(named) == set(re.findall(r"@(\w+)", sql))
    assert set(named["lab_ids"].values) == set(ids.values())
    assert named["specimen_itemid"].value == ids["specimen"]
    assert set(re.findall(r"\{([a-z]+\.\w+)\}", sql)) <= set(
        config.access_check_tables()
    )
    assert "LEFT JOIN {hosp.labevents}" in body
    assert "l.subject_id = i.subject_id" in body
    assert "l.hadm_id = i.hadm_id" in body
    assert "l.charttime BETWEEN i.intime AND i.landmark_time" in body
    assert "l.storetime <= i.landmark_time" in body
    assert "l.itemid IN UNNEST(@lab_ids)" in body
    assert "l.specimen_id" in body and "AS is_arterial" in body


def test_lab_config_guards() -> None:
    """Reject ambiguous IDs, unsafe fill durations and incorrectly scaled bounds."""
    config = Config(TEMPLATE)
    ids = config.get(LABS.item_key)
    ids["specimen"] = ids["pao2"]
    with pytest.raises(ValueError, match="lab and specimen"):
        config.validate_config()
    config = Config(TEMPLATE)
    for limit in (-1, True, 0.5, 25):
        config.get("preprocessing.imputation_limits")["labs_max_hours"] = limit
        with pytest.raises(ValueError, match="lab fill"):
            config.validate_config()
    config.get("preprocessing.imputation_limits")["labs_max_hours"] = 24
    config.get("preprocessing.clinical_ranges")["fio2"] = [21, 100]
    with pytest.raises(ValueError, match="fraction"):
        config.validate_config()


@pytest.mark.parametrize(
    "name,unit,factor",
    [
        ("lactate", "mg/dL", 1 / 0.111),
        ("creatinine", "µmol/L", 88.4),
        ("bilirubin", "μmol/L", 17.1),
        ("wbc", "cells/µL", 1000),
        ("platelet", "10⁹/L", 1),
        ("ph", None, 1),
        ("pao2", "kPa", 0.133322),
        ("pao2", "mm Hg", 1),
        ("fio2", "%", 100),
        ("fio2", "%", 1),
        ("fio2", None, 1),
    ],
)
def test_unit_arithmetic_at_configured_bounds(
    name: str, unit: str | None, factor: float
) -> None:
    """Check conversion constants directly on configuration limits."""
    bounds = pd.Series(Config(TEMPLATE).get(f"preprocessing.clinical_ranges.{name}"))
    result = standardize_lab(name, bounds * factor, pd.Series([unit] * len(bounds)))
    np.testing.assert_allclose(result, bounds)
    assert result.between(*bounds).all()
    assert (
        standardize_lab(name, bounds, pd.Series(["L/min"] * len(bounds))).isna().all()
    )


@pytest.mark.parametrize(
    "options",
    [
        "--labs-budget-gib 1",
        "--extract-labs --vitals-budget-gib 16",
        "--extract-labs --audit-budget-gib 25",
        "--build-labs --live",
        "--build-labs --dry-run",
        "--extract-labs --build-vitals",
        "--extract-labs --labs-budget-gib 0",
        "--extract-labs --labs-budget-gib -1",
        "--resume-labs missing.log --labs-budget-gib 2",
    ],
)
def test_lab_option_guards(monkeypatch: pytest.MonkeyPatch, options: str) -> None:
    """Reject conflicting modes and budgets before contacting BigQuery."""
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2


def _check_source_units(name: str, rows: pd.DataFrame, values: pd.Series) -> None:
    # Verify the units present in the real extract independently of the converter.
    native = {
        "lactate": "mmol/l",
        "creatinine": "mg/dl",
        "wbc": "k/ul",
        "platelet": "k/ul",
        "bilirubin": "mg/dl",
        "ph": "units",
        "pao2": "mmhg",
        "fio2": "%",
    }
    units = rows.valueuom.str.lower().str.replace(r"\s+", "", regex=True)
    selected = units.eq(native[name]) & rows.valuenum.notna()
    expected = rows.loc[selected, "valuenum"]
    if name == "fio2":
        fractions = expected.where(expected.gt(0.2) & expected.le(1))
        percents = expected.where(expected.gt(20) & expected.le(100))
        expected = fractions.fillna(percents / 100)
    if not np.allclose(values.loc[selected], expected, equal_nan=True):
        pytest.fail("Unexpected conversion of a native lab unit.", pytrace=False)


@pytest.fixture(scope="module")
def saved_labs() -> tuple:
    """Read the real download and compute availability from its original timestamps."""
    settings = ROOT / "config.yaml"
    if not settings.is_file():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "results_dir", "figures_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    source = LABS.path(config)
    if not source.exists():
        pytest.skip("Pending the private MIMIC-IV laboratory download.")
    hour = config.get("experiment.primary_landmark")
    paths = config["paths"]
    data = paths["data_dir"] / f"lab_values_{hour}h.parquet"
    report = paths["results_dir"] / "lab_values.json"
    figure = paths["figures_dir"] / "lab_values.png"
    for path in (source, data, report, figure):
        assert path.stat().st_mode & 0o077 == 0
    assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    windows = load_verified_windows(config).set_index("stay_id")
    hourly = pd.read_parquet(data).set_index(["stay_id", "icu_hour"])
    expected = pd.MultiIndex.from_product([windows.index, range(hour + 1)])
    if not hourly.index.equals(expected):
        pytest.fail("Hourly lab keys differ from the verified schedule.", pytrace=False)
    assert set(hourly) == {*LAB_UNITS, *(f"{name}_missing" for name in LAB_UNITS)}
    summary = json.loads(report.read_text(encoding="utf-8"))
    assert summary["n"] == len(windows)
    assert summary["hourly_rows"] == len(hourly)
    assert summary["derived_build"] == config.expected_derived_build()
    assert summary["itemids"] == config.get(LABS.item_key)
    frame = pd.read_parquet(source)
    markers = frame.loc[frame.itemid.isna(), "stay_id"]
    events = frame.loc[frame.itemid.notna()].copy()
    if set(frame.stay_id) != set(windows.index) or set(markers) & set(events.stay_id):
        pytest.fail("Unexpected lab stay membership.", pytrace=False)
    assert len(markers) == markers.nunique() == summary["stays_without_events"]
    gaps = hourly.loc[hourly.index.isin(markers, level="stay_id")]
    assert len(gaps) == len(markers) * (hour + 1)
    missing = [f"{name}_missing" for name in LAB_UNITS]
    if gaps[list(LAB_UNITS)].notna().any().any() or not gaps[missing].eq(1).all().all():
        pytest.fail("A stay without lab events acquired a value.", pytrace=False)
    start = events.stay_id.map(windows.observation_start)
    cutoff = events.stay_id.map(windows.prediction_time)
    timely = events.charttime.between(start, cutoff) & events.storetime.le(cutoff)
    if not timely.fillna(False).all():
        pytest.fail("Missing or late lab timestamps.", pytrace=False)
    visible = events[["charttime", "storetime"]].max(axis=1)
    events["hour"] = np.ceil((visible - start) / pd.Timedelta(hours=1)).astype(int)
    groups = {
        name: events.loc[events.itemid.eq(item)].copy()
        for name, item in config.get(LABS.item_key).items()
    }
    assert sum(map(len, groups.values())) == len(events)
    labels = groups.pop("specimen")
    assert len(labels) == summary["specimen_annotations"]
    arterial = (
        labels.loc[labels.is_arterial.eq(True)]
        .groupby(["stay_id", "specimen_id"])
        .hour.min()
    )
    for name, rows in groups.items():
        values = standardize_lab(name, rows.valuenum, rows.valueuom)
        _check_source_units(name, rows, values)
        valid = values.between(*config.get(f"preprocessing.clinical_ranges.{name}"))
        counts = summary["labs"][name]
        assert counts["measurements"] == len(rows)
        assert counts["missing_numeric"] == int(rows.valuenum.isna().sum())
        assert counts["unusable_value_or_unit"] == int(
            (rows.valuenum.notna() & values.isna()).sum()
        )
        assert counts["outside_range"] == int((values.notna() & ~valid).sum())
        rows["result"] = values.where(valid)
        rows = rows.dropna(subset=["result"])
        if name == "pao2":
            rows = rows.merge(
                arterial.rename("confirmed"), on=["stay_id", "specimen_id"]
            )
            rows["hour"] = rows[["hour", "confirmed"]].max(axis=1)
            assert counts["without_arterial_confirmation"] == int(valid.sum()) - len(
                rows
            )
        groups[name] = rows
    return config, hourly, summary, groups


def _verify_hours(saved: tuple, name: str, records: pd.DataFrame) -> None:
    config, hourly, summary, _ = saved
    observed = (
        records.groupby(["stay_id", "hour"]).result.median().reindex(hourly.index)
    )
    counts = summary["labs"][name]
    assert counts["valid_readings"] == len(records)
    assert counts["observed"] == int(observed.count())
    assert counts["checkpoints_with_multiple_readings"] == int(
        records.groupby(["stay_id", "hour"]).size().gt(1).sum()
    )
    if not hourly[f"{name}_missing"].eq(observed.isna().astype("int8")).all():
        pytest.fail("Incorrect lab missingness.", pytrace=False)
    expected = observed.copy()
    for gap in range(
        1, config.get("preprocessing.imputation_limits.labs_max_hours") + 1
    ):
        expected = expected.fillna(observed.groupby(level="stay_id").shift(gap))
    if not np.allclose(hourly[name], expected, equal_nan=True, rtol=1e-10, atol=1e-10):
        pytest.fail("Incorrect lab median, availability or carry.", pytrace=False)
    assert counts["forward_filled"] == int(expected.count() - observed.count())
    assert counts["unfilled"] == int(expected.isna().sum())


@pytest.mark.parametrize("name", LAB_TESTS)
def test_real_lab_hours(saved_labs: tuple, name: str) -> None:
    """Check all medians and fills against the private source by lab concept."""
    _verify_hours(saved_labs, name, saved_labs[3][name])


def test_real_paired_ratios(saved_labs: tuple) -> None:
    """Reconstruct each first available arterial pair without using filled results."""
    groups = saved_labs[3]
    keys = ["stay_id", "specimen_id"]
    gases = pd.concat(
        [groups["pao2"], groups["fio2"]],
        keys=["pressure", "fraction"],
        names=["analyte"],
    )
    gases = gases.reset_index(level="analyte")
    first = gases.groupby([*keys, "analyte"]).hour.min().unstack().dropna()
    if first.empty:
        pytest.fail("No complete arterial oxygen pairs to verify.", pytrace=False)
    gases = gases.join(first.max(axis=1).rename("paired_hour"), on=keys)
    available = gases.loc[gases.hour.le(gases.paired_hour)]
    pairs = available.pivot_table(
        index=[*keys, "paired_hour"],
        columns="analyte",
        values="result",
        aggfunc="median",
    ).reset_index()
    pairs["result"] = pairs.pressure / pairs.fraction
    _verify_hours(
        saved_labs, "pao2_fio2", pairs.rename(columns={"paired_hour": "hour"})
    )
