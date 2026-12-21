"""Verify unified hourly time-series merging, ordering, and leakage safeguards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.preprocessing.cohort import CohortError
from src.preprocessing.extract_cohort import main
from src.preprocessing.timeseries import (
    FORBIDDEN_FEATURE_COLUMNS,
    KEYS,
    _verify_feature_names,
)
from src.preprocessing.ventilation import SUPPORT
from src.preprocessing.windows import hourly_grid, load_verified_windows
from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


@pytest.mark.parametrize(
    "options",
    [
        "--build-timeseries --live",
        "--build-timeseries --dry-run",
        "--build-timeseries --build-windows",
        "--build-timeseries --extract-sofa",
    ],
)
def test_timeseries_cli_rejects_conflicting_flags(
    monkeypatch: pytest.MonkeyPatch, options: str
) -> None:
    """Ensure local time-series assembly rejects cloud and conflicting flags."""
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "column",
    [
        "subject_id",
        "hadm_id",
        "mortality_28day",
        "dischtime",
        "icu_los_days",
        "sofa_threshold_supported",
        "time_to_vasopressor_hours",
        "sofa_landmark",
        "delta_sofa",
    ],
)
def test_forbidden_feature_guard_rejects_non_predictors(column: str) -> None:
    """Confirm identifiers, outcomes, audit flags, and future fields are blocked."""
    with pytest.raises(CohortError, match="Forbidden"):
        _verify_feature_names(["heart_rate", column], "unit guard")


def test_duplicate_feature_guard() -> None:
    """Confirm duplicate column names cannot enter the merged feature matrix."""
    with pytest.raises(CohortError, match="Duplicate"):
        _verify_feature_names(["heart_rate", "heart_rate"], "unit guard")


@pytest.fixture(scope="module")
def saved_timeseries() -> tuple:
    """Load private unified time-series artifacts built from the real extracts."""
    settings = ROOT / "config.yaml"
    if not settings.exists():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "figures_dir", "results_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    h = config.get("experiment.primary_landmark")
    data_dir = config["paths"]["data_dir"]
    series_path = data_dir / f"time_series_{h}h.parquet"
    meta_path = data_dir / f"sequence_metadata_{h}h.parquet"
    tensor_path = data_dir / f"time_series_tensor_{h}h.pt"
    report_path = config["paths"]["results_dir"] / "time_series.json"
    figure_path = config["paths"]["figures_dir"] / "time_series_overview.png"
    required = (series_path, meta_path, tensor_path, report_path, figure_path)
    if not all(p.is_file() for p in required):
        pytest.skip("Pending local unified time-series build.")
    for path in required:
        assert path.stat().st_mode & 0o077 == 0
    assert figure_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    windows = load_verified_windows(config)
    series = pd.read_parquet(series_path).set_index(KEYS)
    meta = pd.read_parquet(meta_path).set_index("stay_id")
    tensor = torch.load(tensor_path, weights_only=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return config, windows, series, meta, tensor, report


def _same_array(left: np.ndarray, right: np.ndarray, label: str) -> None:
    if not np.array_equal(left, right, equal_nan=True):
        pytest.fail(f"Mismatch in {label}.", pytrace=False)


def test_grid_and_sequence_metadata(saved_timeseries: tuple) -> None:
    """Confirm exact stay alignment, consecutive hours, and uniform sequence lengths."""
    config, windows, series, meta, tensor, report = saved_timeseries
    h = config.get("experiment.primary_landmark")
    grid = hourly_grid(windows, h)
    assert series.index.equals(grid)
    assert meta.index.equals(pd.Index(windows["stay_id"]))
    assert report["n"] == len(windows)
    assert report["hourly_rows"] == len(series)
    assert report["derived_build"] == config.expected_derived_build()
    assert (meta["sequence_length"] == h + 1).all()
    assert (meta["first_hour"] == 0).all()
    assert (meta["last_hour"] == h).all()
    assert meta["complete_grid"].all()
    assert report["sequence_lengths"] == {
        "min": h + 1,
        "max": h + 1,
        "unique": [h + 1],
        "all_complete": True,
    }
    assert torch.equal(tensor["hours"], torch.arange(h + 1, dtype=torch.int64))
    assert torch.equal(
        tensor["stay_ids"], torch.tensor(windows["stay_id"].to_numpy(dtype=np.int64))
    )
    assert torch.equal(
        tensor["sequence_lengths"],
        torch.full((len(windows),), h + 1, dtype=torch.int64),
    )


def test_no_leakage_columns_or_future_timestamps(saved_timeseries: tuple) -> None:
    """Exclude identifiers, outcomes, audit flags, and datetime columns."""
    _, _, series, _, tensor, report = saved_timeseries
    cols = set(series.columns)
    names = set(tensor["feature_names"])
    assert cols.isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    assert names.isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    assert not any(
        pd.api.types.is_datetime64_any_dtype(series[col]) for col in series.columns
    )
    assert "fio2" in names and "ventilator_fio2" in names
    assert not series["fio2"].equals(series["ventilator_fio2"])
    assert report["temporal_checks"]["datetime_feature_columns"] == 0


def test_source_tables_preserved_and_treatment_crosschecked(
    saved_timeseries: tuple,
) -> None:
    """Confirm every upstream column matches verbatim and medication timing leads."""
    config, _, series, _, _, report = saved_timeseries
    h = config.get("experiment.primary_landmark")
    data_dir = config["paths"]["data_dir"]
    for table_name in (
        f"vital_signs_{h}h.parquet",
        f"lab_values_{h}h.parquet",
        f"medications_{h}h.parquet",
        f"sofa_ventilation_{h}h.parquet",
    ):
        src = pd.read_parquet(data_dir / table_name).set_index(KEYS)
        assert src.index.equals(series.index)
        for col in src.columns:
            assert col in series.columns
            if src[col].dtype == object or str(src[col].dtype) == "string":
                assert src[col].equals(series[col]), f"Mismatch in {table_name}:{col}."
            else:
                _same_array(
                    src[col].to_numpy(dtype=float, na_value=np.nan),
                    series[col].to_numpy(dtype=float, na_value=np.nan),
                    f"{table_name}:{col}",
                )

    first_only = pd.read_parquet(
        data_dir / f"treatment_history_{h}h.parquet"
    ).set_index(KEYS)
    assert (
        series["vasopressor_initiated"] >= first_only["vasopressor_initiated"]
    ).all()
    assert (
        series["time_since_treatment_hours"]
        >= first_only["time_since_treatment_hours"] - 1e-9
    ).all()
    lm_series = series.xs(h, level="icu_hour")
    lm_first = first_only.xs(h, level="icu_hour")
    assert lm_series["vasopressor_initiated"].equals(lm_first["vasopressor_initiated"])
    assert np.allclose(
        lm_series["time_since_treatment_hours"],
        lm_first["time_since_treatment_hours"],
        atol=1e-9,
    )
    assert report["treatment_history_crosscheck"]["landmark_initiated_mismatches"] == 0
    assert report["treatment_history_crosscheck"]["landmark_elapsed_mismatches"] == 0


def test_tensor_values_masks_and_temporal_invariants(saved_timeseries: tuple) -> None:
    """Confirm tensor alignment, finiteness, ventilation one-hot, and elapsed bounds."""
    config, windows, series, meta, tensor, report = saved_timeseries
    h = config.get("experiment.primary_landmark")
    values = tensor["values"]
    mask = tensor["valid_mask"]
    names = tensor["feature_names"]
    assert (
        list(values.shape)
        == report["tensor_shape"]
        == [len(windows), h + 1, len(names)]
    )
    assert values.dtype == torch.float32
    assert mask.dtype == torch.bool
    assert torch.equal(mask, torch.isfinite(values))
    assert not torch.isinf(values).any()

    idx = {name: i for i, name in enumerate(names)}
    flat = values.reshape(-1, len(names)).numpy()
    for col in (
        "map",
        "heart_rate",
        "lactate",
        "sofa_score",
        "ventilator_fio2",
        "peep",
    ):
        expected = series[col].to_numpy(dtype=np.float32, na_value=np.nan)
        _same_array(flat[:, idx[col]], expected, f"tensor:{col}")

    vent_cols = [f"vent_status_{cat}" for cat in (*SUPPORT, "unknown")]
    vent_sum = sum(flat[:, idx[c]] for c in vent_cols)
    assert np.allclose(vent_sum, 1.0)
    assert np.array_equal(
        series["ventilation_status"].isna().to_numpy(dtype=np.float32),
        flat[:, idx["vent_status_unknown"]],
    )

    hours = series.index.get_level_values("icu_hour").to_numpy()
    initiated = flat[:, idx["vasopressor_initiated"]]
    status = flat[:, idx["vasopressor_status"]]
    elapsed = flat[:, idx["time_since_treatment_hours"]]
    assert np.all((initiated == 0.0) | (initiated == 1.0))
    assert np.all((status == 0.0) | (status == 1.0))
    assert np.all(status <= initiated)
    assert np.all(elapsed >= 0.0)
    assert np.all(elapsed <= hours + 1e-5)
    assert np.all(elapsed[initiated == 0.0] == 0.0)

    unfilled = (~mask).sum(dim=(1, 2)).numpy()
    assert np.array_equal(unfilled, meta["unfilled_value_cells"].to_numpy())
