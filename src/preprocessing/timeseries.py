"""Merge hourly ICU features into leakage-checked time-series tensors and metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..reporting.figures import plot_time_series
from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .ventilation import SUPPORT
from .windows import hourly_grid, load_verified_windows

KEYS = ["stay_id", "icu_hour"]
FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {
        "subject_id",
        "hadm_id",
        "stay_id",
        "icu_hour",
        "age",
        "gender",
        "first_careunit",
        "admission_type",
        "intime",
        "outtime",
        "landmark_time",
        "suspected_infection_time",
        "antibiotic_time",
        "culture_time",
        "sofa_time",
        "admittime",
        "dischtime",
        "deathtime",
        "dod",
        "last_discharge",
        "hospital_expire_flag",
        "mortality_28day",
        "mortality_source",
        "followup_end",
        "death_coverage_end",
        "icu_los_days",
        "observation_start",
        "observation_end",
        "prediction_time",
        "stability_assessment_time",
        "sofa_assessment_time",
        "mortality_followup_end",
        "first_vasopressor",
        "first_vasopressor_itemid",
        "first_vasopressor_time",
        "vasopressor_storetime",
        "time_to_vasopressor_hours",
        "weight_kg",
        "crystalloid_ml",
        "crystalloid_ml_per_kg",
        "unquantified_fluid_events",
        "adequate_fluid_proxy",
        "fluid_proxy_incomplete",
        "hospital_discharge_conflict",
        "weight_missing",
        "weight_outside_review_range",
        "unquantified_fluid",
        "fluid_proxy_reviewed",
        "sofa_threshold_supported",
        "supported_points",
        "sofa_admission",
        "sofa_first_hour",
        "sofa_landmark",
        "delta_sofa",
        "delta_sofa_from_first_hour",
        "components_admission",
        "components_first_hour",
        "components_landmark",
    }
)


def _load_hourly_table(path: Path, grid: pd.MultiIndex, label: str) -> pd.DataFrame:
    """Load one hourly feature table and require exact alignment with the grid."""
    if not path.is_file():
        raise CohortError(f"Missing required {label} table: {path.name}.")
    frame = pd.read_parquet(path)
    if not set(KEYS).issubset(frame.columns):
        raise CohortError(f"The {label} table is missing stay_id or icu_hour keys.")
    if frame[KEYS].isna().any().any():
        raise CohortError(f"The {label} table contains missing key values.")
    indexed = frame.set_index(KEYS)
    if not indexed.index.is_unique or not indexed.index.equals(grid):
        raise CohortError(
            f"The {label} table keys or ordering differ from the observation schedule."
        )
    if any(
        pd.api.types.is_datetime64_any_dtype(indexed[col]) for col in indexed.columns
    ):
        raise CohortError(
            f"The {label} table contains unexpected timestamp feature columns."
        )
    return indexed


def _verify_feature_names(columns: list[str], label: str) -> None:
    """Reject duplicate columns and forbidden identifiers, outcomes, or audit flags."""
    if len(columns) != len(set(columns)):
        raise CohortError(f"Duplicate columns detected in {label}.")
    forbidden = sorted(set(columns).intersection(FORBIDDEN_FEATURE_COLUMNS))
    if forbidden:
        raise CohortError(
            f"Forbidden non-predictor columns in {label}: {', '.join(forbidden)}."
        )


def _crosscheck_treatment_history(
    medications: pd.DataFrame, path: Path, grid: pd.MultiIndex, landmark: int
) -> dict[str, int]:
    """Compare point-in-time medication history with the first-record-only audit."""
    first_only = _load_hourly_table(path, grid, "treatment history")
    required = ["vasopressor_initiated", "time_since_treatment_hours"]
    if not set(required).issubset(first_only.columns):
        raise CohortError("Treatment history is missing expected timing columns.")
    init_diff = medications["vasopressor_initiated"].ne(
        first_only["vasopressor_initiated"]
    )
    elapsed_diff = (
        (
            medications["time_since_treatment_hours"]
            - first_only["time_since_treatment_hours"]
        )
        .abs()
        .gt(1e-9)
    )
    lm_med = medications.xs(landmark, level="icu_hour")
    lm_first = first_only.xs(landmark, level="icu_hour")
    lm_init_mismatch = int(
        lm_med["vasopressor_initiated"].ne(lm_first["vasopressor_initiated"]).sum()
    )
    lm_elapsed_mismatch = int(
        (lm_med["time_since_treatment_hours"] - lm_first["time_since_treatment_hours"])
        .abs()
        .gt(1e-9)
        .sum()
    )
    med_later_init = int(
        (
            medications["vasopressor_initiated"] < first_only["vasopressor_initiated"]
        ).sum()
    )
    med_shorter_elapsed = int(
        (
            medications["time_since_treatment_hours"]
            < first_only["time_since_treatment_hours"] - 1e-9
        ).sum()
    )
    if lm_init_mismatch or lm_elapsed_mismatch or med_later_init or med_shorter_elapsed:
        raise CohortError(
            "Medication timing regressed relative to the first-record audit."
        )
    stays = grid.get_level_values("stay_id")
    return {
        "initiated_earlier_checkpoints": int(init_diff.sum()),
        "initiated_earlier_stays": int(stays[init_diff].nunique()),
        "elapsed_longer_checkpoints": int(elapsed_diff.sum()),
        "elapsed_longer_stays": int(stays[elapsed_diff].nunique()),
        "landmark_initiated_mismatches": lm_init_mismatch,
        "landmark_elapsed_mismatches": lm_elapsed_mismatch,
        "medication_later_initiation_regressions": med_later_init,
        "medication_shorter_elapsed_regressions": med_shorter_elapsed,
    }


def _check_temporal_invariants(merged: pd.DataFrame, landmark: int) -> dict[str, Any]:
    """Verify monotonic checkpoints, treatment timing bounds, and numeric finiteness."""
    hours = merged.index.get_level_values("icu_hour")
    by_stay = merged.groupby(level="stay_id", sort=False)
    if not by_stay.cumcount().eq(hours).all():
        raise CohortError("Hourly checkpoints are not consecutive from admission.")
    if not hours.min() == 0 or not hours.max() == landmark:
        raise CohortError("Hourly checkpoints do not span [0, landmark].")

    initiated = merged["vasopressor_initiated"]
    status = merged["vasopressor_status"]
    elapsed = merged["time_since_treatment_hours"]
    if not initiated.isin([0, 1]).all() or not status.isin([0, 1]).all():
        raise CohortError("Vasopressor indicators must be binary 0 or 1.")
    if (status > initiated).any():
        raise CohortError("Active vasopressor status precedes documented initiation.")
    if (by_stay["vasopressor_initiated"].diff().dropna() < 0).any():
        raise CohortError("Documented vasopressor initiation decreased over time.")
    if elapsed.isna().any() or (elapsed < 0).any():
        raise CohortError(
            "Elapsed time since treatment contains negative or null data."
        )
    if (elapsed > hours + 1e-9).any():
        raise CohortError("Elapsed time since treatment exceeds current ICU hour.")
    if elapsed.loc[initiated.eq(0)].ne(0).any():
        raise CohortError("Elapsed time is nonzero before documented initiation.")
    if (by_stay["time_since_treatment_hours"].diff().dropna() < -1e-9).any():
        raise CohortError("Elapsed time since treatment decreased over time.")

    if "fio2" not in merged.columns or "ventilator_fio2" not in merged.columns:
        raise CohortError("Laboratory and ventilator FiO2 must both be retained.")
    if merged["fio2"].equals(merged["ventilator_fio2"]):
        raise CohortError(
            "Laboratory FiO2 and ventilator FiO2 are unexpectedly identical."
        )

    sofa_organs = [
        "sofa_respiration",
        "sofa_coagulation",
        "sofa_liver",
        "sofa_cardiovascular",
        "sofa_cns",
        "sofa_renal",
    ]
    if (
        not merged[sofa_organs]
        .count(axis=1)
        .eq(merged["sofa_components_observed"])
        .all()
    ):
        raise CohortError("SOFA component count disagrees with observed organ scores.")
    expected_sofa = merged[sofa_organs].sum(axis=1, min_count=1)
    if not np.array_equal(
        expected_sofa.to_numpy(dtype=float, na_value=np.nan),
        merged["sofa_score"].to_numpy(dtype=float, na_value=np.nan),
        equal_nan=True,
    ):
        raise CohortError("SOFA total disagrees with observed organ components.")

    return {
        "monotonic_consecutive_hours": True,
        "hour_range": [int(hours.min()), int(hours.max())],
        "binary_treatment_indicators": True,
        "status_implies_initiated": True,
        "initiated_monotonic": True,
        "elapsed_bounded_by_icu_hour": True,
        "elapsed_zero_before_initiation": True,
        "elapsed_monotonic": True,
        "distinct_lab_and_ventilator_fio2": True,
        "sofa_totals_consistent": True,
        "datetime_feature_columns": 0,
    }


def _encode_tensor(
    merged: pd.DataFrame,
    feature_groups: dict[str, list[str]],
    windows: pd.DataFrame,
    landmark: int,
) -> tuple[dict[str, Any], list[str], dict[str, list[str]]]:
    """Convert the merged hourly table to a raw float32 [N, T, F] PyTorch tensor."""
    numeric_groups: dict[str, list[str]] = {}
    columns: list[pd.Series] = []
    feature_names: list[str] = []

    for group_name, cols in feature_groups.items():
        group_features: list[str] = []
        for col in cols:
            if col == "ventilation_status":
                values = merged[col]
                if not values.dropna().isin(SUPPORT).all():
                    raise CohortError("Unexpected ventilation_status category.")
                one_hot_sum = pd.Series(0.0, index=merged.index, dtype="float32")
                for category in SUPPORT:
                    name = f"vent_status_{category}"
                    indicator = values.eq(category).astype("float32")
                    columns.append(indicator.rename(name))
                    feature_names.append(name)
                    group_features.append(name)
                    one_hot_sum += indicator
                unknown = values.isna().astype("float32")
                unknown_name = "vent_status_unknown"
                columns.append(unknown.rename(unknown_name))
                feature_names.append(unknown_name)
                group_features.append(unknown_name)
                one_hot_sum += unknown
                if not one_hot_sum.eq(1.0).all():
                    raise CohortError("Ventilation status encoding is not exclusive.")
            else:
                series = merged[col].astype("float64").to_numpy(na_value=np.nan)
                if np.isinf(series).any():
                    raise CohortError(f"Non-finite infinite value found in {col}.")
                columns.append(
                    pd.Series(series.astype("float32"), index=merged.index, name=col)
                )
                feature_names.append(col)
                group_features.append(col)
        numeric_groups[group_name] = group_features

    _verify_feature_names(feature_names, "tensor feature list")
    matrix = np.column_stack([col.to_numpy(dtype=np.float32) for col in columns])
    if np.isinf(matrix).any():
        raise CohortError("Infinite values detected in raw time-series tensor.")

    n_stays = len(windows)
    n_steps = landmark + 1
    n_features = len(feature_names)
    values_array = matrix.reshape(n_stays, n_steps, n_features)
    values_tensor = torch.from_numpy(values_array.copy())
    valid_mask = torch.isfinite(values_tensor)

    payload = {
        "values": values_tensor,
        "valid_mask": valid_mask,
        "stay_ids": torch.tensor(windows["stay_id"].to_numpy(dtype=np.int64)),
        "hours": torch.arange(n_steps, dtype=torch.int64),
        "sequence_lengths": torch.full((n_stays,), n_steps, dtype=torch.int64),
        "feature_names": feature_names,
        "feature_groups": numeric_groups,
        "landmark_hours": int(landmark),
    }
    return payload, feature_names, numeric_groups


def _sequence_metadata(
    merged: pd.DataFrame,
    windows: pd.DataFrame,
    values_tensor: torch.Tensor,
    vital_missing_cols: list[str],
    lab_missing_cols: list[str],
    landmark: int,
) -> pd.DataFrame:
    """Build per-stay sequence length and observation-window metadata."""
    by_stay = merged.groupby(level="stay_id", sort=False)
    hours = merged.index.get_level_values("icu_hour")

    vital_obs = merged[vital_missing_cols].eq(0).any(axis=1)
    lab_obs = merged[lab_missing_cols].eq(0).any(axis=1)
    sofa_obs = merged["sofa_score"].notna()
    initiated_mask = merged["vasopressor_initiated"].eq(1)
    first_visible = (
        pd.Series(hours, index=merged.index)
        .where(initiated_mask)
        .groupby(level="stay_id", sort=False)
        .min()
    )
    if first_visible.isna().any():
        raise CohortError(
            "Every selected stay must show vasopressor initiation by landmark."
        )

    expected_hours = list(range(landmark + 1))
    complete_grid = by_stay.apply(
        lambda grp: grp.index.get_level_values("icu_hour").tolist() == expected_hours
    )
    unfilled_cells = (~torch.isfinite(values_tensor)).sum(dim=(1, 2)).numpy()

    stay_ids = windows["stay_id"].to_numpy(dtype=np.int64)
    return pd.DataFrame(
        {
            "stay_id": stay_ids,
            "sequence_length": np.full(len(stay_ids), landmark + 1, dtype=np.int16),
            "first_hour": np.zeros(len(stay_ids), dtype=np.int8),
            "last_hour": np.full(len(stay_ids), landmark, dtype=np.int8),
            "observed_vitals_hours": vital_obs.groupby(level="stay_id", sort=False)
            .sum()
            .astype("int8")
            .to_numpy(),
            "observed_labs_hours": lab_obs.groupby(level="stay_id", sort=False)
            .sum()
            .astype("int8")
            .to_numpy(),
            "sofa_scored_hours": sofa_obs.groupby(level="stay_id", sort=False)
            .sum()
            .astype("int8")
            .to_numpy(),
            "first_visible_vasopressor_hour": first_visible.astype("int8").to_numpy(),
            "unfilled_value_cells": unfilled_cells.astype("int16"),
            "complete_grid": complete_grid.astype(bool).to_numpy(),
        }
    )


def build_timeseries(
    config: Config, windows: pd.DataFrame | None = None
) -> dict[str, Any]:
    """Merge all verified hourly feature tables into a unified time-series dataset.

    Args:
        config: Validated configuration with release metadata, paths, and landmark.
        windows: Optional pre-verified observation window bounds.

    Returns:
        Aggregate report covering shapes, cross-checks, missingness, and invariants.
    """
    if windows is None:
        windows = load_verified_windows(config)
    landmark = config.get("experiment.primary_landmark")
    data_dir = Path(config.get("paths.data_dir"))
    results_dir = Path(config.get("paths.results_dir"))
    figures_dir = Path(config.get("paths.figures_dir"))
    compression = config.get("storage.parquet_compression")

    if not windows["stay_id"].is_unique:
        raise CohortError("Observation windows contain duplicate stays.")
    span_hours = (
        windows["prediction_time"] - windows["observation_start"]
    ) / pd.Timedelta(hours=1)
    if not span_hours.eq(landmark).all():
        raise CohortError(
            "Observation window span differs from the configured landmark."
        )

    grid = hourly_grid(windows, landmark)
    specs = [
        ("vitals", data_dir / f"vital_signs_{landmark}h.parquet", "vital signs"),
        ("labs", data_dir / f"lab_values_{landmark}h.parquet", "laboratory values"),
        ("medications", data_dir / f"medications_{landmark}h.parquet", "medications"),
        (
            "sofa_ventilation",
            data_dir / f"sofa_ventilation_{landmark}h.parquet",
            "SOFA and ventilation",
        ),
    ]

    tables: dict[str, pd.DataFrame] = {}
    source_rows: dict[str, int] = {}
    source_cols: dict[str, int] = {}
    for key, path, label in specs:
        frame = _load_hourly_table(path, grid, label)
        _verify_feature_names(list(frame.columns), label)
        tables[key] = frame
        source_rows[key] = len(frame)
        source_cols[key] = len(frame.columns)

    all_cols = [col for frame in tables.values() for col in frame.columns]
    _verify_feature_names(all_cols, "merged time-series")

    tx_check = _crosscheck_treatment_history(
        tables["medications"],
        data_dir / f"treatment_history_{landmark}h.parquet",
        grid,
        landmark,
    )

    merged = pd.concat(list(tables.values()), axis=1)
    temporal_checks = _check_temporal_invariants(merged, landmark)

    sofa_cols = [c for c in tables["sofa_ventilation"].columns if c.startswith("sofa_")]
    vent_cols = [
        c for c in tables["sofa_ventilation"].columns if not c.startswith("sofa_")
    ]
    table_groups = {
        "vitals": list(tables["vitals"].columns),
        "labs": list(tables["labs"].columns),
        "medications": list(tables["medications"].columns),
        "sofa": sofa_cols,
        "ventilation": vent_cols,
    }

    tensor_payload, feature_names, numeric_groups = _encode_tensor(
        merged, table_groups, windows, landmark
    )
    vital_missing_cols = [c for c in table_groups["vitals"] if c.endswith("_missing")]
    lab_missing_cols = [c for c in table_groups["labs"] if c.endswith("_missing")]
    metadata = _sequence_metadata(
        merged,
        windows,
        tensor_payload["values"],
        vital_missing_cols,
        lab_missing_cols,
        landmark,
    )
    if not metadata["complete_grid"].all():
        raise CohortError("One or more stays have incomplete hourly sequences.")

    lengths = metadata["sequence_length"]
    values_tensor = tensor_payload["values"]
    valid_mask = tensor_payload["valid_mask"]
    total_cells = int(values_tensor.shape[0] * values_tensor.shape[1])
    missingness: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(feature_names):
        missing_count = int((~valid_mask[:, :, idx]).sum().item())
        missingness[name] = {
            "missing": missing_count,
            "pct": round(100.0 * missing_count / total_cells, 2),
        }

    report: dict[str, Any] = {
        "n": len(windows),
        "landmark_hours": landmark,
        "checkpoints_per_stay": landmark + 1,
        "hourly_rows": len(merged),
        "merged_columns": len(merged.columns) + len(KEYS),
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "source_table_rows": source_rows,
        "source_table_feature_columns": source_cols,
        "tensor_shape": list(values_tensor.shape),
        "tensor_dtype": str(values_tensor.dtype),
        "feature_names": feature_names,
        "feature_groups": numeric_groups,
        "excluded_metadata_columns_checked": sorted(FORBIDDEN_FEATURE_COLUMNS),
        "sequence_lengths": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "unique": sorted(int(v) for v in lengths.unique()),
            "all_complete": bool(metadata["complete_grid"].all()),
        },
        "treatment_history_crosscheck": tx_check,
        "temporal_checks": temporal_checks,
        "missingness_by_feature": missingness,
    }

    series_path = data_dir / f"time_series_{landmark}h.parquet"
    meta_path = data_dir / f"sequence_metadata_{landmark}h.parquet"
    tensor_path = data_dir / f"time_series_tensor_{landmark}h.pt"
    report_path = results_dir / "time_series.json"
    figure_path = figures_dir / "time_series_overview.png"

    with (
        private_output(series_path) as series_out,
        private_output(meta_path) as meta_out,
        private_output(tensor_path) as tensor_out,
        private_output(report_path) as stats_out,
        private_output(figure_path) as plot_out,
    ):
        merged.reset_index().to_parquet(
            series_out, index=False, compression=compression
        )
        metadata.to_parquet(meta_out, index=False, compression=compression)
        torch.save(tensor_payload, tensor_out)
        plot_time_series(merged, landmark, plot_out)
        stats_out.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report
