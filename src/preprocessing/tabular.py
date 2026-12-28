"""Shared aggregated 0-24h tabular features for baseline mortality models."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..utils import Config
from .cohort import CohortError
from .review_cohort import load_verified_cohort
from .timeseries import FORBIDDEN_FEATURE_COLUMNS

TABULAR_VITALS = (
    "heart_rate",
    "map",
    "sbp",
    "dbp",
    "spo2",
    "temperature",
    "resp_rate",
)
TABULAR_LABS = (
    "lactate",
    "creatinine",
    "wbc",
    "platelet",
    "bilirubin",
    "ph",
    "pao2",
    "fio2",
    "pao2_fio2",
)
TABULAR_STATS = ("mean", "min", "max", "std")
TABULAR_BINARY_FEATURES = (
    "gender_male",
    "sofa_first_hour_missing",
    "vasopressor_status_24h",
)
# Valid static/landmark features allowed only for 24h tabular models (never sequences).
ALLOWED_TABULAR_LANDMARK_COLUMNS = frozenset(
    {
        "age",
        "sofa_first_hour",
        "sofa_landmark",
        "delta_sofa_from_first_hour",
        "time_to_vasopressor_hours",
    }
)
TABULAR_FORBIDDEN_COLUMNS = FORBIDDEN_FEATURE_COLUMNS - ALLOWED_TABULAR_LANDMARK_COLUMNS


def _aggregate_observed(
    values: np.ndarray,
    missing_flags: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute mean, min, max, and std over newly observed checkpoints only."""
    observed = np.where((missing_flags == 0.0) & np.isfinite(values), values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "mean": np.nanmean(observed, axis=1),
            "min": np.nanmin(observed, axis=1),
            "max": np.nanmax(observed, axis=1),
            "std": np.nanstd(observed, axis=1, ddof=0),
        }


def build_tabular_frame(
    raw_values: np.ndarray,
    feature_names: list[str],
    cohort_rows: pd.DataFrame,
    endpoint_rows: pd.DataFrame,
    landmark: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Build raw aggregated tabular features without imputation or scaling.

    Args:
        raw_values: Raw [N, T, F] array from the unified time-series tensor.
        feature_names: Ordered feature names matching the last axis of raw_values.
        cohort_rows: Cohort rows aligned to raw_values axis 0.
        endpoint_rows: SOFA endpoint rows aligned to raw_values axis 0.
        landmark: Prediction hour closing the observation window.

    Returns:
        Raw tabular feature DataFrame (with NaN for unobserved summaries) and
        the list of binary feature names kept unscaled.
    """
    idx = {name: i for i, name in enumerate(feature_names)}
    columns: dict[str, np.ndarray] = {}
    for name in (*TABULAR_VITALS, *TABULAR_LABS):
        missing_col = f"{name}_missing"
        if name not in idx or missing_col not in idx:
            raise CohortError(f"Missing {name} or {missing_col} in raw tensor.")
        stats = _aggregate_observed(
            raw_values[:, :, idx[name]].astype(np.float64),
            raw_values[:, :, idx[missing_col]],
        )
        for stat_name in TABULAR_STATS:
            columns[f"{name}_{stat_name}"] = stats[stat_name]

    gender_upper = cohort_rows["gender"].astype(str).str.strip().str.upper()
    if not gender_upper.isin(("M", "F")).all():
        raise CohortError("Unexpected gender coding in cohort table.")
    sofa_landmark = endpoint_rows["sofa_landmark"].to_numpy(dtype=np.float64)
    if np.isnan(sofa_landmark).any():
        raise CohortError("Landmark SOFA contains unexpected missing values.")
    sofa_first = endpoint_rows["sofa_first_hour"].to_numpy(dtype=np.float64)
    delta_first = endpoint_rows["delta_sofa_from_first_hour"].to_numpy(dtype=np.float64)
    pressor_time = np.minimum(
        cohort_rows["time_to_vasopressor_hours"].to_numpy(dtype=np.float64),
        float(landmark),
    )
    pressor_status_24h = raw_values[:, landmark, idx["vasopressor_status"]].astype(
        np.float64
    )
    if not np.isin(pressor_status_24h, (0.0, 1.0)).all():
        raise CohortError("vasopressor_status at landmark must be binary 0 or 1.")

    columns["age"] = cohort_rows["age"].to_numpy(dtype=np.float64)
    columns["gender_male"] = gender_upper.eq("M").to_numpy(dtype=np.float64)
    columns["sofa_first_hour"] = sofa_first
    columns["sofa_first_hour_missing"] = np.isnan(sofa_first).astype(np.float64)
    columns["sofa_landmark"] = sofa_landmark
    columns["delta_sofa_from_first_hour"] = delta_first
    columns["time_to_vasopressor_hours"] = pressor_time
    columns["vasopressor_status_24h"] = pressor_status_24h

    frame = pd.DataFrame(columns, index=cohort_rows["stay_id"].to_numpy(dtype=np.int64))
    forbidden = sorted(set(frame.columns).intersection(TABULAR_FORBIDDEN_COLUMNS))
    if forbidden:
        names = ", ".join(forbidden)
        raise CohortError(
            f"Forbidden non-predictor column in tabular features: {names}."
        )
    return frame, list(TABULAR_BINARY_FEATURES)


def fit_tabular_preprocessor(
    X_train: pd.DataFrame,
    binary_features: list[str],
) -> dict[str, Any]:
    """Fit median imputers and z-score scalers strictly on training tabular rows."""
    if X_train.empty:
        raise CohortError("Training tabular matrix is empty.")
    feature_names = list(X_train.columns)
    bin_set = set(binary_features)
    continuous = [name for name in feature_names if name not in bin_set]

    for name in binary_features:
        vals = X_train[name].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all() or not np.isin(vals, (0.0, 1.0)).all():
            raise CohortError(f"Binary tabular feature {name} contains invalid values.")

    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    observed_counts: dict[str, int] = {}
    zero_std_features: list[str] = []

    for name in continuous:
        vals = X_train[name].to_numpy(dtype=np.float64)
        if np.isinf(vals).any():
            raise CohortError(f"Infinite value in training tabular feature {name}.")
        obs = np.isfinite(vals)
        if not obs.any():
            raise CohortError(f"Training tabular feature {name} is entirely missing.")
        observed = vals[obs]
        medians[name] = float(np.median(observed))
        means[name] = float(np.mean(observed))
        raw_std = float(np.std(observed, ddof=0))
        if raw_std == 0.0:
            zero_std_features.append(name)
            stds[name] = 1.0
        else:
            stds[name] = raw_std
        observed_counts[name] = int(obs.sum())

    return {
        "feature_names": feature_names,
        "continuous_features": continuous,
        "binary_features": list(binary_features),
        "medians": medians,
        "means": means,
        "stds": stds,
        "zero_std_features": zero_std_features,
        "train_observed_counts": observed_counts,
        "train_n": int(len(X_train)),
        "aggregation_scope": "newly_observed_only_raw_0_to_landmark",
    }


def transform_tabular(
    X: pd.DataFrame,
    preprocessor: dict[str, Any],
    scale: bool = True,
) -> np.ndarray:
    """Apply training-only median imputation and optional z-score standardization."""
    feature_names = preprocessor["feature_names"]
    if list(X.columns) != feature_names:
        raise CohortError("Tabular columns disagree with fitted preprocessor.")
    out = np.empty((len(X), len(feature_names)), dtype=np.float64)
    idx = {name: i for i, name in enumerate(feature_names)}

    for name in preprocessor["binary_features"]:
        vals = X[name].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all() or not np.isin(vals, (0.0, 1.0)).all():
            raise CohortError(f"Binary tabular feature {name} contains invalid values.")
        out[:, idx[name]] = vals

    for name in preprocessor["continuous_features"]:
        vals = X[name].to_numpy(dtype=np.float64)
        if np.isinf(vals).any():
            raise CohortError(f"Infinite value in tabular feature {name}.")
        imputed = np.where(np.isfinite(vals), vals, preprocessor["medians"][name])
        if scale:
            out[:, idx[name]] = (imputed - preprocessor["means"][name]) / preprocessor[
                "stds"
            ][name]
        else:
            out[:, idx[name]] = imputed

    if not np.isfinite(out).all():
        raise CohortError("Non-finite values remain after tabular transformation.")
    return out


def load_tabular_splits(
    config: Config,
    splits: tuple[str, ...] = ("train", "val"),
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Load raw aggregated tabular features only for the explicitly requested splits.

    Args:
        config: Validated paths, landmark, and outcome configuration.
        splits: Split names to load (defaults to train and val, keeping test locked).

    Returns:
        Mapping of split name to feature/label/ID dicts, ordered feature names,
        and binary feature names.
    """
    landmark = int(config.get("experiment.primary_landmark"))
    target_col = config.get("experiment.stratify_by")
    data_dir = Path(config.get("paths.data_dir"))

    tensor_path = data_dir / f"time_series_tensor_{landmark}h.pt"
    split_csv = data_dir / f"split_assignments_{landmark}h.csv"
    endpoints_path = data_dir / f"sofa_endpoints_{landmark}h.parquet"
    for required in (tensor_path, split_csv, endpoints_path):
        if not required.is_file():
            raise CohortError(f"Missing required input file: {required.name}.")

    assignments = pd.read_csv(split_csv)
    cohort = load_verified_cohort(config).set_index("stay_id")
    endpoints = pd.read_parquet(endpoints_path).set_index("stay_id")
    tensor = torch.load(tensor_path, weights_only=True)
    stay_ids = tensor["stay_ids"].numpy().astype(np.int64)
    raw_values = tensor["values"].numpy()
    feature_names = list(tensor["feature_names"])

    if not np.array_equal(stay_ids, assignments["stay_id"].to_numpy(dtype=np.int64)):
        raise CohortError("Split assignments order differs from raw tensor stays.")
    if int(tensor["landmark_hours"]) != landmark:
        raise CohortError("Raw tensor landmark disagrees with configuration.")

    loaded: dict[str, dict[str, Any]] = {}
    out_features: list[str] = []
    out_binary: list[str] = []
    for name in splits:
        if name not in ("train", "val", "test"):
            raise CohortError(f"Unknown split name: {name}.")
        indices = np.flatnonzero(assignments["split"].eq(name).to_numpy())
        if indices.size == 0:
            raise CohortError(f"Split {name} is empty.")
        split_stays = stay_ids[indices]
        split_cohort = cohort.loc[split_stays].reset_index()
        split_endpoints = endpoints.loc[split_stays].reset_index()
        X_raw, binary_features = build_tabular_frame(
            raw_values[indices],
            feature_names,
            split_cohort,
            split_endpoints,
            landmark,
        )
        out_features = list(X_raw.columns)
        out_binary = binary_features
        loaded[name] = {
            "X": X_raw,
            "y": assignments.iloc[indices][target_col].to_numpy(dtype=np.int64),
            "stay_ids": split_stays,
            "subject_ids": assignments.iloc[indices]["subject_id"].to_numpy(
                dtype=np.int64
            ),
            "sofa_threshold_supported": assignments.iloc[indices][
                "sofa_threshold_supported"
            ].to_numpy(dtype=bool),
        }
    return loaded, out_features, out_binary
