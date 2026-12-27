"""Patient-level stratified splitting and training-only preprocessing."""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from ..utils import Config
from ..utils.storage import private_output
from .cohort import CohortError
from .review_cohort import load_verified_cohort
from .timeseries import FORBIDDEN_FEATURE_COLUMNS
from .windows import load_verified_windows

CONTINUOUS_FEATURES = (
    # Vital signs
    "heart_rate",
    "map",
    "sbp",
    "dbp",
    "spo2",
    "temperature",
    "resp_rate",
    # Laboratory values
    "lactate",
    "creatinine",
    "wbc",
    "platelet",
    "bilirubin",
    "ph",
    "pao2",
    "fio2",
    "pao2_fio2",
    # Treatment timing, rates, and fluid volumes
    "time_since_treatment_hours",
    "norepinephrine_rate",
    "epinephrine_rate",
    "vasopressin_rate",
    "dopamine_rate",
    "phenylephrine_rate",
    "cumulative_input_ml",
    "cumulative_output_ml",
    "fluid_balance_ml",
    # SOFA organ scores and totals
    "sofa_respiration",
    "sofa_coagulation",
    "sofa_liver",
    "sofa_cardiovascular",
    "sofa_cns",
    "sofa_renal",
    "sofa_components_observed",
    "sofa_score",
    # Continuous ventilation settings
    "peep",
    "ventilator_fio2",
)
NULLABLE_BINARY_FEATURES = (
    "mechanical_ventilation",
    "noninvasive_ventilation",
)
BINARY_FEATURES = (
    # Vital sign missingness flags
    "heart_rate_missing",
    "map_missing",
    "sbp_missing",
    "dbp_missing",
    "spo2_missing",
    "temperature_missing",
    "resp_rate_missing",
    # Laboratory missingness flags
    "lactate_missing",
    "creatinine_missing",
    "wbc_missing",
    "platelet_missing",
    "bilirubin_missing",
    "ph_missing",
    "pao2_missing",
    "fio2_missing",
    "pao2_fio2_missing",
    # Treatment and co-medication indicators and documentation flags
    "vasopressor_initiated",
    "vasopressor_status",
    "norepinephrine_active",
    "norepinephrine_recorded",
    "epinephrine_active",
    "epinephrine_recorded",
    "vasopressin_active",
    "vasopressin_recorded",
    "dopamine_active",
    "dopamine_recorded",
    "phenylephrine_active",
    "phenylephrine_recorded",
    "sedative_active",
    "sedative_recorded",
    "opioid_active",
    "opioid_recorded",
    "inotrope_active",
    "inotrope_recorded",
    "input_documented",
    "output_documented",
    "input_volume_pending",
    # Ventilation status one-hot columns and setting missingness flags
    "vent_status_tracheostomy",
    "vent_status_invasive",
    "vent_status_noninvasive",
    "vent_status_high_flow",
    "vent_status_oxygen",
    "vent_status_none",
    "vent_status_unknown",
    "ventilation_status_missing",
    "peep_missing",
    "ventilator_fio2_missing",
)
SPLIT_NAMES = ("train", "val", "test")


def classify_features(
    feature_names: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Validate an exhaustive, disjoint partition of tensor features.

    Args:
        feature_names: Ordered feature names from the raw time-series tensor.

    Returns:
        Ordered tuples of continuous, nullable binary, and binary feature names.
    """
    cont_set = set(CONTINUOUS_FEATURES)
    null_bin_set = set(NULLABLE_BINARY_FEATURES)
    bin_set = set(BINARY_FEATURES)
    if (
        cont_set.intersection(null_bin_set)
        or cont_set.intersection(bin_set)
        or null_bin_set.intersection(bin_set)
    ):
        raise CohortError("Feature scaling groups overlap.")
    expected = cont_set | null_bin_set | bin_set
    if len(feature_names) != len(set(feature_names)):
        raise CohortError("Duplicate feature names in the raw tensor.")
    if set(feature_names) != expected:
        missing = sorted(expected - set(feature_names))
        extra = sorted(set(feature_names) - expected)
        raise CohortError(
            f"Unexpected tensor feature list (missing={missing}, extra={extra})."
        )
    if expected.intersection(FORBIDDEN_FEATURE_COLUMNS):
        raise CohortError("Forbidden non-predictor column found in tensor features.")
    return (
        [name for name in feature_names if name in cont_set],
        [name for name in feature_names if name in null_bin_set],
        [name for name in feature_names if name in bin_set],
    )


def assign_patient_splits(
    cohort: pd.DataFrame,
    config: Config,
) -> pd.Series:
    """Split unique patients into stratified train, validation, and test sets.

    Args:
        cohort: Verified index cohort containing subject_id, stay_id, and target.
        config: Split fractions, stratification column, and random seed.

    Returns:
        Split label Series indexed by stay_id matching cohort row order.
    """
    stratify_col = config.get("experiment.stratify_by")
    if stratify_col not in cohort.columns:
        raise CohortError(f"Missing stratification column: {stratify_col}.")
    if cohort["subject_id"].isna().any() or cohort["stay_id"].isna().any():
        raise CohortError("Cohort keys contain missing values.")
    if cohort["stay_id"].duplicated().any():
        raise CohortError("Cohort contains duplicate stay IDs.")
    if cohort[stratify_col].isna().any():
        raise CohortError(
            f"Stratification column {stratify_col} contains missing labels."
        )
    if cohort.groupby("subject_id")[stratify_col].nunique().gt(1).any():
        raise CohortError(
            "Multiple stays for one patient have conflicting stratification labels."
        )

    patients = cohort[["subject_id", stratify_col]].drop_duplicates("subject_id")
    val_frac = float(config.get("experiment.val_fraction"))
    test_frac = float(config.get("experiment.test_fraction"))
    seed = int(config.get("experiment.random_seed"))

    temp_frac = val_frac + test_frac
    train_ids, temp_ids, _, temp_y = train_test_split(
        patients["subject_id"].to_numpy(),
        patients[stratify_col].to_numpy(),
        test_size=temp_frac,
        random_state=seed,
        stratify=patients[stratify_col].to_numpy(),
    )
    relative_test = test_frac / temp_frac
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_y,
    )

    subject_to_split: dict[int, str] = {}
    for split_name, ids in (
        ("train", train_ids),
        ("val", val_ids),
        ("test", test_ids),
    ):
        for subject_id in ids:
            subject_to_split[int(subject_id)] = split_name

    assigned = cohort["subject_id"].map(subject_to_split)
    if assigned.isna().any():
        raise CohortError("Failed to assign every stay to a split.")
    return pd.Series(
        assigned.to_numpy(), index=pd.Index(cohort["stay_id"], name="stay_id")
    )


def fit_preprocessor(
    train_values: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """Fit median imputers and observed-value z-score scalers on training data only.

    Args:
        train_values: Raw float32 [N_train, T, F] array with NaN for missing cells.
        feature_names: Ordered feature names matching the final axis of train_values.

    Returns:
        Dictionary of fitted training-only imputation and scaling parameters.
    """
    if train_values.ndim != 3 or train_values.shape[0] == 0:
        raise CohortError("Training tensor must be non-empty and 3-dimensional.")
    continuous, nullable_binary, binary = classify_features(feature_names)
    idx = {name: i for i, name in enumerate(feature_names)}

    for name in binary:
        col = train_values[:, :, idx[name]]
        if not np.isfinite(col).all() or not np.isin(col, (0.0, 1.0)).all():
            raise CohortError(f"Binary feature {name} contains invalid values.")
    for name in nullable_binary:
        col = train_values[:, :, idx[name]]
        obs = col[np.isfinite(col)]
        if obs.size and not np.isin(obs, (0.0, 1.0)).all():
            raise CohortError(
                f"Nullable binary feature {name} contains non-binary values."
            )

    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    observed_counts: dict[str, int] = {}
    zero_std_features: list[str] = []

    for name in continuous:
        col = train_values[:, :, idx[name]].astype(np.float64, copy=False)
        obs = np.isfinite(col)
        if np.isinf(col).any():
            raise CohortError(f"Infinite value found in training feature {name}.")
        if not obs.any():
            raise CohortError(f"Training feature {name} has no observed values to fit.")
        values = col[obs]
        medians[name] = float(np.median(values))
        means[name] = float(np.mean(values))
        raw_std = float(np.std(values, ddof=0))
        if raw_std == 0.0:
            zero_std_features.append(name)
            stds[name] = 1.0
        else:
            stds[name] = raw_std
        observed_counts[name] = int(obs.sum())

    return {
        "feature_names": list(feature_names),
        "continuous_features": continuous,
        "nullable_binary_features": nullable_binary,
        "binary_features": binary,
        "medians": medians,
        "means": means,
        "stds": stds,
        "zero_std_features": zero_std_features,
        "nullable_binary_fill_value": 0.0,
        "train_observed_counts": observed_counts,
        "train_n_stays": int(train_values.shape[0]),
        "train_n_timesteps": int(train_values.shape[1]),
        "total_train_cells_per_feature": int(
            train_values.shape[0] * train_values.shape[1]
        ),
    }


def transform_tensor(
    raw_values: np.ndarray,
    preprocessor: dict[str, Any],
) -> np.ndarray:
    """Apply fitted training-only imputation and z-score scaling without refitting.

    Args:
        raw_values: Raw float32 [N, T, F] array with NaN for residual missing cells.
        preprocessor: Parameters produced exclusively by fit_preprocessor.

    Returns:
        Finite float32 [N, T, F] array with binary features preserved in {0, 1}.
    """
    feature_names = preprocessor["feature_names"]
    if raw_values.ndim != 3 or raw_values.shape[2] != len(feature_names):
        raise CohortError("Raw tensor shape disagrees with fitted preprocessor.")
    idx = {name: i for i, name in enumerate(feature_names)}
    out = raw_values.astype(np.float64, copy=True)

    for name in preprocessor["binary_features"]:
        col = out[:, :, idx[name]]
        if not np.isfinite(col).all() or not np.isin(col, (0.0, 1.0)).all():
            raise CohortError(f"Binary feature {name} contains invalid values.")

    fill_value = float(preprocessor["nullable_binary_fill_value"])
    for name in preprocessor["nullable_binary_features"]:
        col = out[:, :, idx[name]]
        if np.isinf(col).any():
            raise CohortError(f"Infinite value in nullable binary feature {name}.")
        obs = col[np.isfinite(col)]
        if obs.size and not np.isin(obs, (0.0, 1.0)).all():
            raise CohortError(
                f"Nullable binary feature {name} contains non-binary values."
            )
        out[:, :, idx[name]] = np.where(np.isfinite(col), col, fill_value)

    for name in preprocessor["continuous_features"]:
        j = idx[name]
        col = out[:, :, j]
        if np.isinf(col).any():
            raise CohortError(f"Infinite value found in feature {name}.")
        imputed = np.where(np.isfinite(col), col, preprocessor["medians"][name])
        out[:, :, j] = (imputed - preprocessor["means"][name]) / preprocessor["stds"][
            name
        ]

    if not np.isfinite(out).all():
        raise CohortError("Non-finite values remain after preprocessing transform.")
    return out.astype(np.float32)


def _median_and_iqr(series: pd.Series) -> dict[str, float | None]:
    """Summarize a numeric series with median and interquartile range."""
    valid = series.dropna().astype(float)
    if valid.empty:
        return {"median": None, "q25": None, "q75": None}
    return {
        "median": round(float(valid.median()), 3),
        "q25": round(float(valid.quantile(0.25)), 3),
        "q75": round(float(valid.quantile(0.75)), 3),
    }


def _summarize_split(
    frame: pd.DataFrame, total_n: int, target_col: str
) -> dict[str, Any]:
    """Compute aggregate balance statistics for one split or the full cohort."""
    n_stays = len(frame)
    deaths = int(frame[target_col].sum())
    supported = frame["sofa_threshold_supported"]
    supported_count = int(supported.sum())
    unresolved_count = int((~supported).sum())
    male_count = int(frame["gender"].astype(str).str.upper().eq("M").sum())
    return {
        "n_stays": n_stays,
        "n_patients": int(frame["subject_id"].nunique()),
        "fraction": round(n_stays / total_n, 4),
        f"{target_col}_events": deaths,
        f"{target_col}_rate": round(deaths / n_stays, 4),
        "age": _median_and_iqr(frame["age"]),
        "male_fraction": round(male_count / n_stays, 4),
        "sofa_admission_scored": int(frame["sofa_admission"].notna().sum()),
        "sofa_first_hour_scored": int(frame["sofa_first_hour"].notna().sum()),
        "sofa_first_hour": _median_and_iqr(frame["sofa_first_hour"]),
        "sofa_landmark_scored": int(frame["sofa_landmark"].notna().sum()),
        "sofa_landmark": _median_and_iqr(frame["sofa_landmark"]),
        "time_to_vasopressor_hours": _median_and_iqr(
            frame["time_to_vasopressor_hours"]
        ),
        "sofa_threshold_supported": supported_count,
        "sofa_threshold_supported_rate": round(supported_count / n_stays, 4),
        "sofa_threshold_unresolved": unresolved_count,
    }


def _audit_leakage(
    frame: pd.DataFrame,
    raw_values: np.ndarray,
    split_indices: dict[str, np.ndarray],
    transformed: dict[str, np.ndarray],
    preprocessor: dict[str, Any],
    hours: np.ndarray,
    landmark: int,
    windows: pd.DataFrame,
    ts_report: dict[str, Any],
) -> dict[str, Any]:
    """Run automated split, train-only fit, finiteness, and temporal checks."""
    patient_overlap: dict[str, int] = {}
    stay_overlap: dict[str, int] = {}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        s1 = set(frame.loc[frame["split"].eq(first), "subject_id"])
        s2 = set(frame.loc[frame["split"].eq(second), "subject_id"])
        k1 = set(frame.loc[frame["split"].eq(first), "stay_id"])
        k2 = set(frame.loc[frame["split"].eq(second), "stay_id"])
        patient_overlap[f"{first}_{second}"] = len(s1 & s2)
        stay_overlap[f"{first}_{second}"] = len(k1 & k2)

    # Confirm fitted statistics are invariant to extreme val/test perturbations.
    perturbed = raw_values.copy()
    for split_name in ("val", "test"):
        perturbed[split_indices[split_name]] = 9.99e6
    refit = fit_preprocessor(
        perturbed[split_indices["train"]], preprocessor["feature_names"]
    )
    train_refit_transformed = transform_tensor(perturbed[split_indices["train"]], refit)
    params_match = (
        refit["medians"] == preprocessor["medians"]
        and refit["means"] == preprocessor["means"]
        and refit["stds"] == preprocessor["stds"]
        and np.array_equal(train_refit_transformed, transformed["train"])
    )

    all_finite = all(np.isfinite(arr).all() for arr in transformed.values())
    idx = {name: i for i, name in enumerate(preprocessor["feature_names"])}
    binary_cols = (
        preprocessor["binary_features"] + preprocessor["nullable_binary_features"]
    )
    binary_exact = all(
        np.isin(arr[:, :, [idx[name] for name in binary_cols]], (0.0, 1.0)).all()
        for arr in transformed.values()
    )
    no_forbidden = set(preprocessor["feature_names"]).isdisjoint(
        FORBIDDEN_FEATURE_COLUMNS
    )
    span_hours = (
        windows["prediction_time"] - windows["observation_start"]
    ) / pd.Timedelta(hours=1)
    temporal_ok = (
        np.array_equal(hours, np.arange(landmark + 1, dtype=np.int64))
        and bool(span_hours.eq(landmark).all())
        and ts_report.get("temporal_checks", {}).get("datetime_feature_columns") == 0
        and ts_report.get("temporal_checks", {}).get("hour_range") == [0, landmark]
    )

    checks = {
        "zero_patient_overlap": all(v == 0 for v in patient_overlap.values()),
        "zero_stay_overlap": all(v == 0 for v in stay_overlap.values()),
        "train_only_fit_mutation_invariant": bool(params_match),
        "all_transformed_values_finite": bool(all_finite),
        "binary_features_unscaled": bool(binary_exact),
        "no_forbidden_predictor_columns": bool(no_forbidden),
        "temporal_cutoff_at_or_before_landmark": bool(temporal_ok),
    }
    report = {
        "all_passed": all(checks.values()),
        "checks": checks,
        "patient_overlap": patient_overlap,
        "stay_overlap": stay_overlap,
        "landmark_hours": int(landmark),
        "max_feature_hour": int(hours.max()),
        "feature_count": len(preprocessor["feature_names"]),
        "continuous_feature_count": len(preprocessor["continuous_features"]),
        "nullable_binary_feature_count": len(preprocessor["nullable_binary_features"]),
        "binary_feature_count": len(preprocessor["binary_features"]),
    }
    if not report["all_passed"]:
        failed = [k for k, passed in checks.items() if not passed]
        raise CohortError(f"Leakage audit failed: {', '.join(failed)}.")
    return report


def _write_gzip_pickle(obj: dict[str, Any], path: Path) -> None:
    """Serialize a dictionary as gzip-compressed pickle to the given path."""
    with (
        path.open("wb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as gz,
    ):
        pickle.dump(obj, gz, protocol=pickle.HIGHEST_PROTOCOL)


def build_split_and_preprocess(config: Config) -> dict[str, Any]:
    """Create patient-level stratified splits and leakage-safe preprocessed datasets.

    Args:
        config: Validated configuration containing paths, landmark, and split options.

    Returns:
        Combined summary dictionary containing split stats and leakage audit results.
    """
    landmark = int(config.get("experiment.primary_landmark"))
    target_col = config.get("experiment.stratify_by")
    data_dir = Path(config.get("paths.data_dir"))
    results_dir = Path(config.get("paths.results_dir"))

    tensor_path = data_dir / f"time_series_tensor_{landmark}h.pt"
    ts_report_path = results_dir / "time_series.json"
    endpoints_path = data_dir / f"sofa_endpoints_{landmark}h.parquet"
    windows_path = data_dir / f"observation_windows_{landmark}h.parquet"
    for required in (tensor_path, ts_report_path, endpoints_path, windows_path):
        if not required.is_file():
            raise CohortError(f"Missing required upstream file: {required.name}.")

    windows = load_verified_windows(config)
    cohort = load_verified_cohort(config)
    ts_report = json.loads(ts_report_path.read_text(encoding="utf-8"))
    if ts_report.get("derived_build") != config.expected_derived_build():
        raise CohortError("Time-series report build metadata disagrees with config.")

    tensor = torch.load(tensor_path, weights_only=True)
    stay_ids = tensor["stay_ids"].numpy().astype(np.int64)
    hours = tensor["hours"].numpy().astype(np.int64)
    raw_values = tensor["values"].numpy()
    valid_mask = tensor["valid_mask"].numpy()
    seq_lengths = tensor["sequence_lengths"].numpy().astype(np.int64)
    feature_names = list(tensor["feature_names"])
    feature_groups = dict(tensor["feature_groups"])

    if not np.array_equal(stay_ids, windows["stay_id"].to_numpy(dtype=np.int64)):
        raise CohortError("Tensor stay order differs from observation windows.")
    if int(tensor["landmark_hours"]) != landmark:
        raise CohortError("Tensor landmark disagrees with configured landmark.")

    cohort_aligned = cohort.set_index("stay_id").loc[stay_ids].reset_index()
    endpoints = pd.read_parquet(endpoints_path).set_index("stay_id").loc[stay_ids]
    support_series = (
        pd.read_parquet(windows_path, columns=["stay_id", "sofa_threshold_supported"])
        .set_index("stay_id")
        .loc[stay_ids, "sofa_threshold_supported"]
    )
    if support_series.isna().any():
        raise CohortError("Observation windows contain unaudited SOFA support flags.")

    splits = assign_patient_splits(cohort_aligned, config)
    meta = cohort_aligned[
        [
            "subject_id",
            "hadm_id",
            "stay_id",
            target_col,
            "age",
            "gender",
            "time_to_vasopressor_hours",
        ]
    ].copy()
    meta["split"] = splits.loc[meta["stay_id"]].to_numpy()
    meta["sofa_admission"] = endpoints["sofa_admission"].to_numpy()
    meta["sofa_first_hour"] = endpoints["sofa_first_hour"].to_numpy()
    meta["sofa_landmark"] = endpoints["sofa_landmark"].to_numpy()
    meta["sofa_threshold_supported"] = support_series.astype(bool).to_numpy()

    split_indices = {
        name: np.flatnonzero(meta["split"].eq(name).to_numpy()) for name in SPLIT_NAMES
    }
    if any(idx.size == 0 for idx in split_indices.values()):
        raise CohortError("One or more splits are empty.")

    preprocessor = fit_preprocessor(raw_values[split_indices["train"]], feature_names)
    preprocessor.update(
        {
            "landmark_hours": landmark,
            "random_seed": int(config.get("experiment.random_seed")),
            "fractions": {
                name: float(config.get(f"experiment.{name}_fraction"))
                for name in SPLIT_NAMES
            },
            "stratify_by": target_col,
            "derived_build": config.expected_derived_build(),
        }
    )

    transformed = {
        name: transform_tensor(raw_values[indices], preprocessor)
        for name, indices in split_indices.items()
    }
    leakage_audit = _audit_leakage(
        meta,
        raw_values,
        split_indices,
        transformed,
        preprocessor,
        hours,
        landmark,
        windows,
        ts_report,
    )

    total_n = len(meta)
    split_stats = {
        name: _summarize_split(meta.iloc[indices], total_n, target_col)
        for name, indices in split_indices.items()
    }
    split_stats["overall"] = _summarize_split(meta, total_n, target_col)

    split_summary = {
        "n": total_n,
        "landmark_hours": landmark,
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "random_seed": int(config.get("experiment.random_seed")),
        "configured_fractions": preprocessor["fractions"],
        "stratify_by": target_col,
        "splits": split_stats,
        "preprocessing": {
            "imputation": (
                "train_observed_median_for_continuous_and_0_for_nullable_binary"
            ),
            "scaling": "train_observed_zscore_for_continuous_only",
            "continuous_feature_count": len(preprocessor["continuous_features"]),
            "nullable_binary_feature_count": len(
                preprocessor["nullable_binary_features"]
            ),
            "binary_feature_count": len(preprocessor["binary_features"]),
            "zero_std_features": preprocessor["zero_std_features"],
            "continuous_parameters": {
                name: {
                    "median": round(preprocessor["medians"][name], 6),
                    "mean": round(preprocessor["means"][name], 6),
                    "std": round(preprocessor["stds"][name], 6),
                    "train_observed_count": preprocessor["train_observed_counts"][name],
                }
                for name in preprocessor["continuous_features"]
            },
        },
        "leakage_all_passed": leakage_audit["all_passed"],
    }

    split_csv = data_dir / f"split_assignments_{landmark}h.csv"
    prep_path = data_dir / f"preprocessor_{landmark}h.pkl.gz"
    split_paths = {
        name: data_dir / f"preprocessed_{name}_{landmark}h.pkl.gz"
        for name in SPLIT_NAMES
    }
    summary_path = results_dir / "split_summary.json"
    audit_path = results_dir / "leakage_audit.json"

    assignments = meta[
        [
            "subject_id",
            "hadm_id",
            "stay_id",
            "split",
            target_col,
            "sofa_threshold_supported",
        ]
    ]

    with (
        private_output(split_csv) as csv_out,
        private_output(prep_path) as prep_out,
        private_output(split_paths["train"]) as train_out,
        private_output(split_paths["val"]) as val_out,
        private_output(split_paths["test"]) as test_out,
        private_output(summary_path) as summary_out,
        private_output(audit_path) as audit_out,
    ):
        assignments.to_csv(csv_out, index=False)
        _write_gzip_pickle(preprocessor, prep_out)
        handles = {"train": train_out, "val": val_out, "test": test_out}
        for name in SPLIT_NAMES:
            indices = split_indices[name]
            payload = {
                "split": name,
                "values": transformed[name],
                "valid_mask": valid_mask[indices],
                "y_mortality_28day": meta.iloc[indices][target_col].to_numpy(
                    dtype=np.int8
                ),
                "stay_ids": stay_ids[indices],
                "subject_ids": meta.iloc[indices]["subject_id"].to_numpy(
                    dtype=np.int64
                ),
                "hours": hours,
                "sequence_lengths": seq_lengths[indices],
                "feature_names": feature_names,
                "feature_groups": feature_groups,
                "continuous_features": preprocessor["continuous_features"],
                "nullable_binary_features": preprocessor["nullable_binary_features"],
                "binary_features": preprocessor["binary_features"],
                "sofa_threshold_supported": meta.iloc[indices][
                    "sofa_threshold_supported"
                ].to_numpy(dtype=bool),
                "source_tensor_indices": indices.astype(np.int64),
                "landmark_hours": landmark,
            }
            _write_gzip_pickle(payload, handles[name])
        summary_out.write_text(
            json.dumps(split_summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        audit_out.write_text(
            json.dumps(leakage_audit, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return {"split_summary": split_summary, "leakage_audit": leakage_audit}
