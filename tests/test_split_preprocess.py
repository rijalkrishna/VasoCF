"""Verify patient-level splitting, training-only fitting, and leakage checks."""

from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.preprocessing.cohort import CohortError
from src.preprocessing.extract_cohort import main
from src.preprocessing.split_preprocess import (
    BINARY_FEATURES,
    CONTINUOUS_FEATURES,
    NULLABLE_BINARY_FEATURES,
    SPLIT_NAMES,
    classify_features,
    fit_preprocessor,
    transform_tensor,
)
from src.preprocessing.timeseries import FORBIDDEN_FEATURE_COLUMNS
from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


@pytest.mark.parametrize(
    "options",
    [
        "--split-preprocess --live",
        "--split-preprocess --dry-run",
        "--split-preprocess --build-timeseries",
        "--split-preprocess --extract-sofa",
    ],
)
def test_split_preprocess_cli_rejects_conflicts(
    monkeypatch: pytest.MonkeyPatch, options: str
) -> None:
    """Reject cloud flags and conflicting pipeline actions."""
    monkeypatch.setattr(
        sys, "argv", ["extract_cohort", "--config", str(TEMPLATE), *options.split()]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_split_config_validation() -> None:
    """Reject invalid split fractions, seeds, or stratification columns."""
    config = Config(TEMPLATE)
    config["experiment"]["test_fraction"] = 0.25
    with pytest.raises(ValueError, match="summing to 1.0"):
        config.validate_config()

    config = Config(TEMPLATE)
    config["experiment"]["random_seed"] = -1
    with pytest.raises(ValueError, match="random_seed"):
        config.validate_config()

    config = Config(TEMPLATE)
    config["experiment"]["stratify_by"] = ""
    with pytest.raises(ValueError, match="stratify_by"):
        config.validate_config()


def test_feature_classification_is_disjoint_and_exhaustive() -> None:
    """Ensure every configured tensor feature belongs to exactly one scaling group."""
    all_names = [*CONTINUOUS_FEATURES, *NULLABLE_BINARY_FEATURES, *BINARY_FEATURES]
    cont, null_bin, binary = classify_features(all_names)
    assert len(cont) == 35
    assert len(null_bin) == 2
    assert len(binary) == 47
    assert set(all_names).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    with pytest.raises(CohortError, match="Unexpected tensor feature list"):
        classify_features(all_names[:-1])


@pytest.fixture(scope="module")
def saved_splits() -> tuple:
    """Load private split CSV, preprocessed pickles, preprocessor, and reports."""
    settings = ROOT / "config.yaml"
    if not settings.exists():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "results_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    h = int(config.get("experiment.primary_landmark"))
    data_dir = config["paths"]["data_dir"]
    results_dir = config["paths"]["results_dir"]
    csv_path = data_dir / f"split_assignments_{h}h.csv"
    prep_path = data_dir / f"preprocessor_{h}h.pkl.gz"
    split_paths = {
        name: data_dir / f"preprocessed_{name}_{h}h.pkl.gz" for name in SPLIT_NAMES
    }
    summary_path = results_dir / "split_summary.json"
    audit_path = results_dir / "leakage_audit.json"
    tensor_path = data_dir / f"time_series_tensor_{h}h.pt"
    required = [csv_path, prep_path, summary_path, audit_path, tensor_path]
    required.extend(split_paths.values())
    if not all(path.is_file() for path in required):
        pytest.skip("Pending local split and preprocessing build.")
    for path in required:
        assert path.stat().st_mode & 0o077 == 0

    assignments = pd.read_csv(csv_path)
    with gzip.open(prep_path, "rb") as handle:
        preprocessor = pickle.load(handle)
    datasets = {}
    for name, path in split_paths.items():
        with gzip.open(path, "rb") as handle:
            datasets[name] = pickle.load(handle)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    raw = torch.load(tensor_path, weights_only=True)
    return config, assignments, preprocessor, datasets, summary, audit, raw


def test_no_patient_or_stay_leakage_across_splits(saved_splits: tuple) -> None:
    """Confirm disjoint subject_id and stay_id sets matching configured ratios."""
    config, assignments, _, datasets, summary, audit, raw = saved_splits
    assert set(assignments["split"]) == set(SPLIT_NAMES)
    assert len(assignments) == len(raw["stay_ids"])
    assert assignments["stay_id"].is_unique
    assert assignments["subject_id"].is_unique

    total = len(assignments)
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        p1 = set(datasets[first]["subject_ids"].tolist())
        p2 = set(datasets[second]["subject_ids"].tolist())
        s1 = set(datasets[first]["stay_ids"].tolist())
        s2 = set(datasets[second]["stay_ids"].tolist())
        assert p1.isdisjoint(p2)
        assert s1.isdisjoint(s2)

    for name in SPLIT_NAMES:
        subset = assignments.loc[assignments["split"].eq(name)]
        assert np.array_equal(
            datasets[name]["stay_ids"], subset["stay_id"].to_numpy(dtype=np.int64)
        )
        expected_frac = config.get(f"experiment.{name}_fraction")
        assert abs(len(subset) / total - expected_frac) < 0.005
    assert audit["all_passed"] is True
    assert summary["leakage_all_passed"] is True


def test_fitted_statistics_originate_from_train_only(saved_splits: tuple) -> None:
    """Verify refitting after extreme val/test perturbation leaves parameters intact."""
    _, _, preprocessor, datasets, _, _, raw = saved_splits
    raw_values = raw["values"].numpy()
    feature_names = list(raw["feature_names"])
    train_idx = datasets["train"]["source_tensor_indices"]
    val_idx = datasets["val"]["source_tensor_indices"]
    test_idx = datasets["test"]["source_tensor_indices"]

    perturbed = raw_values.copy()
    perturbed[val_idx] = 1.23e7
    perturbed[test_idx] = -1.23e7
    refit = fit_preprocessor(perturbed[train_idx], feature_names)

    for name in preprocessor["continuous_features"]:
        assert refit["medians"][name] == preprocessor["medians"][name]
        assert refit["means"][name] == preprocessor["means"][name]
        assert refit["stds"][name] == preprocessor["stds"][name]

        col_index = feature_names.index(name)
        train_col = raw_values[train_idx, :, col_index].astype(np.float64)
        obs = train_col[np.isfinite(train_col)]
        assert np.isclose(preprocessor["medians"][name], float(np.median(obs)))
        assert np.isclose(preprocessor["means"][name], float(np.mean(obs)))
        expected_std = float(np.std(obs, ddof=0))
        expected_std = expected_std if expected_std > 0.0 else 1.0
        assert np.isclose(preprocessor["stds"][name], expected_std)

    retransformed_val = transform_tensor(raw_values[val_idx], preprocessor)
    retransformed_test = transform_tensor(raw_values[test_idx], preprocessor)
    assert np.array_equal(retransformed_val, datasets["val"]["values"])
    assert np.array_equal(retransformed_test, datasets["test"]["values"])


def test_preprocessed_values_masks_and_temporal_bounds(saved_splits: tuple) -> None:
    """Confirm finite values, intact binary flags, and valid hour bounds."""
    config, _, preprocessor, datasets, _, audit, raw = saved_splits
    landmark = int(config.get("experiment.primary_landmark"))
    feature_names = preprocessor["feature_names"]
    assert set(feature_names).isdisjoint(FORBIDDEN_FEATURE_COLUMNS)
    idx = {name: i for i, name in enumerate(feature_names)}
    binary_all = (
        preprocessor["binary_features"] + preprocessor["nullable_binary_features"]
    )
    raw_mask = raw["valid_mask"].numpy()

    for name in SPLIT_NAMES:
        part = datasets[name]
        values = part["values"]
        mask = part["valid_mask"]
        src_idx = part["source_tensor_indices"]
        assert values.dtype == np.float32
        assert mask.dtype == bool
        assert np.isfinite(values).all()
        assert np.array_equal(mask, raw_mask[src_idx])
        assert np.array_equal(part["hours"], np.arange(landmark + 1, dtype=np.int64))
        assert np.all(part["sequence_lengths"] == landmark + 1)
        for col_name in binary_all:
            assert np.isin(values[:, :, idx[col_name]], (0.0, 1.0)).all()
    assert audit["max_feature_hour"] == landmark
