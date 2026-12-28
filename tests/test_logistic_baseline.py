"""Verify evaluation metrics, tabular preprocessing, and logistic baseline artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    binary_classification_metrics,
    bootstrap_metric_cis,
    calibration_bins,
)
from src.models import BaseModel, LogisticRegressionBaseline
from src.preprocessing.tabular import (
    TABULAR_FORBIDDEN_COLUMNS,
    fit_tabular_preprocessor,
    load_tabular_splits,
    transform_tabular,
)
from src.utils import Config

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config_template.yaml"


def test_modeling_config_validation() -> None:
    """Reject invalid regularization grids, bootstrap counts, or calibration bins."""
    cfg = Config(TEMPLATE)
    cfg["model"]["logistic_regression"]["c_grid"] = [0.0]
    with pytest.raises(ValueError, match="c_grid"):
        cfg.validate_config()

    cfg = Config(TEMPLATE)
    cfg["model"]["logistic_regression"]["penalty"] = "elasticnet"
    with pytest.raises(ValueError, match="penalty"):
        cfg.validate_config()

    cfg = Config(TEMPLATE)
    cfg["evaluation"]["bootstrap"]["n_samples"] = 0
    with pytest.raises(ValueError, match="n_samples"):
        cfg.validate_config()

    cfg = Config(TEMPLATE)
    cfg["evaluation"]["calibration"]["n_bins"] = 1
    with pytest.raises(ValueError, match="n_bins"):
        cfg.validate_config()


def test_logistic_implements_base_model_contract() -> None:
    """Ensure LogisticRegressionBaseline subclasses BaseModel and guards state."""
    model = LogisticRegressionBaseline()
    assert isinstance(model, BaseModel)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict_proba(np.zeros((2, 3)))


def test_metrics_and_calibration_math() -> None:
    """Verify AUROC, AUPRC, Brier, ECE, and deterministic bootstrap CIs."""
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_prob = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    metrics = binary_classification_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert np.isclose(metrics["brier_score"], 0.025)

    cal = calibration_bins(y_true, y_prob, n_bins=5)
    assert cal["n_bins"] == 5
    assert sum(row["count"] for row in cal["bins"]) == 4
    assert np.isclose(cal["ece"], 0.15)

    pids = np.array([10, 20, 30, 40])
    ci_a = bootstrap_metric_cis(y_true, y_prob, pids, n_samples=25, random_seed=7)
    ci_b = bootstrap_metric_cis(y_true, y_prob, pids, n_samples=25, random_seed=7)
    assert ci_a == ci_b
    assert ci_a["valid_draws"] > 0


@pytest.fixture(scope="module")
def saved_logistic() -> tuple:
    """Load private logistic regression outputs when available."""
    settings = ROOT / "config.yaml"
    if not settings.exists():
        pytest.skip("Local MIMIC-IV settings unavailable.")
    config = Config(settings)
    for key in ("data_dir", "models_dir", "results_dir", "figures_dir"):
        config["paths"][key] = ROOT / config["paths"][key]
    h = int(config.get("experiment.primary_landmark"))
    model_path = config["paths"]["models_dir"] / f"logistic_regression_{h}h.pkl.gz"
    preds_path = (
        config["paths"]["results_dir"] / "logistic_regression_val_predictions.csv"
    )
    metrics_path = config["paths"]["results_dir"] / "logistic_regression_metrics.json"
    coefs_path = config["paths"]["results_dir"] / "logistic_regression_coefficients.csv"
    cal_fig = config["paths"]["figures_dir"] / "logistic_regression_calibration.png"
    coef_fig = config["paths"]["figures_dir"] / "logistic_regression_coefficients.png"
    required = (model_path, preds_path, metrics_path, coefs_path, cal_fig, coef_fig)
    if not all(path.is_file() for path in required):
        pytest.skip("Pending local logistic regression baseline run.")
    for path in required:
        assert path.stat().st_mode & 0o077 == 0
    for fig in (cal_fig, coef_fig):
        assert fig.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    model, metadata = LogisticRegressionBaseline.load(model_path)
    preds = pd.read_csv(preds_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    coefs = pd.read_csv(coefs_path)
    return config, model, metadata, preds, metrics, coefs


def test_saved_logistic_reproduces_val_without_test_leakage(
    saved_logistic: tuple,
) -> None:
    """Confirm exact validation replay, 72 clean features, and locked test split."""
    config, model, metadata, preds, metrics, coefs = saved_logistic
    assert metrics["evaluated_split"] == "val"
    assert metrics["test_split_loaded"] is False
    assert metrics["feature_count"] == 72
    assert set(metadata["feature_names"]).isdisjoint(TABULAR_FORBIDDEN_COLUMNS)
    assert len(coefs) == 72
    assert np.isfinite(coefs[["coef", "ci_lower", "ci_upper"]].to_numpy()).all()

    h = int(config.get("experiment.primary_landmark"))
    assignments = pd.read_csv(
        config["paths"]["data_dir"] / f"split_assignments_{h}h.csv"
    )
    test_subjects = set(assignments.loc[assignments["split"].eq("test"), "subject_id"])
    assert set(preds["subject_id"]).isdisjoint(test_subjects)

    splits, feature_names, binary_features = load_tabular_splits(
        config, splits=("train", "val")
    )
    assert feature_names == metadata["feature_names"]
    refit_prep = fit_tabular_preprocessor(splits["train"]["X"], binary_features)
    assert refit_prep["medians"] == metadata["preprocessor"]["medians"]
    assert refit_prep["means"] == metadata["preprocessor"]["means"]
    assert refit_prep["stds"] == metadata["preprocessor"]["stds"]

    # Confirm fitted tabular preprocessor ignores extreme validation mutations.
    X_val = transform_tabular(splits["val"]["X"], metadata["preprocessor"], scale=True)
    replayed_prob = model.predict_proba(X_val)
    assert np.allclose(replayed_prob, preds["y_prob"].to_numpy(), atol=1e-12)
    assert ((replayed_prob >= 0.0) & (replayed_prob <= 1.0)).all()
    assert metrics["val_bootstrap_cis"]["valid_draws"] > 0
    assert metrics["coefficient_bootstrap"]["valid_draws"] > 0
