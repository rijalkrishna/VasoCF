"""Discrimination, calibration, and patient-level bootstrap evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute discrimination, calibration, and thresholded binary metrics.

    Args:
        y_true: Binary labels in {0, 1}.
        y_prob: Predicted positive-class probabilities in [0, 1].
        threshold: Probability cutoff for confusion-matrix summaries.

    Returns:
        Dictionary of sample counts, AUROC, AUPRC, Brier score, and rates.
    """
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if labels.ndim != 1 or probs.ndim != 1 or labels.shape != probs.shape:
        raise ValueError("y_true and y_prob must be matching 1D arrays.")
    if labels.size == 0 or not np.isfinite(probs).all():
        raise ValueError("Expected non-empty labels and finite probabilities.")
    if not np.isin(labels, (0, 1)).all() or not ((probs >= 0.0) & (probs <= 1.0)).all():
        raise ValueError("Labels must be binary and probabilities within [0, 1].")
    if np.unique(labels).size < 2:
        raise ValueError("Both outcome classes are required for AUROC and AUPRC.")

    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return {
        "n": int(labels.size),
        "events": int(labels.sum()),
        "event_rate": round(float(labels.mean()), 6),
        "auroc": round(float(roc_auc_score(labels, probs)), 6),
        "auprc": round(float(average_precision_score(labels, probs)), 6),
        "brier_score": round(float(brier_score_loss(labels, probs)), 6),
        "threshold": float(threshold),
        "sensitivity": round(float(sensitivity), 6),
        "specificity": round(float(specificity), 6),
        "ppv": round(float(ppv), 6),
        "npv": round(float(npv), 6),
    }


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width reliability-diagram bins and expected calibration error.

    Args:
        y_true: Binary labels in {0, 1}.
        y_prob: Predicted positive-class probabilities in [0, 1].
        n_bins: Number of equal-width probability bins across [0, 1].

    Returns:
        Dictionary with bin edges, per-bin summary records, ECE, and Brier score.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probs, edges[1:-1], right=False), 0, n_bins - 1)
    records: list[dict[str, float | int | None]] = []
    ece = 0.0
    total = float(labels.size)
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(probs[mask].mean())
            obs_rate = float(labels[mask].mean())
            ece += (count / total) * abs(obs_rate - mean_pred)
        else:
            mean_pred = None
            obs_rate = None
        records.append(
            {
                "bin": b,
                "low": round(float(edges[b]), 4),
                "high": round(float(edges[b + 1]), 4),
                "count": count,
                "mean_predicted": None if mean_pred is None else round(mean_pred, 6),
                "observed_rate": None if obs_rate is None else round(obs_rate, 6),
            }
        )
    return {
        "n_bins": int(n_bins),
        "ece": round(float(ece), 6),
        "brier_score": round(float(brier_score_loss(labels, probs)), 6),
        "bins": records,
    }


def _patient_index_groups(
    patient_ids: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Map each unique patient ID to its row indices for cluster resampling."""
    unique_ids = np.unique(patient_ids)
    sorter = np.argsort(patient_ids, kind="stable")
    sorted_ids = patient_ids[sorter]
    starts = np.searchsorted(sorted_ids, unique_ids, side="left")
    ends = np.searchsorted(sorted_ids, unique_ids, side="right")
    groups = [sorter[s:e] for s, e in zip(starts, ends)]
    return unique_ids, groups


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    n_samples: int = 1000,
    ci_alpha: float = 0.05,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute patient-level percentile bootstrap CIs for AUROC, AUPRC, and Brier.

    Args:
        y_true: Binary labels in {0, 1}.
        y_prob: Predicted probabilities in [0, 1].
        patient_ids: Patient identifier per row for cluster-level resampling.
        n_samples: Number of bootstrap iterations.
        ci_alpha: Two-sided alpha (0.05 yields a 95% confidence interval).
        random_seed: Seed for reproducible resampling.

    Returns:
        Dictionary containing percentile intervals and valid draw count.
    """
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    pids = np.asarray(patient_ids)
    if not (labels.shape == probs.shape == pids.shape) or labels.ndim != 1:
        raise ValueError("y_true, y_prob, and patient_ids must match in 1D shape.")
    if n_samples <= 0 or not 0 < ci_alpha < 1:
        raise ValueError("Invalid bootstrap n_samples or ci_alpha.")

    unique_ids, groups = _patient_index_groups(pids)
    n_patients = len(unique_ids)
    one_to_one = len(labels) == n_patients
    rng = np.random.default_rng(random_seed)

    aurocs: list[float] = []
    auprcs: list[float] = []
    briers: list[float] = []
    for _ in range(n_samples):
        chosen = rng.integers(0, n_patients, size=n_patients)
        if one_to_one:
            idx = chosen
        else:
            idx = np.concatenate([groups[i] for i in chosen])
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            continue
        p_b = probs[idx]
        aurocs.append(float(roc_auc_score(y_b, p_b)))
        auprcs.append(float(average_precision_score(y_b, p_b)))
        briers.append(float(brier_score_loss(y_b, p_b)))

    if not aurocs:
        raise ValueError("Bootstrap produced no valid two-class resamples.")
    low_pct = 100.0 * (ci_alpha / 2.0)
    high_pct = 100.0 * (1.0 - ci_alpha / 2.0)

    def _interval(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "lower": round(float(np.percentile(arr, low_pct)), 6),
            "upper": round(float(np.percentile(arr, high_pct)), 6),
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std(ddof=1)) if arr.size > 1 else 0.0, 6),
        }

    return {
        "n_samples": int(n_samples),
        "valid_draws": len(aurocs),
        "ci_level": round(1.0 - ci_alpha, 4),
        "auroc": _interval(aurocs),
        "auprc": _interval(auprcs),
        "brier_score": _interval(briers),
    }


def bootstrap_logistic_coefficients(
    X_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids: np.ndarray,
    feature_names: list[str],
    penalty: str = "l2",
    c_value: float = 1.0,
    solver: str = "lbfgs",
    max_iter: int = 1000,
    class_weight: str | None = None,
    n_samples: int = 1000,
    ci_alpha: float = 0.05,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate coefficient 95% CIs via patient-level bootstrap refits.

    Refits conditional on fixed training-set standardization so every bootstrap
    coefficient remains on the identical unit scale.

    Args:
        X_train: Standardized training feature matrix [N_train, F].
        y_train: Binary training labels [N_train].
        patient_ids: Patient identifier per training row.
        feature_names: Ordered feature names matching X_train columns.
        penalty: Regularization penalty.
        c_value: Selected inverse regularization strength C.
        solver: scikit-learn solver name.
        max_iter: Maximum solver iterations.
        class_weight: Optional class weighting mode.
        n_samples: Number of bootstrap refits.
        ci_alpha: Two-sided significance level.
        random_seed: Random seed for reproducible resampling.

    Returns:
        Sorted coefficient summary DataFrame and convergence metadata dict.
    """
    labels = np.asarray(y_train, dtype=np.int64)
    pids = np.asarray(patient_ids)
    if X_train.shape[0] != labels.size or X_train.shape[1] != len(feature_names):
        raise ValueError("Training matrix shape disagrees with labels or names.")

    base = LogisticRegression(
        penalty=penalty,
        C=c_value,
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_seed,
    )
    base.fit(X_train, labels)
    point_coef = base.coef_.ravel().astype(np.float64)

    unique_ids, groups = _patient_index_groups(pids)
    n_patients = len(unique_ids)
    one_to_one = len(labels) == n_patients
    rng = np.random.default_rng(random_seed)

    draws: list[np.ndarray] = []
    converged_draws = 0
    for _ in range(n_samples):
        chosen = rng.integers(0, n_patients, size=n_patients)
        idx = chosen if one_to_one else np.concatenate([groups[i] for i in chosen])
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            continue
        est = LogisticRegression(
            penalty=penalty,
            C=c_value,
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_seed,
        )
        est.fit(X_train[idx], y_b)
        if int(np.max(est.n_iter_)) < max_iter:
            converged_draws += 1
        draws.append(est.coef_.ravel().astype(np.float64))

    if not draws:
        raise ValueError("Coefficient bootstrap produced no valid resamples.")
    matrix = np.vstack(draws)
    low_pct = 100.0 * (ci_alpha / 2.0)
    high_pct = 100.0 * (1.0 - ci_alpha / 2.0)
    ci_low = np.percentile(matrix, low_pct, axis=0)
    ci_high = np.percentile(matrix, high_pct, axis=0)

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coef": point_coef,
            "boot_mean": matrix.mean(axis=0),
            "boot_std": matrix.std(axis=0, ddof=1) if matrix.shape[0] > 1 else 0.0,
            "ci_lower": ci_low,
            "ci_upper": ci_high,
            "odds_ratio": np.exp(point_coef),
            "or_ci_lower": np.exp(ci_low),
            "or_ci_upper": np.exp(ci_high),
            "abs_coef": np.abs(point_coef),
            "ci_excludes_zero": (ci_low > 0.0) | (ci_high < 0.0),
        }
    )
    df = df.sort_values("abs_coef", ascending=False, kind="stable").reset_index(
        drop=True
    )
    meta = {
        "n_samples": int(n_samples),
        "valid_draws": int(matrix.shape[0]),
        "converged_draws": int(converged_draws),
        "base_iterations": int(np.max(base.n_iter_)),
        "ci_level": round(1.0 - ci_alpha, 4),
        "conditional_on_train_scaling": True,
    }
    return df, meta
