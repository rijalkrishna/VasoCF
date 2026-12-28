"""Train and evaluate the regularized logistic regression baseline on validation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..evaluation import (
    binary_classification_metrics,
    bootstrap_logistic_coefficients,
    bootstrap_metric_cis,
    calibration_bins,
)
from ..models import LogisticRegressionBaseline
from ..preprocessing.cohort import CohortError
from ..preprocessing.tabular import (
    fit_tabular_preprocessor,
    load_tabular_splits,
    transform_tabular,
)
from ..reporting.figures import plot_calibration_curve, plot_feature_importance
from ..utils import Config, ExperimentLogger
from ..utils.storage import private_output


def train_logistic_baseline(
    config: Config,
    logger: ExperimentLogger,
) -> dict[str, Any]:
    """Tune, evaluate, bootstrap, and save the validation-only logistic baseline.

    Args:
        config: Validated configuration containing paths, model, and eval settings.
        logger: Structured experiment logger (aggregate metrics only).

    Returns:
        Metrics summary dictionary written to results/logistic_regression_metrics.json.
    """
    landmark = int(config.get("experiment.primary_landmark"))
    models_dir = Path(config.get("paths.models_dir"))
    results_dir = Path(config.get("paths.results_dir"))
    figures_dir = Path(config.get("paths.figures_dir"))

    lr_cfg = config.get("model.logistic_regression")
    penalty = lr_cfg["penalty"]
    c_grid = [float(c) for c in lr_cfg["c_grid"]]
    solver = lr_cfg["solver"]
    max_iter = int(lr_cfg["max_iter"])
    class_weight = lr_cfg["class_weight"]
    seed = int(config.get("experiment.random_seed"))

    boot_samples = int(config.get("evaluation.bootstrap.n_samples"))
    ci_alpha = float(config.get("evaluation.bootstrap.ci_alpha"))
    boot_seed = int(config.get("evaluation.bootstrap.random_seed"))
    n_bins = int(config.get("evaluation.calibration.n_bins"))

    # Load train and val only; held-out test remains locked for final evaluation.
    splits, feature_names, binary_features = load_tabular_splits(
        config, splits=("train", "val")
    )
    train_data = splits["train"]
    val_data = splits["val"]

    preprocessor = fit_tabular_preprocessor(train_data["X"], binary_features)
    X_train = transform_tabular(train_data["X"], preprocessor, scale=True)
    X_val = transform_tabular(val_data["X"], preprocessor, scale=True)
    y_train = train_data["y"]
    y_val = val_data["y"]

    logger.info(
        f"Prepared tabular features: train={X_train.shape}, val={X_val.shape} "
        f"(continuous={len(preprocessor['continuous_features'])}, "
        f"binary={len(preprocessor['binary_features'])})."
    )

    tuning_results: list[dict[str, Any]] = []
    best_model: LogisticRegressionBaseline | None = None
    best_key: tuple[float, float, float] | None = None
    best_val_prob = None
    best_train_metrics: dict[str, Any] = {}
    best_val_metrics: dict[str, Any] = {}

    for c_value in c_grid:
        model = LogisticRegressionBaseline(
            penalty=penalty,
            c_value=c_value,
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        train_prob = model.predict_proba(X_train)
        val_prob = model.predict_proba(X_val)
        train_metrics = binary_classification_metrics(y_train, train_prob)
        val_metrics = binary_classification_metrics(y_val, val_prob)
        entry = {
            "c_value": c_value,
            "train_auroc": train_metrics["auroc"],
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
            "val_brier_score": val_metrics["brier_score"],
            "n_iter": model.n_iter,
            "converged": bool(model.n_iter < max_iter),
        }
        tuning_results.append(entry)
        logger.info(
            f"C={c_value:g} — train AUROC={train_metrics['auroc']:.4f}, "
            f"val AUROC={val_metrics['auroc']:.4f}, "
            f"val AUPRC={val_metrics['auprc']:.4f}, "
            f"val Brier={val_metrics['brier_score']:.4f}, "
            f"iter={model.n_iter}."
        )
        # Prefer higher validation AUROC, then lower Brier, then stronger penalty.
        key = (val_metrics["auroc"], -val_metrics["brier_score"], -c_value)
        if best_key is None or key > best_key:
            best_key = key
            best_model = model
            best_val_prob = val_prob
            best_train_metrics = train_metrics
            best_val_metrics = val_metrics

    assert best_model is not None and best_val_prob is not None
    logger.info(
        f"Selected C={best_model.c_value:g} "
        f"(val AUROC={best_val_metrics['auroc']:.4f})."
    )

    val_cis = bootstrap_metric_cis(
        y_val,
        best_val_prob,
        val_data["subject_ids"],
        n_samples=boot_samples,
        ci_alpha=ci_alpha,
        random_seed=boot_seed,
    )
    calibration = calibration_bins(y_val, best_val_prob, n_bins=n_bins)

    support_mask = val_data["sofa_threshold_supported"]
    sofa_subgroups: dict[str, Any] = {}
    for label, mask in (("supported", support_mask), ("unresolved", ~support_mask)):
        if np.unique(y_val[mask]).size == 2:
            sofa_subgroups[label] = binary_classification_metrics(
                y_val[mask], best_val_prob[mask]
            )

    logger.info(
        f"Computing {boot_samples} patient-level bootstrap refits for coefficients."
    )
    coef_df, coef_meta = bootstrap_logistic_coefficients(
        X_train,
        y_train,
        train_data["subject_ids"],
        feature_names,
        penalty=penalty,
        c_value=best_model.c_value,
        solver=solver,
        max_iter=max_iter,
        class_weight=class_weight,
        n_samples=boot_samples,
        ci_alpha=ci_alpha,
        random_seed=boot_seed,
    )

    metrics_report: dict[str, Any] = {
        "model": "logistic_regression",
        "landmark_hours": landmark,
        "evaluated_split": "val",
        "test_split_loaded": False,
        "derived_build": config.expected_derived_build(),
        "source_datasets": config.get("database.datasets"),
        "feature_count": len(feature_names),
        "continuous_feature_count": len(preprocessor["continuous_features"]),
        "binary_feature_count": len(preprocessor["binary_features"]),
        "zero_std_features": preprocessor["zero_std_features"],
        "aggregation_scope": preprocessor["aggregation_scope"],
        "best_params": {
            "penalty": penalty,
            "c_value": best_model.c_value,
            "solver": solver,
            "max_iter": max_iter,
            "class_weight": class_weight,
            "random_state": seed,
            "intercept": round(best_model.intercept, 6),
            "n_iter": best_model.n_iter,
            "converged": bool(best_model.n_iter < max_iter),
        },
        "tuning_results": tuning_results,
        "train_metrics": best_train_metrics,
        "val_metrics": best_val_metrics,
        "val_bootstrap_cis": val_cis,
        "val_calibration": calibration,
        "val_by_sofa_support": sofa_subgroups,
        "coefficient_bootstrap": coef_meta,
        "top_10_coefficients": [
            {
                "feature": row["feature"],
                "coef": round(float(row["coef"]), 6),
                "ci_lower": round(float(row["ci_lower"]), 6),
                "ci_upper": round(float(row["ci_upper"]), 6),
                "odds_ratio": round(float(row["odds_ratio"]), 4),
                "ci_excludes_zero": bool(row["ci_excludes_zero"]),
            }
            for _, row in coef_df.head(10).iterrows()
        ],
        "features": feature_names,
    }

    model_path = models_dir / f"logistic_regression_{landmark}h.pkl.gz"
    preds_path = results_dir / "logistic_regression_val_predictions.csv"
    metrics_path = results_dir / "logistic_regression_metrics.json"
    coefs_path = results_dir / "logistic_regression_coefficients.csv"
    cal_fig = figures_dir / "logistic_regression_calibration.png"
    coef_fig = figures_dir / "logistic_regression_coefficients.png"

    best_model.save(
        model_path,
        metadata={
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "best_params": metrics_report["best_params"],
            "derived_build": config.expected_derived_build(),
            "landmark_hours": landmark,
        },
    )
    preds_df = pd.DataFrame(
        {
            "stay_id": val_data["stay_ids"],
            "subject_id": val_data["subject_ids"],
            "y_true": y_val,
            "y_prob": best_val_prob,
            "sofa_threshold_supported": support_mask,
        }
    )
    with (
        private_output(preds_path) as preds_out,
        private_output(metrics_path) as metrics_out,
        private_output(coefs_path) as coefs_out,
        private_output(cal_fig) as cal_out,
        private_output(coef_fig) as coef_out,
    ):
        preds_df.to_csv(preds_out, index=False)
        coef_df.to_csv(coefs_out, index=False)
        plot_calibration_curve(
            calibration,
            best_val_prob,
            "Logistic Regression",
            best_val_metrics["auroc"],
            best_val_metrics["brier_score"],
            cal_out,
        )
        plot_feature_importance(coef_df, "Logistic Regression", coef_out, top_k=20)
        metrics_out.write_text(
            json.dumps(metrics_report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    logger.info(
        f"Validation AUROC={best_val_metrics['auroc']:.4f} "
        f"(95% CI {val_cis['auroc']['lower']:.4f}-{val_cis['auroc']['upper']:.4f}), "
        f"AUPRC={best_val_metrics['auprc']:.4f} "
        f"(95% CI {val_cis['auprc']['lower']:.4f}-{val_cis['auprc']['upper']:.4f}), "
        f"Brier={best_val_metrics['brier_score']:.4f}, "
        f"ECE={calibration['ece']:.4f}."
    )
    return metrics_report


def main() -> int:
    """Parse CLI arguments and run the logistic regression baseline offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = Config(args.config)
        logger = ExperimentLogger(
            "logistic_regression_baseline",
            log_dir=Path(config.get("logging.log_file")).parent,
        )
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        logging.error("%s", error)
        return 1

    try:
        train_logistic_baseline(config, logger)
    except CohortError as error:
        logger.error(str(error))
        return 1
    except Exception as error:
        logger.error(
            f"Logistic regression baseline failed ({type(error).__name__}). "
            "Check preprocessed artifacts and configuration."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
