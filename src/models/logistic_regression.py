"""Regularized logistic regression baseline for 28-day mortality prediction."""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..utils.storage import private_output
from .base import BaseModel


class LogisticRegressionBaseline(BaseModel):
    """L2-regularized logistic regression conforming to BaseModel."""

    def __init__(
        self,
        penalty: str = "l2",
        c_value: float = 1.0,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        class_weight: str | None = None,
        random_state: int = 42,
    ) -> None:
        """Initialize the scikit-learn estimator parameters."""
        self.penalty = penalty
        self.c_value = float(c_value)
        self.solver = solver
        self.max_iter = int(max_iter)
        self.class_weight = class_weight
        self.random_state = int(random_state)
        self.estimator = LogisticRegression(
            penalty=self.penalty,
            C=self.c_value,
            solver=self.solver,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> BaseModel:
        """Fit logistic regression weights on standardized training features."""
        self.estimator.fit(X, y)
        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return 1D predicted probabilities for the positive mortality class."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.estimator.predict_proba(X)[:, 1].astype(np.float64)

    @property
    def coefficients(self) -> np.ndarray:
        """Return the fitted 1D coefficient vector."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before reading coefficients.")
        return self.estimator.coef_.ravel().astype(np.float64)

    @property
    def intercept(self) -> float:
        """Return the fitted scalar intercept."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before reading intercept.")
        return float(self.estimator.intercept_[0])

    @property
    def n_iter(self) -> int:
        """Return the solver iteration count for convergence reporting."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before reading iterations.")
        return int(np.max(self.estimator.n_iter_))

    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        """Save the fitted model and optional metadata as owner-only gzip pickle."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save an unfitted model.")
        payload = {
            "model_class": "LogisticRegressionBaseline",
            "params": {
                "penalty": self.penalty,
                "c_value": self.c_value,
                "solver": self.solver,
                "max_iter": self.max_iter,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
            },
            "estimator": self.estimator,
            "metadata": metadata or {},
        }
        with private_output(path) as pending:
            with pending.open("wb") as handle, gzip.GzipFile(
                fileobj=handle, mode="wb", mtime=0
            ) as gz:
                pickle.dump(payload, gz, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> tuple[LogisticRegressionBaseline, dict[str, Any]]:
        """Load a saved LogisticRegressionBaseline and its metadata."""
        with gzip.open(path, "rb") as handle:
            payload = pickle.load(handle)
        if payload.get("model_class") != "LogisticRegressionBaseline":
            raise ValueError("Unexpected model checkpoint format.")
        model = cls(**payload["params"])
        model.estimator = payload["estimator"]
        model._is_fitted = True
        return model, dict(payload.get("metadata", {}))
