"""Abstract interface shared by tabular and sequence mortality models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Common contract for training, inference, and checkpoint persistence."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> BaseModel:
        """Fit model parameters on training data only."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted positive-class probabilities in [0, 1]."""

    @abstractmethod
    def save(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        """Persist model weights and optional preprocessing metadata."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> tuple[BaseModel, dict[str, Any]]:
        """Restore a saved model and its metadata dictionary."""
