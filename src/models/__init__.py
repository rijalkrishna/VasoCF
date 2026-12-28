"""Predictive model implementations and shared base interface."""

from .base import BaseModel
from .logistic_regression import LogisticRegressionBaseline

__all__ = ["BaseModel", "LogisticRegressionBaseline"]
