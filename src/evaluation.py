"""Model evaluation metrics and cross-validation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import RepeatedKFold, cross_validate

from src.utils import CV_FOLDS, CV_REPEATS, RANDOM_STATE


def adjusted_r2(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> float:
    """Compute adjusted R-squared."""
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    if n <= n_features + 1:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - n_features - 1)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int = 1,
) -> dict[str, float]:
    """Compute full regression metric suite."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    adj_r2 = adjusted_r2(y_true, y_pred, n_features)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Adjusted_R2": adj_r2,
        "MAPE": mape,
    }


def evaluate_baseline(y_train: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    """Train DummyRegressor (mean strategy) as baseline benchmark."""
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    y_pred = dummy.predict(np.zeros((len(y_test), 1)))
    return compute_regression_metrics(y_test, y_pred, n_features=0)


def run_repeated_cv(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Run Repeated K-Fold cross-validation."""
    cv = RepeatedKFold(
        n_splits=CV_FOLDS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    results = cross_validate(
        pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False
    )
    return {
        "mean_MAE": float(-results["test_mae"].mean()),
        "std_MAE": float(results["test_mae"].std()),
        "mean_RMSE": float(-results["test_rmse"].mean()),
        "std_RMSE": float(results["test_rmse"].std()),
        "mean_R2": float(results["test_r2"].mean()),
        "std_R2": float(results["test_r2"].std()),
        "fold_rmse": (-results["test_rmse"]).tolist(),
    }


def get_cv_fold_rmse(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> list[float]:
    """Extract fold-by-fold RMSE for statistical testing."""
    cv = RepeatedKFold(
        n_splits=CV_FOLDS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )
    rmse_scores = []
    for train_idx, test_idx in cv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
    return rmse_scores
