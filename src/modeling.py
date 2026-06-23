"""Model training, hyperparameter tuning, and persistence."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor
from src.utils import MODELS_DIR, RANDOM_STATE


def build_linear_pipeline(
    model_type: Literal["linear", "ridge", "lasso"] = "linear",
    alpha: float = 1.0,
    scaler: str = "standard",
    include_engineered: bool = True,
) -> Pipeline:
    """Build linear model pipeline (Macro Hedonic Pricing)."""
    if model_type == "ridge":
        estimator = Ridge(alpha=alpha)
    elif model_type == "lasso":
        estimator = Lasso(alpha=alpha, max_iter=50000)
    else:
        estimator = LinearRegression()

    return Pipeline([
        ("preprocessor", build_preprocessor(scaler, include_engineered)),
        ("model", estimator),
    ])


def build_knn_pipeline(
    n_neighbors: int = 5,
    metric: str = "minkowski",
    weights: str = "uniform",
    scaler: str = "standard",
    include_engineered: bool = True,
) -> Pipeline:
    """Build KNN pipeline (Hyper-Local Comparable Sales)."""
    return Pipeline([
        ("preprocessor", build_preprocessor(scaler, include_engineered)),
        (
            "model",
            KNeighborsRegressor(
                n_neighbors=n_neighbors,
                metric=metric,
                weights=weights,
                n_jobs=-1,
            ),
        ),
    ])


def tune_linear_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scaler: str = "standard",
) -> dict[str, Any]:
    """Grid search over Linear, Ridge, and Lasso regressions."""
    param_grids = {
        "linear": {"model__alpha": [0.0]},
        "ridge": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "lasso": {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
    }

    best_overall = None
    results = {}

    for model_type in ("linear", "ridge", "lasso"):
        if model_type == "linear":
            pipe = build_linear_pipeline("linear", scaler=scaler)
            grid_params = {}
        else:
            pipe = build_linear_pipeline(model_type, scaler=scaler)
            grid_params = param_grids[model_type]

        if grid_params:
            search = GridSearchCV(
                pipe,
                grid_params,
                cv=5,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            results[model_type] = {
                "best_params": search.best_params_,
                "best_score": float(-search.best_score_),
                "best_estimator": search.best_estimator_,
            }
        else:
            pipe.fit(X_train, y_train)
            from sklearn.metrics import mean_squared_error
            y_pred = pipe.predict(X_train)
            rmse = float(np.sqrt(mean_squared_error(y_train, y_pred)))
            results[model_type] = {
                "best_params": {},
                "best_score": rmse,
                "best_estimator": pipe,
            }

        if best_overall is None or results[model_type]["best_score"] < best_overall["best_score"]:
            best_overall = {"model_type": model_type, **results[model_type]}

    return {"models": results, "best": best_overall}


def tune_knn_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scaler: str = "standard",
) -> dict[str, Any]:
    """Grid search KNN hyperparameters."""
    pipe = build_knn_pipeline(scaler=scaler)
    param_grid = {
        "model__n_neighbors": [3, 5, 7, 9, 11, 15, 20],
        "model__metric": ["euclidean", "manhattan"],
        "model__weights": ["uniform", "distance"],
    }
    search = GridSearchCV(
        pipe,
        param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return {
        "best_params": search.best_params_,
        "best_score": float(-search.best_score_),
        "best_estimator": search.best_estimator_,
        "cv_results": search.cv_results_,
    }


def measure_computational_performance(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> dict[str, float]:
    """Measure training time, prediction time, and peak memory usage."""
    tracemalloc.start()
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    start = time.perf_counter()
    _ = pipeline.predict(X_test)
    predict_time = time.perf_counter() - start

    return {
        "train_time_sec": train_time,
        "predict_time_sec": predict_time,
        "peak_memory_mb": peak / (1024 * 1024),
    }


def save_models(
    linear_pipeline: Pipeline,
    knn_pipeline: Pipeline,
) -> None:
    """Persist best models using joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(linear_pipeline, MODELS_DIR / "best_linear_model.joblib")
    joblib.dump(knn_pipeline, MODELS_DIR / "best_knn_model.joblib")
    joblib.dump(
        linear_pipeline.named_steps["preprocessor"],
        MODELS_DIR / "preprocessor.joblib",
    )


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Extract feature names after preprocessing."""
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def get_linear_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Extract linear regression coefficients with feature names."""
    model = pipeline.named_steps["model"]
    feature_names = get_feature_names(pipeline)
    coefs = model.coef_
    return pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    }).sort_values("abs_coefficient", ascending=False)
