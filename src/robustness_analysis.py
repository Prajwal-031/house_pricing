"""Robustness analysis across configurations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from src.evaluation import compute_regression_metrics
from src.modeling import build_knn_pipeline, build_linear_pipeline
from src.preprocessing import clean_data, get_xy, split_data
from src.utils import TARGET


def run_robustness_analysis(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate model robustness under varying configurations."""
    scenarios: dict[str, Any] = {}

    # Scenario 1: With feature engineering + StandardScaler
    df_fe = clean_data(raw_df, apply_feature_engineering=True)
    train, val, test = split_data(df_fe)
    X_train, y_train = get_xy(train)
    X_test, y_test = get_xy(test)

    for scaler in ("standard", "minmax"):
        linear_pipe = build_linear_pipeline("ridge", alpha=1.0, scaler=scaler)
        knn_pipe = build_knn_pipeline(n_neighbors=7, scaler=scaler)
        linear_pipe.fit(X_train, y_train)
        knn_pipe.fit(X_train, y_train)
        scenarios[f"fe_{scaler}"] = {
            "linear": compute_regression_metrics(
                y_test.values, linear_pipe.predict(X_test), n_features=20
            ),
            "knn": compute_regression_metrics(
                y_test.values, knn_pipe.predict(X_test), n_features=20
            ),
        }

    # Scenario 2: Without feature engineering
    df_no_fe = clean_data(raw_df, apply_feature_engineering=False)
    train2, _, test2 = split_data(df_no_fe)
    X_train2, y_train2 = get_xy(train2)
    X_test2, y_test2 = get_xy(test2)

    linear_no_fe = build_linear_pipeline("ridge", alpha=1.0, include_engineered=False)
    knn_no_fe = build_knn_pipeline(n_neighbors=7, include_engineered=False)
    linear_no_fe.fit(X_train2, y_train2)
    knn_no_fe.fit(X_train2, y_train2)
    scenarios["no_fe"] = {
        "linear": compute_regression_metrics(
            y_test2.values, linear_no_fe.predict(X_test2), n_features=17
        ),
        "knn": compute_regression_metrics(
            y_test2.values, knn_no_fe.predict(X_test2), n_features=17
        ),
    }

    # Scenario 3: Different K values
    k_results = {}
    for k in [3, 5, 7, 11, 15, 20, 30]:
        knn_k = build_knn_pipeline(n_neighbors=k)
        knn_k.fit(X_train, y_train)
        metrics = compute_regression_metrics(
            y_test.values, knn_k.predict(X_test), n_features=20
        )
        k_results[k] = metrics["RMSE"]
    scenarios["k_sensitivity"] = k_results

    # Scenario 4: Outlier sensitivity (remove IQR outliers on target)
    q1, q3 = df_fe[TARGET].quantile(0.25), df_fe[TARGET].quantile(0.75)
    iqr = q3 - q1
    mask = (df_fe[TARGET] >= q1 - 1.5 * iqr) & (df_fe[TARGET] <= q3 + 1.5 * iqr)
    df_no_outliers = df_fe[mask].reset_index(drop=True)
    train3, _, test3 = split_data(df_no_outliers)
    X_train3, y_train3 = get_xy(train3)
    X_test3, y_test3 = get_xy(test3)

    linear_clean = build_linear_pipeline("ridge", alpha=1.0)
    knn_clean = build_knn_pipeline(n_neighbors=7)
    linear_clean.fit(X_train3, y_train3)
    knn_clean.fit(X_train3, y_train3)
    scenarios["outliers_removed"] = {
        "linear": compute_regression_metrics(
            y_test3.values, linear_clean.predict(X_test3), n_features=20
        ),
        "knn": compute_regression_metrics(
            y_test3.values, knn_clean.predict(X_test3), n_features=20
        ),
        "rows_removed": int((~mask).sum()),
    }

    return scenarios
