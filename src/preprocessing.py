"""Data cleaning and preprocessing pipelines."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.feature_engineering import add_engineered_features
from src.utils import (
    ALL_NUMERICAL,
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    TRAIN_SIZE,
    VAL_SIZE,
)


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute total_bedrooms missing values using median (robust to skew)."""
    result = df.copy()
    median_bedrooms = result["total_bedrooms"].median()
    result["total_bedrooms"] = result["total_bedrooms"].fillna(median_bedrooms)
    return result


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate records if present."""
    return df.drop_duplicates().reset_index(drop=True)


def detect_outliers_iqr(
    df: pd.DataFrame, columns: list[str] | None = None
) -> dict[str, dict[str, float | int]]:
    """Detect outliers using the IQR method."""
    columns = columns or NUMERICAL_FEATURES + [TARGET]
    summary = {}
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        summary[col] = {
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "count": int(mask.sum()),
            "percentage": float(mask.mean() * 100),
        }
    return summary


def detect_outliers_zscore(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    threshold: float = 3.0,
) -> dict[str, dict[str, float | int]]:
    """Detect outliers using Z-score method."""
    columns = columns or NUMERICAL_FEATURES + [TARGET]
    summary = {}
    for col in columns:
        z = np.abs((df[col] - df[col].mean()) / df[col].std(ddof=0))
        mask = z > threshold
        summary[col] = {
            "threshold": threshold,
            "count": int(mask.sum()),
            "percentage": float(mask.mean() * 100),
        }
    return summary


def clean_data(
    df: pd.DataFrame, apply_feature_engineering: bool = True
) -> pd.DataFrame:
    """Full cleaning pipeline: impute, deduplicate, optionally engineer features."""
    result = impute_missing_values(df)
    result = remove_duplicates(result)
    if apply_feature_engineering:
        result = add_engineered_features(result)
    return result


def build_preprocessor(
    scaler: Literal["standard", "minmax"] = "standard",
    include_engineered: bool = True,
) -> ColumnTransformer:
    """Build ColumnTransformer preprocessing pipeline."""
    numeric_cols = ALL_NUMERICAL if include_engineered else NUMERICAL_FEATURES
    scaler_cls = StandardScaler if scaler == "standard" else MinMaxScaler

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler_cls()),
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train (70%), validation (15%), test (15%) sets."""
    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_SIZE), random_state=RANDOM_STATE
    )
    relative_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    val_df, test_df = train_test_split(
        temp_df, test_size=relative_test, random_state=RANDOM_STATE
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y
