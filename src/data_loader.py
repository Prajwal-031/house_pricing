"""Data loading and data quality reporting."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.utils import CATEGORICAL_FEATURES, DATA_PATH, NUMERICAL_FEATURES, RESULTS_DIR, TARGET


def load_housing_data(path: str | None = None) -> pd.DataFrame:
    """Load the California housing dataset."""
    return pd.read_csv(path or DATA_PATH)


def _iqr_outlier_count(series: pd.Series) -> int:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum())


def _zscore_outlier_count(series: pd.Series, threshold: float = 3.0) -> int:
    z = np.abs((series - series.mean()) / series.std(ddof=0))
    return int((z > threshold).sum())


def generate_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive data quality report."""
    report: dict[str, Any] = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "feature_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).round(4).to_dict(),
        "duplicate_records": int(df.duplicated().sum()),
        "unique_values": {col: int(df[col].nunique()) for col in df.columns},
        "outlier_summary_iqr": {
            col: _iqr_outlier_count(df[col]) for col in NUMERICAL_FEATURES
        },
        "outlier_summary_zscore": {
            col: _zscore_outlier_count(df[col]) for col in NUMERICAL_FEATURES
        },
        "target_statistics": df[TARGET].describe().to_dict(),
        "categorical_distribution": {
            col: df[col].value_counts().to_dict() for col in CATEGORICAL_FEATURES
        },
    }

    observations = [
        f"Dataset contains {report['shape']['rows']:,} records across "
        f"{report['shape']['columns']} features.",
        f"Only 'total_bedrooms' has missing values "
        f"({report['missing_values']['total_bedrooms']} rows, "
        f"{report['missing_percentage']['total_bedrooms']:.2f}%).",
        f"Duplicate records: {report['duplicate_records']}.",
        f"Target '{TARGET}' ranges from "
        f"${report['target_statistics']['min']:,.0f} to "
        f"${report['target_statistics']['max']:,.0f} "
        f"(mean ${report['target_statistics']['mean']:,.0f}).",
        "Values capped at $500,001 indicate censored luxury properties "
        "representing genuine high-end market behavior.",
        f"Geographic coverage spans longitude "
        f"[{df['longitude'].min():.2f}, {df['longitude'].max():.2f}] and "
        f"latitude [{df['latitude'].min():.2f}, {df['latitude'].max():.2f}].",
    ]
    report["observations"] = observations
    return report


def save_data_quality_report(report: dict[str, Any]) -> None:
    """Persist data quality report as JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "data_quality_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
