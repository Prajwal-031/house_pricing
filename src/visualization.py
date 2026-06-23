"""Visualization suite for housing valuation research."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

from src.utils import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    NUMERICAL_FEATURES,
    TARGET,
)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def _savefig(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()


def plot_univariate(df: pd.DataFrame) -> None:
    """Histograms, KDE, and boxplots for numerical features."""
    features = NUMERICAL_FEATURES + [TARGET]
    fig, axes = plt.subplots(len(features), 3, figsize=(18, 4 * len(features)))
    for i, col in enumerate(features):
        sns.histplot(df[col], kde=True, ax=axes[i, 0], color="steelblue")
        axes[i, 0].set_title(f"Histogram: {col}")
        sns.kdeplot(df[col], ax=axes[i, 1], fill=True, color="coral")
        axes[i, 1].set_title(f"KDE: {col}")
        sns.boxplot(x=df[col], ax=axes[i, 2], color="lightgreen")
        axes[i, 2].set_title(f"Boxplot: {col}")
    _savefig("01_univariate_analysis.png")


def plot_bivariate(df: pd.DataFrame) -> None:
    """Feature vs target scatterplots."""
    n = len(NUMERICAL_FEATURES)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    for i, col in enumerate(NUMERICAL_FEATURES):
        axes[i].scatter(df[col], df[TARGET], alpha=0.3, s=8, c="steelblue")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel(TARGET)
        axes[i].set_title(f"{col} vs {TARGET}")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    _savefig("02_bivariate_scatterplots.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap of all numerical features."""
    corr = df[NUMERICAL_FEATURES + [TARGET]].corr()
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        mask=mask,
        linewidths=0.5,
    )
    plt.title("Feature Correlation Heatmap")
    _savefig("03_correlation_heatmap.png")
    return corr


def plot_geographic_map(df: pd.DataFrame) -> None:
    """Latitude vs longitude colored by median house value."""
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        df["longitude"],
        df["latitude"],
        c=df[TARGET],
        cmap="viridis",
        alpha=0.6,
        s=10,
    )
    plt.colorbar(scatter, label="Median House Value ($)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Geographic Distribution of California Housing Values")
    _savefig("04_geographic_housing_map.png")


def plot_pairplot(df: pd.DataFrame) -> None:
    """Pairplot for key features."""
    subset = df[
        ["median_income", "housing_median_age", "latitude", "longitude", TARGET]
    ].sample(min(2000, len(df)), random_state=42)
    g = sns.pairplot(subset, diag_kind="kde", corner=True, plot_kws={"alpha": 0.4, "s": 10})
    g.fig.suptitle("Multivariate Pairplot", y=1.02)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    g.savefig(FIGURES_DIR / "05_pairplot.png", dpi=120, bbox_inches="tight")
    plt.close("all")


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred_linear: np.ndarray,
    y_pred_knn: np.ndarray,
) -> None:
    """Actual vs predicted for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, y_pred, title in zip(
        axes,
        [y_pred_linear, y_pred_knn],
        ["Linear Regression (Macro Hedonic)", "KNN (Hyper-Local Comps)"],
    ):
        ax.scatter(y_true, y_pred, alpha=0.3, s=10, c="steelblue")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=2)
        ax.set_xlabel("Actual Price ($)")
        ax.set_ylabel("Predicted Price ($)")
        ax.set_title(title)
    _savefig("06_actual_vs_predicted.png")


def plot_residuals(
    y_true: np.ndarray,
    y_pred_linear: np.ndarray,
    y_pred_knn: np.ndarray,
) -> None:
    """Residual plots for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, y_pred, title in zip(
        axes,
        [y_pred_linear, y_pred_knn],
        ["Linear Regression Residuals", "KNN Residuals"],
    ):
        residuals = y_true - y_pred
        ax.scatter(y_pred, residuals, alpha=0.3, s=10, c="coral")
        ax.axhline(0, color="black", linestyle="--")
        ax.set_xlabel("Predicted Price ($)")
        ax.set_ylabel("Residual ($)")
        ax.set_title(title)
    _savefig("07_residual_plots.png")


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred_linear: np.ndarray,
    y_pred_knn: np.ndarray,
) -> None:
    """Error distribution comparison."""
    err_linear = y_true - y_pred_linear
    err_knn = y_true - y_pred_knn
    plt.figure(figsize=(10, 6))
    sns.kdeplot(err_linear, label="Linear Regression", fill=True, alpha=0.4)
    sns.kdeplot(err_knn, label="KNN Regression", fill=True, alpha=0.4)
    plt.axvline(0, color="black", linestyle="--")
    plt.xlabel("Prediction Error ($)")
    plt.ylabel("Density")
    plt.title("Prediction Error Distribution")
    plt.legend()
    _savefig("08_error_distribution.png")


def plot_k_optimization(k_values: dict[int, float]) -> None:
    """K optimization curve."""
    ks = sorted(k_values.keys())
    rmses = [k_values[k] for k in ks]
    plt.figure(figsize=(10, 6))
    plt.plot(ks, rmses, "o-", color="steelblue", linewidth=2, markersize=8)
    best_k = min(k_values, key=k_values.get)
    plt.axvline(best_k, color="red", linestyle="--", label=f"Best K={best_k}")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("RMSE ($)")
    plt.title("KNN Hyperparameter Optimization: K vs RMSE")
    plt.legend()
    _savefig("09_k_optimization_curve.png")


def plot_cv_comparison(cv_linear: dict, cv_knn: dict) -> None:
    """Cross-validation performance comparison."""
    metrics = ["mean_MAE", "mean_RMSE", "mean_R2"]
    labels = ["MAE", "RMSE", "R²"]
    x = np.arange(len(metrics))
    width = 0.35

    linear_vals = [cv_linear[m] for m in metrics]
    knn_vals = [cv_knn[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, linear_vals, width, label="Linear Regression", color="steelblue")
    ax.bar(x + width / 2, knn_vals, width, label="KNN Regression", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Cross-Validation Performance Comparison")
    ax.legend()

    for i, (lv, kv) in enumerate(zip(linear_vals, knn_vals)):
        ax.text(i - width / 2, lv, f"{lv:.0f}" if i < 2 else f"{lv:.3f}",
                ha="center", va="bottom", fontsize=9)
        ax.text(i + width / 2, kv, f"{kv:.0f}" if i < 2 else f"{kv:.3f}",
                ha="center", va="bottom", fontsize=9)
    _savefig("10_cv_performance_comparison.png")


def plot_model_comparison(metrics_linear: dict, metrics_knn: dict) -> None:
    """Bar chart comparing test set metrics."""
    keys = ["MAE", "RMSE", "R2", "Adjusted_R2", "MAPE"]
    linear_vals = [metrics_linear[k] for k in keys]
    knn_vals = [metrics_knn[k] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    error_keys = ["MAE", "RMSE", "MAPE"]
    x = np.arange(len(error_keys))
    width = 0.35
    axes[0].bar(x - width / 2, [metrics_linear[k] for k in error_keys], width,
                label="Linear", color="steelblue")
    axes[0].bar(x + width / 2, [metrics_knn[k] for k in error_keys], width,
                label="KNN", color="coral")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(error_keys)
    axes[0].set_title("Error Metrics (Lower is Better)")
    axes[0].legend()

    r2_keys = ["R2", "Adjusted_R2"]
    x2 = np.arange(len(r2_keys))
    axes[1].bar(x2 - width / 2, [metrics_linear[k] for k in r2_keys], width,
                label="Linear", color="steelblue")
    axes[1].bar(x2 + width / 2, [metrics_knn[k] for k in r2_keys], width,
                label="KNN", color="coral")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(r2_keys)
    axes[1].set_title("Goodness-of-Fit (Higher is Better)")
    axes[1].legend()
    _savefig("11_model_performance_comparison.png")


def plot_geographic_error_map(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred_linear: np.ndarray,
    y_pred_knn: np.ndarray,
) -> None:
    """Geographic map of prediction errors."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, y_pred, title in zip(
        axes,
        [y_pred_linear, y_pred_knn],
        ["Linear Regression Error Map", "KNN Error Map"],
    ):
        errors = np.abs(y_true - y_pred)
        sc = ax.scatter(
            test_df["longitude"],
            test_df["latitude"],
            c=errors,
            cmap="YlOrRd",
            alpha=0.7,
            s=15,
        )
        plt.colorbar(sc, ax=ax, label="Absolute Error ($)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(title)
    _savefig("12_geographic_error_map.png")


def plot_coastal_vs_inland(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred_linear: np.ndarray,
    y_pred_knn: np.ndarray,
) -> None:
    """Coastal vs inland error comparison."""
    coastal = test_df["ocean_proximity"].isin(
        ["NEAR BAY", "NEAR OCEAN", "<1H OCEAN"]
    )
    inland = ~coastal

    groups = {
        "Coastal - Linear": np.abs(y_true[coastal] - y_pred_linear[coastal]),
        "Coastal - KNN": np.abs(y_true[coastal] - y_pred_knn[coastal]),
        "Inland - Linear": np.abs(y_true[inland] - y_pred_linear[inland]),
        "Inland - KNN": np.abs(y_true[inland] - y_pred_knn[inland]),
    }

    plt.figure(figsize=(10, 6))
    data = [groups[k] for k in groups]
    bp = plt.boxplot(data, labels=list(groups.keys()), patch_artist=True)
    colors = ["steelblue", "coral", "steelblue", "coral"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    plt.ylabel("Absolute Error ($)")
    plt.title("Coastal vs Inland Prediction Error Comparison")
    plt.xticks(rotation=15)
    _savefig("13_coastal_vs_inland_error.png")


def plot_feature_importance_linear(coef_df: pd.DataFrame) -> None:
    """Bar chart of linear regression coefficients."""
    top = coef_df.head(15)
    plt.figure(figsize=(10, 8))
    colors = ["green" if c > 0 else "red" for c in top["coefficient"]]
    plt.barh(top["feature"], top["coefficient"], color=colors, alpha=0.7)
    plt.xlabel("Coefficient Value")
    plt.title("Linear Regression Feature Coefficients (Top 15)")
    plt.gca().invert_yaxis()
    _savefig("14_linear_coefficients.png")


def plot_permutation_importance_knn(
    pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Permutation importance for KNN model (raw input features)."""
    result = permutation_importance(
        pipeline, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    feature_names = list(X_test.columns)
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    top = imp_df.head(15)
    plt.figure(figsize=(10, 8))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
             color="coral", alpha=0.7)
    plt.xlabel("Permutation Importance")
    plt.title("KNN Permutation Feature Importance (Top 15)")
    plt.gca().invert_yaxis()
    _savefig("15_knn_permutation_importance.png")
    return imp_df


def plot_scaler_comparison(scaler_results: dict) -> None:
    """Compare StandardScaler vs MinMaxScaler."""
    scalers = list(scaler_results.keys())
    linear_rmse = [scaler_results[s]["linear"]["RMSE"] for s in scalers]
    knn_rmse = [scaler_results[s]["knn"]["RMSE"] for s in scalers]

    x = np.arange(len(scalers))
    width = 0.35
    plt.figure(figsize=(8, 6))
    plt.bar(x - width / 2, linear_rmse, width, label="Linear", color="steelblue")
    plt.bar(x + width / 2, knn_rmse, width, label="KNN", color="coral")
    plt.xticks(x, scalers)
    plt.ylabel("RMSE ($)")
    plt.title("Scaler Comparison: StandardScaler vs MinMaxScaler")
    plt.legend()
    _savefig("16_scaler_comparison.png")


def run_eda_plots(df: pd.DataFrame) -> pd.DataFrame:
    """Run all EDA visualizations."""
    plot_univariate(df)
    plot_bivariate(df)
    corr = plot_correlation_heatmap(df)
    plot_geographic_map(df)
    plot_pairplot(df)
    return corr
