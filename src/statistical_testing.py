"""Statistical significance testing."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def paired_ttest_rmse(
    rmse_linear: list[float],
    rmse_knn: list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Paired t-test comparing fold-by-fold RMSE between models.

    H0: No significant difference in predictive performance.
    H1: Models differ significantly in RMSE.
    """
    linear = np.array(rmse_linear)
    knn = np.array(rmse_knn)
    differences = linear - knn

    t_stat, p_value = stats.ttest_rel(linear, knn)
    cohens_d = differences.mean() / differences.std(ddof=1) if differences.std(ddof=1) > 0 else 0.0

    significant = p_value < alpha
    better_model = "KNN" if knn.mean() < linear.mean() else "Linear Regression"
    practical_diff = abs(linear.mean() - knn.mean())

    interpretation = []
    if significant:
        interpretation.append(
            f"Reject H0 at α={alpha}: statistically significant difference detected "
            f"(p={p_value:.6f})."
        )
        interpretation.append(
            f"{better_model} achieves lower mean RMSE "
            f"(Linear: ${linear.mean():,.0f}, KNN: ${knn.mean():,.0f})."
        )
    else:
        interpretation.append(
            f"Fail to reject H0 at α={alpha}: no statistically significant "
            f"difference (p={p_value:.6f})."
        )

    if abs(cohens_d) >= 0.8:
        effect = "large"
    elif abs(cohens_d) >= 0.5:
        effect = "medium"
    elif abs(cohens_d) >= 0.2:
        effect = "small"
    else:
        effect = "negligible"

    interpretation.append(
        f"Cohen's d = {cohens_d:.4f} ({effect} effect size). "
        f"Practical RMSE difference: ${practical_diff:,.0f}."
    )

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "alpha": alpha,
        "significant": significant,
        "reject_h0": significant,
        "cohens_d": float(cohens_d),
        "effect_size": effect,
        "mean_rmse_linear": float(linear.mean()),
        "mean_rmse_knn": float(knn.mean()),
        "rmse_difference": float(practical_diff),
        "better_model": better_model,
        "interpretation": interpretation,
    }
