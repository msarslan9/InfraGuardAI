"""Transparent baseline-deviation explanations (not causal attribution)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_baseline(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calculate robust median and MAD scale for each feature."""
    baseline: dict[str, dict[str, float]] = {}
    for column in features.columns:
        values = features[column].astype(float)
        median = float(values.median())
        mad = float((values - median).abs().median())
        # 1.4826 makes MAD comparable to standard deviation for normal data.
        scale = max(1.4826 * mad, float(values.std(ddof=0)) * 0.05, 1e-6)
        baseline[column] = {"median": median, "scale": scale}
    return baseline


def explain_row(
    row: pd.Series,
    baseline: dict[str, dict[str, float]],
    top_n: int = 3,
) -> list[dict[str, float | str]]:
    """Rank features by absolute robust deviation from training baseline."""
    contributions = []
    for feature, stats in baseline.items():
        deviation = (float(row[feature]) - stats["median"]) / stats["scale"]
        contributions.append(
            {
                "feature": feature,
                "value": round(float(row[feature]), 4),
                "baseline_median": round(stats["median"], 4),
                "robust_deviation": round(deviation, 3),
                "strength": round(abs(deviation), 3),
            }
        )
    contributions.sort(key=lambda item: float(item["strength"]), reverse=True)
    return contributions[: max(1, top_n)]
