"""Leakage-aware feature engineering for hourly energy readings."""

from __future__ import annotations

import pandas as pd

from infraguard.config import FEATURE_COLUMNS
from infraguard.data import validate_raw_data


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create model features using only current and past observations.

    Rolling statistics and lag values are calculated independently per site.
    The synthetic label column, if present, is deliberately ignored.
    """
    clean = validate_raw_data(data)
    clean = clean.sort_values(["site_id", "timestamp"]).copy()

    clean["hour"] = clean["timestamp"].dt.hour
    clean["day_of_week"] = clean["timestamp"].dt.dayofweek
    clean["is_weekend"] = (clean["day_of_week"] >= 5).astype(int)

    grouped = clean.groupby("site_id", sort=False)
    clean["rolling_mean_24"] = grouped["energy_kwh"].transform(
        lambda values: values.shift(1).rolling(window=24, min_periods=1).mean()
    )
    clean["rolling_std_24"] = grouped["energy_kwh"].transform(
        lambda values: values.shift(1).rolling(window=24, min_periods=2).std()
    )
    clean["previous_energy_kwh"] = grouped["energy_kwh"].shift(1)

    clean["rolling_mean_24"] = clean["rolling_mean_24"].fillna(clean["energy_kwh"])
    clean["rolling_std_24"] = clean["rolling_std_24"].fillna(0.0)
    clean["previous_energy_kwh"] = clean["previous_energy_kwh"].fillna(
        clean["energy_kwh"]
    )
    clean["consumption_per_unit"] = (
        clean["energy_kwh"] / clean["production_units"].clip(lower=1.0)
    )

    return clean[FEATURE_COLUMNS].astype(float)
