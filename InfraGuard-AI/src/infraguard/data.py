"""Synthetic data generation and input validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "site_id",
    "energy_kwh",
    "temperature_c",
    "production_units",
}


def generate_synthetic_data(
    days: int = 45,
    sites: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate hourly, reproducible multi-site energy data.

    A small number of injected events are labelled for demonstration-only
    evaluation. Labels are not used as model features.
    """
    if days < 2:
        raise ValueError("days must be at least 2.")
    if sites < 1:
        raise ValueError("sites must be at least 1.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    frames: list[pd.DataFrame] = []

    for site_number in range(1, sites + 1):
        site_id = f"SITE-{site_number:02d}"
        hour = timestamps.hour.to_numpy()
        weekday = timestamps.dayofweek.to_numpy()
        production = np.maximum(
            0,
            35 + 18 * np.sin((hour - 6) * np.pi / 12)
            + rng.normal(0, 5, len(timestamps)),
        )
        temperature = (
            18
            + 8 * np.sin((hour - 8) * np.pi / 12)
            + 5 * np.sin(np.arange(len(timestamps)) * 2 * np.pi / (24 * 30))
            + rng.normal(0, 1.5, len(timestamps))
        )
        operating_factor = np.where((hour >= 7) & (hour <= 19), 1.0, 0.55)
        weekend_factor = np.where(weekday >= 5, 0.72, 1.0)
        baseline = (
            22
            + production * 0.72
            + np.maximum(temperature - 22, 0) * 1.1
        ) * operating_factor * weekend_factor
        energy = np.maximum(2, baseline + rng.normal(0, 3.0, len(timestamps)))

        labels = np.zeros(len(timestamps), dtype=int)
        # Inject reproducible spikes and drops, away from the first observation.
        event_count = max(2, days // 5)
        event_indices = rng.choice(
            np.arange(24, len(timestamps)), size=event_count, replace=False
        )
        for index in event_indices:
            if rng.random() < 0.75:
                energy[index] *= rng.uniform(1.8, 2.6)
            else:
                energy[index] *= rng.uniform(0.08, 0.25)
            labels[index] = 1

        frames.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "site_id": site_id,
                    "energy_kwh": energy.round(3),
                    "temperature_c": temperature.round(2),
                    "production_units": production.round(2),
                    "label": labels,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def validate_raw_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the raw input columns."""
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    result = data.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    if result["timestamp"].isna().any():
        raise ValueError("timestamp contains invalid or missing values.")

    for column in ("energy_kwh", "temperature_c", "production_units"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            raise ValueError(f"{column} must contain numeric, non-null values.")

    if (result["energy_kwh"] < 0).any():
        raise ValueError("energy_kwh cannot be negative.")
    if (result["production_units"] < 0).any():
        raise ValueError("production_units cannot be negative.")
    if result["site_id"].isna().any():
        raise ValueError("site_id cannot be null.")

    return result.sort_values(["site_id", "timestamp"]).reset_index(drop=True)


def save_data(data: pd.DataFrame, path: str | Path) -> Path:
    """Save data as CSV, creating parent directories when needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    return destination
