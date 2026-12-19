"""Project-wide configuration and feature definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "generated" / "energy_data.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "isolation_forest.joblib"

RAW_COLUMNS = [
    "timestamp",
    "site_id",
    "energy_kwh",
    "temperature_c",
    "production_units",
]
FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "temperature_c",
    "production_units",
    "rolling_mean_24",
    "rolling_std_24",
    "consumption_per_unit",
    "previous_energy_kwh",
]
