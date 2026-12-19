import pandas as pd
import pytest

from infraguard.data import generate_synthetic_data, validate_raw_data


def test_generator_is_reproducible():
    first = generate_synthetic_data(days=3, sites=2, seed=7)
    second = generate_synthetic_data(days=3, sites=2, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_generator_row_count():
    data = generate_synthetic_data(days=4, sites=3)
    assert len(data) == 4 * 24 * 3
    assert data["site_id"].nunique() == 3


def test_validation_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_raw_data(pd.DataFrame({"energy_kwh": [1]}))


def test_validation_rejects_negative_energy():
    data = generate_synthetic_data(days=2, sites=1)
    data.loc[0, "energy_kwh"] = -1
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_raw_data(data)
