from infraguard.data import generate_synthetic_data
from infraguard.features import build_features
from infraguard.config import FEATURE_COLUMNS


def test_feature_builder_returns_expected_columns_and_finite_values():
    data = generate_synthetic_data(days=3, sites=2)
    features = build_features(data)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == len(data)
    assert features.notna().all().all()
    assert features.apply(lambda column: column.map(lambda value: abs(value) != float("inf"))).all().all()


def test_features_ignore_label_column():
    data = generate_synthetic_data(days=3, sites=1)
    with_label = build_features(data)
    without_label = build_features(data.drop(columns=["label"]))
    assert with_label.equals(without_label)
