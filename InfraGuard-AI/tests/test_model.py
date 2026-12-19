import pandas as pd
import pytest

from infraguard.data import generate_synthetic_data
from infraguard.model import load_model, predict_batch, train_model


def test_train_save_load_and_predict(tmp_path):
    data = generate_synthetic_data(days=8, sites=2, seed=10)
    model_path = tmp_path / "model.joblib"
    train_model(data, model_path)
    artifact = load_model(model_path)
    predictions = predict_batch(data.head(12), artifact)

    assert model_path.exists()
    assert len(predictions) == 12
    assert predictions["is_anomaly"].dtype == bool
    assert predictions["anomaly_score"].notna().all()
    assert isinstance(predictions.iloc[0]["explanations"], list)


def test_invalid_contamination_is_rejected(tmp_path):
    data = generate_synthetic_data(days=3, sites=1)
    with pytest.raises(ValueError, match="contamination"):
        train_model(data, tmp_path / "model.joblib", contamination=0)
