"""Model training, persistence, and batch prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

from infraguard.config import FEATURE_COLUMNS
from infraguard.data import validate_raw_data
from infraguard.explainability import explain_row, fit_baseline
from infraguard.features import build_features


def train_model(
    data: pd.DataFrame,
    model_path: str | Path,
    contamination: float = 0.03,
    random_state: int = 42,
) -> dict:
    """Train an unsupervised Isolation Forest and persist its metadata."""
    if not 0.0 < contamination <= 0.5:
        raise ValueError("contamination must be in the interval (0, 0.5].")

    clean = validate_raw_data(data)
    features = build_features(clean)
    estimator = IsolationForest(
        n_estimators=250,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    estimator.fit(features)

    artifact = {
        "model": estimator,
        "feature_columns": FEATURE_COLUMNS,
        "baseline": fit_baseline(features),
        "contamination": contamination,
        "model_name": "IsolationForest",
        "version": "1.0.0",
    }
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return artifact


def load_model(model_path: str | Path) -> dict:
    """Load a previously trained model artifact."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Train a model first."
        )
    artifact = joblib.load(path)
    required = {"model", "feature_columns", "baseline"}
    if not required.issubset(artifact):
        raise ValueError("Model artifact is missing required metadata.")
    return artifact


def predict_batch(data: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Return predictions and ranked diagnostic signals for each row."""
    clean = validate_raw_data(data)
    features = build_features(clean)
    expected = artifact["feature_columns"]
    features = features[expected]

    estimator = artifact["model"]
    labels = estimator.predict(features)
    scores = estimator.decision_function(features)

    output = clean[["timestamp", "site_id", "energy_kwh"]].copy()
    output["is_anomaly"] = labels == -1
    output["anomaly_score"] = scores.astype(float)
    output["explanations"] = [
        explain_row(features.iloc[index], artifact["baseline"])
        for index in range(len(features))
    ]
    return output


def evaluate_predictions(predictions: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Calculate demonstration metrics when ground-truth labels are available."""
    if "label" not in data.columns:
        raise ValueError("Evaluation requires a 'label' column.")
    y_true = data["label"].astype(int).to_numpy()
    y_pred = predictions["is_anomaly"].astype(int).to_numpy()
    return {
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["normal", "anomaly"],
            output_dict=True, zero_division=0,
        ),
        "note": "Metrics are for synthetic demonstration labels, not real-world validation.",
    }
