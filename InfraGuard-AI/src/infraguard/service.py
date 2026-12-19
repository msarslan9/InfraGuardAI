"""Application service layer used by the API and dashboard."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from infraguard.model import predict_batch


def predict_reading(payload: dict, artifact: dict) -> dict:
    """Validate one reading, score it, and return an explainable response."""
    timestamp = payload.get("timestamp")
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)

    row = {
        "timestamp": timestamp,
        "site_id": payload["site_id"],
        "energy_kwh": payload["energy_kwh"],
        "temperature_c": payload["temperature_c"],
        "production_units": payload["production_units"],
    }
    prediction = predict_batch(pd.DataFrame([row]), artifact).iloc[0]
    is_anomaly = bool(prediction["is_anomaly"])

    explanations = prediction["explanations"]
    recommendations = []
    if is_anomaly:
        recommendations = [
            "Compare this reading with the site's recent operating schedule.",
            "Check whether production volume or environmental conditions changed.",
            "Review the meter and equipment logs before taking operational action.",
        ]
    else:
        recommendations = [
            "No unusual pattern was detected by the current model.",
            "Continue monitoring and validate against site-specific operating limits.",
        ]

    return {
        "timestamp": prediction["timestamp"].isoformat(),
        "site_id": str(prediction["site_id"]),
        "energy_kwh": float(prediction["energy_kwh"]),
        "is_anomaly": is_anomaly,
        "anomaly_score": round(float(prediction["anomaly_score"]), 6),
        "explanations": explanations,
        "recommendations": recommendations,
        "model": artifact.get("model_name", "Unknown"),
        "model_version": artifact.get("version", "Unknown"),
    }
