"""FastAPI application exposing InfraGuard predictions."""

from __future__ import annotations

import os
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from infraguard.config import DEFAULT_MODEL_PATH
from infraguard.model import load_model
from infraguard.service import predict_reading

app = FastAPI(
    title="InfraGuard AI API",
    description="Explainable energy-consumption anomaly detection.",
    version="1.0.0",
)

MODEL_PATH = os.getenv("INFRAGUARD_MODEL_PATH", str(DEFAULT_MODEL_PATH))
_artifact = None


class ReadingRequest(BaseModel):
    timestamp: datetime
    site_id: str = Field(min_length=1, max_length=64)
    energy_kwh: float = Field(ge=0)
    temperature_c: float = Field(ge=-80, le=80)
    production_units: float = Field(ge=0)


@app.get("/")
def root():
    return {"name": "InfraGuard AI", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    try:
        get_artifact()
        return {"status": "ok", "model_loaded": True}
    except (FileNotFoundError, ValueError):
        return {"status": "model_not_ready", "model_loaded": False}


@app.post("/predict")
def predict(request: ReadingRequest):
    try:
        result = predict_reading(request.model_dump(), get_artifact())
        return result
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def get_artifact():
    global _artifact
    if _artifact is None:
        _artifact = load_model(MODEL_PATH)
    return _artifact
