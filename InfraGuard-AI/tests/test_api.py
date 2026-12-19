from fastapi.testclient import TestClient

from infraguard.api import app


def test_root_endpoint():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "InfraGuard AI"


def test_prediction_rejects_negative_energy():
    client = TestClient(app)
    response = client.post(
        "/predict",
        json={
            "timestamp": "2026-06-01T14:00:00",
            "site_id": "SITE-01",
            "energy_kwh": -10,
            "temperature_c": 25,
            "production_units": 10,
        },
    )
    assert response.status_code == 422
