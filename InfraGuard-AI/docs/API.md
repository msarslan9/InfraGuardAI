# API reference

Start the API after generating data and training a model:

```bash
uvicorn infraguard.api:app --reload
```

Interactive OpenAPI documentation is available at `/docs`.

## `GET /health`

Returns whether the model artifact can be loaded.

## `POST /predict`

Request body:

```json
{
  "timestamp": "2026-06-01T14:00:00",
  "site_id": "SITE-01",
  "energy_kwh": 185.0,
  "temperature_c": 28.0,
  "production_units": 40
}
```

All numeric values are validated. Energy and production cannot be negative.

Response fields include:

- `is_anomaly`: Isolation Forest classification.
- `anomaly_score`: decision-function score; lower values are more anomalous.
- `explanations`: top robust deviations from the training baseline.
- `recommendations`: generic investigation prompts.
- `model` and `model_version`: artifact metadata.

A single-reading request has limited temporal context. Its rolling and lag features are initialized from the current reading. For operational use, provide a stateful time-series inference layer that retains prior readings for each site.
