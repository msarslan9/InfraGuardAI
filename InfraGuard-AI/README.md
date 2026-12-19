# InfraGuard AI

**Explainable energy-consumption anomaly detection**

InfraGuard AI is an end-to-end reference application that demonstrates how machine learning can identify unusual energy-consumption patterns, explain the strongest contributing signals, and expose predictions through a REST API.

> **Data note:** The included generator creates synthetic demonstration data. The project is an educational prototype, not a validated industrial monitoring or safety system. Do not use its predictions to make operational decisions without domain validation.

## What it does

- Generates reproducible hourly energy-consumption data for multiple sites.
- Trains an Isolation Forest model for unsupervised anomaly detection.
- Produces an anomaly score and a normal/anomaly label.
- Explains a prediction using robust deviations from the training baseline.
- Serves predictions through FastAPI.
- Includes automated tests and a lightweight Streamlit dashboard (optional).

## Architecture

```text
Synthetic / external CSV data
            |
            v
     Data validation
            |
            v
    Feature engineering
            |
            v
    Isolation Forest
            |
            +------> Model artifact
            |
            v
  Prediction + XAI explanation
            |
       +----+----+
       |         |
       v         v
    FastAPI   Streamlit
       |
       v
  Client / integration
```

### Project structure

```text
InfraGuard-AI/
├── src/infraguard/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── explainability.py
│   ├── model.py
│   ├── service.py
│   ├── api.py
│   ├── dashboard.py
│   └── cli.py
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── data/generated/
├── artifacts/
├── docs/
│   └── API.md
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## Quick start

### 1. Requirements

- Python 3.10 or newer
- pip
- Git (for cloning)

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the project

```bash
pip install -e ".[dev,dashboard]"
```

If you do not need the dashboard, use `pip install -e ".[dev]"`.

### 4. Generate data and train the model

```bash
infraguard generate --output data/generated/energy_data.csv --days 45 --sites 4
infraguard train --data data/generated/energy_data.csv --model artifacts/isolation_forest.joblib
infraguard evaluate --data data/generated/energy_data.csv --model artifacts/isolation_forest.joblib
```

You can also run the CLI without installing the console command:

```bash
python -m infraguard.cli generate
python -m infraguard.cli train
python -m infraguard.cli evaluate
```

The generator writes a `label` column for demonstration and evaluation only. The model does **not** use this label during training.

## Run the API

After training:

```bash
uvicorn infraguard.api:app --reload
```

Open:
- API root: http://127.0.0.1:8000
- Interactive Swagger documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2026-06-01T14:00:00",
    "site_id": "SITE-01",
    "energy_kwh": 185.0,
    "temperature_c": 28.0,
    "production_units": 40
  }'
```

See [docs/API.md](docs/API.md) for the request and response schema.

## Run the dashboard

```bash
streamlit run src/infraguard/dashboard.py
```

The dashboard expects a trained model at `artifacts/isolation_forest.joblib`. Use the training command first.

## Run tests

```bash
pytest -q
```

## Model approach

The current baseline uses `sklearn.ensemble.IsolationForest`, an unsupervised anomaly-detection algorithm. It learns patterns from engineered features such as hour, weekday, temperature, production volume, recent consumption, and consumption per production unit.

The generator's synthetic `label` column is reserved for a simple demonstration evaluation. It is excluded from model features to avoid target leakage.

### Explainability

Isolation Forest does not provide native per-feature causal explanations. InfraGuard AI therefore provides a transparent **baseline-deviation explanation**: each input feature is compared with its training median using a robust scale based on median absolute deviation (MAD). The largest deviations are surfaced as diagnostic signals.

These signals explain which measurements differ most from the learned baseline; they are not causal attributions.

## Example output

A prediction contains:
- `is_anomaly`: model decision.
- `anomaly_score`: decision-function score (lower values are more anomalous).
- `explanations`: ranked baseline deviations.
- `recommendations`: general investigation prompts.

Model output depends on the training data and configuration. Do not expect a fixed prediction for every arbitrary example.

## Roadmap

- [ ] Add validated real-world energy datasets.
- [ ] Compare Isolation Forest with Local Outlier Factor and One-Class SVM.
- [ ] Add time-based validation and model monitoring.
- [ ] Add experiment tracking and model versioning.
- [ ] Add authentication and rate limiting before deployment.
- [ ] Add domain-reviewed thresholds and operational feedback.

## Limitations

- Synthetic data cannot represent every real facility or operating condition.
- Anomaly detection is not the same as fault diagnosis.
- The explanation module reports statistical deviations, not causation.
- The model should be retrained and validated for each deployment context.

## License

This project is provided for educational and research use. Add a license file if you choose a specific open-source license.

## Author

**Melek Arslan**  
Software Engineering Student
