"""Optional Streamlit dashboard for exploring model predictions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from infraguard.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH
from infraguard.model import load_model, predict_batch

st.set_page_config(page_title="InfraGuard AI", page_icon="⚡", layout="wide")
st.title("⚡ InfraGuard AI")
st.caption("Explainable energy-consumption anomaly detection — synthetic demo data")

if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_DATA_PATH.exists():
    st.warning("Generate data and train the model first. See the README quick-start steps.")
    st.stop()

data = pd.read_csv(DEFAULT_DATA_PATH)
artifact = load_model(DEFAULT_MODEL_PATH)
predictions = predict_batch(data, artifact)
combined = data.copy()
combined["is_anomaly"] = predictions["is_anomaly"].to_numpy()
combined["anomaly_score"] = predictions["anomaly_score"].to_numpy()

col1, col2, col3 = st.columns(3)
col1.metric("Readings", f"{len(combined):,}")
col2.metric("Detected anomalies", f"{int(combined['is_anomaly'].sum()):,}")
col3.metric("Sites", f"{combined['site_id'].nunique():,}")

site = st.selectbox("Select site", sorted(combined["site_id"].unique()))
site_data = combined[combined["site_id"] == site].copy()
site_data["timestamp"] = pd.to_datetime(site_data["timestamp"])

st.subheader(f"Energy consumption — {site}")
st.line_chart(site_data.set_index("timestamp")["energy_kwh"])

st.subheader("Detected anomalous readings")
anomalies = site_data[site_data["is_anomaly"]]
st.dataframe(
    anomalies[["timestamp", "energy_kwh", "temperature_c", "production_units", "anomaly_score"]],
    use_container_width=True,
)

st.info(
    "Explanations are statistical baseline deviations, not causal diagnoses. "
    "Synthetic labels are used only for demonstration evaluation."
)
