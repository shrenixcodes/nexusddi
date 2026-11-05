"""Streamlit clinician dashboard."""
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="NexusDDI", layout="wide")
st.title("NexusDDI - Polypharmacy Risk Forecasting")

raw = st.text_area("Enter one SMILES per line (at least 2 drugs)", height=150)
if st.button("Assess risk"):
    smiles = [s.strip() for s in raw.splitlines() if s.strip()]
    if len(smiles) < 2:
        st.warning("Provide at least two drugs.")
    else:
        try:
            r = requests.post(f"{API_URL}/predict", json={"smiles": smiles}, timeout=30)
            st.json(r.json())
        except requests.RequestException as e:
            st.error(f"API unreachable: {e}")
