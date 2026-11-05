from __future__ import annotations

import streamlit as st

from streamlit_app.components.risk_network import render_risk_network


def render(client) -> None:
    st.header("Polypharmacy analysis")
    raw_ids = st.text_area("DrugBank IDs (one per line)")
    drug_ids = [value.strip() for value in raw_ids.splitlines() if value.strip()]
    if st.button("Analyze regimen") and len(drug_ids) >= 2:
        try:
            result = client.post("/api/v1/polypharmacy/analyze", {"drug_ids": drug_ids})
            st.metric("Likely interaction pairs", result["n_likely_interactions"])
            st.caption(result["higher_order_warning"])
            render_risk_network(result)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
