from __future__ import annotations

import streamlit as st

from streamlit_app.components.evidence_panel import render_evidence
from streamlit_app.components.molecular_viewer import render_molecular_graph
from streamlit_app.components.severity_alert import render_severity_alert


def render(client) -> None:
    st.header("Interaction analysis")
    a = st.text_input("Drug A", key="interaction-a")
    b = st.text_input("Drug B", key="interaction-b")
    if st.button("Predict interaction") and a and b:
        try:
            result = client.post("/api/v1/interactions/predict", {"drug_a": a, "drug_b": b})
            st.metric("Interaction probability", result.get("interaction_probability"))
            st.write("Interaction label:", result.get("interaction_label"))
            render_severity_alert(result.get("severity_prediction"))
            render_evidence(result)
            graph = client.get(f"/api/v1/drugs/{a}/molecular-graph")
            render_molecular_graph(graph)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
