from __future__ import annotations

import streamlit as st


def render(client) -> None:
    st.header("Model and dataset information")
    try:
        st.json(client.get("/api/v1/model/version"))
        st.json(client.get("/api/v1/model/metrics"))
        st.json(client.get("/api/v1/datasets/provenance"))
    except Exception as exc:
        st.warning(f"Model metadata unavailable: {exc}")
