from __future__ import annotations

import streamlit as st


def render_evidence(result: dict) -> None:
    with st.expander("Observed evidence"):
        st.write("Side effects:", result.get("side_effect_evidence", []))
        st.write("Target proteins:", result.get("target_protein_evidence", []))
        st.write("Pathways:", result.get("pathway_evidence", []))
    with st.expander("Model-derived attribution"):
        st.json(result.get("explanation", {}))
