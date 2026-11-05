from __future__ import annotations

import streamlit as st


def render_risk_network(result: dict) -> None:
    st.subheader("Risk network")
    for pair in result.get("pairwise_results", []):
        st.write(
            f"{pair.get('drug_a')} - {pair.get('drug_b')}: "
            f"{pair.get('interaction_probability', pair.get('risk_score'))}"
        )
