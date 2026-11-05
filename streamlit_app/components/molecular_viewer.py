from __future__ import annotations

import streamlit as st


def render_molecular_graph(graph: dict) -> None:
    st.subheader("Molecular structure")
    st.code(graph.get("smiles") or "SMILES unavailable")
    st.caption(f"Graph status: {graph.get('status', 'unknown')}")
