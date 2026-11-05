from __future__ import annotations

import streamlit as st


def render(client) -> None:
    st.title("NexusDDI research dashboard")
    st.write("Use the pages to inspect pairwise interaction and polypharmacy risk.")
    st.info("Research use only. Predictions are not clinical advice.")
