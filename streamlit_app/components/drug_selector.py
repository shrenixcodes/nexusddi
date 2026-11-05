from __future__ import annotations

import streamlit as st

from streamlit_app.api_client import ApiClient


def select_drugs(client: ApiClient, key: str = "drugs") -> list[str]:
    query = st.text_input("Search drugs", key=f"{key}-query")
    options: list[str] = []
    if query:
        try:
            options = [item["drug_id"] for item in client.get(f"/api/v1/drugs/search?q={query}")["results"]]
        except requests.RequestException:
            st.warning("The API is unavailable. Enter DrugBank identifiers manually.")
    return st.multiselect("Select drugs", options, key=key)
