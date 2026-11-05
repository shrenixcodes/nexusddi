from __future__ import annotations

import streamlit as st

from streamlit_app.api_client import ApiClient
from streamlit_app.pages import dashboard, interaction_analysis, model_information, polypharmacy_analysis

st.set_page_config(page_title="NexusDDI", layout="wide")
client = ApiClient()
page = st.sidebar.radio("Page", ["Dashboard", "Interaction analysis", "Polypharmacy analysis", "Model information"])

if page == "Dashboard":
    dashboard.render(client)
elif page == "Interaction analysis":
    interaction_analysis.render(client)
elif page == "Polypharmacy analysis":
    polypharmacy_analysis.render(client)
else:
    model_information.render(client)
