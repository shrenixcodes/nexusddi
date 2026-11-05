from __future__ import annotations

import streamlit as st


def render_severity_alert(severity: str | None) -> None:
    if severity in {"severe", "life_threatening"}:
        st.error(f"Predicted toxicity severity: {severity}")
    elif severity:
        st.warning(f"Predicted toxicity severity: {severity}")
