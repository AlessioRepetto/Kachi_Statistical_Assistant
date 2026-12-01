from __future__ import annotations

import streamlit as st

from src.agent.application_guide import ANY_MARKER, GUIDE_PATH


st.set_page_config(page_title="User Guide", page_icon="📘", layout="wide")

st.title("User Guide")
st.caption("Detailed instructions for every page, data requirement, output, limitation, and assistant capability.")
# The topic markers delimit sections for the assistant; st.markdown would show them as text.
st.markdown(ANY_MARKER.sub("", GUIDE_PATH.read_text(encoding="utf-8")))
