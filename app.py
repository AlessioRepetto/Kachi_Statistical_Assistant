import streamlit as st

st.set_page_config(
    page_title="Kachi",
    page_icon="📊",
    layout="wide",
)

st.title("Kachi")
st.subheader("Statistical analysis for Lean Six Sigma.")
st.caption("Guided process analysis, quality tools, experimental design, reporting, and a controlled AI assistant.")

st.markdown("Lean Six Sigma analysis with a guided interface, without requiring notebooks or code.")

guide_col, upload_col, assistant_col = st.columns(3)
with guide_col:
    st.subheader("📘 Learn")
    st.write("See detailed instructions, requirements, interpretations and limitations for each page.")
    st.page_link("pages/00_User_Guide.py", label="Open the guide")
with upload_col:
    st.subheader("📁 Prepare")
    st.write("Upload CSV or Excel, check types, missing values, duplicates and initial quality.")
    st.page_link("pages/01_Data_Upload.py", label="Upload a dataset")
with assistant_col:
    st.subheader("🤖 Ask or analyze")
    st.write("Ask how to use the app or run a registered, validated AI capability.")
    st.page_link("pages/15_AI_Assistant.py", label="Open AI Assistant")

st.divider()
st.subheader("Available areas")
left, middle, right = st.columns(3)
with left:
    st.markdown("**Explore**\n\nData overview, charts, normality, hypothesis tests, ANOVA and regression.")
with middle:
    st.markdown("**Improve and control**\n\nPareto, control charts, capability, Cause & Effect Matrix, FMEA and DOE.")
with right:
    st.markdown("**Communicate**\n\nReport Builder with metadata, comments, tables, charts and HTML/Excel export.")

if "data" not in st.session_state:
    st.info("Upload a dataset from the **Data Upload** page to get started.")
else:
    st.success("Dataset loaded. You can proceed with the analyses from the side modules.")
