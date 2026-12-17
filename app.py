import streamlit as st

st.set_page_config(
    page_title="Kachi",
    page_icon="📊",
    layout="wide",
)

# The menu is declared here, so that the first entry reads «Home» and not the name of this file. Titles and
# addresses of the other pages are inferred from their file names, as the folder `pages/` did before.
PAGE_FILES = ("00_User_Guide", "01_Data_Upload", "02_Data_Overview", "03_Graphical_Analysis", "04_Normality",
              "05_Hypothesis_Tests", "06_ANOVA", "07_Regression", "08_Pareto", "09_Control_Charts",
              "10_Capability", "11_Cause_Effect_Matrix", "12_FMEA", "13_DOE", "14_Report", "15_AI_Assistant")


def home() -> None:
    """The home page: what the application does and where to start."""
    st.title("Kachi")
    st.subheader("Statistical process analysis.")
    st.caption("Guided process analysis, quality tools, experimental design, reporting, and a controlled AI assistant.")

    st.markdown("Guided statistical analysis for process improvement, with no notebooks or code required.")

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


st.navigation([st.Page(home, title="Home", default=True),
               *(st.Page(f"pages/{name}.py") for name in PAGE_FILES)]).run()
