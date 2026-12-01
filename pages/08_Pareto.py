import streamlit as st

from src.quality.pareto import create_pareto_table, interpret_pareto
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.quality_plots import plot_pareto_chart

st.set_page_config(page_title="Pareto Analysis", page_icon="📊", layout="wide")
initialize_report_state()

st.title("08 — Pareto Analysis")
st.markdown(
    """
    Use the Pareto to identify the categories that explain the largest share of defects, complaints, scrap or losses.  
    You can start from raw data, with one row per event, or from an already aggregated table with category and count.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
all_cols = df.columns.tolist()
numeric_cols = df.select_dtypes(include="number").columns.tolist()

with st.sidebar:
    st.header("Settings")
    category_col = st.selectbox("Category column", all_cols)
    use_count = st.checkbox("The dataset is already aggregated", value=False)
    count_col = None
    if use_count:
        count_col = st.selectbox("Count/weight column", numeric_cols)

try:
    pareto = create_pareto_table(df, category_col=category_col, count_col=count_col)
    interpretation = interpret_pareto(pareto)
    fig = plot_pareto_chart(pareto)

    st.subheader("Pareto chart")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Pareto table")
    st.dataframe(pareto, use_container_width=True)
    st.info(interpretation)

    if st.button("Add Pareto to report"):
        add_analysis_to_report(
            title="Pareto analysis",
            module="Quality Tools",
            description=f"Pareto on column {category_col}.",
            interpretation=interpretation,
            tables={"pareto_table": pareto},
            figures={"pareto_chart": fig},
            metadata={"category_col": category_col, "count_col": count_col, **page_provenance(st.session_state)},
        )
        st.success("Pareto added to the report.")
except Exception as exc:
    st.error(str(exc))
