import pandas as pd
import streamlit as st

from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.stats.normality import (
    interpret_normality_result,
    run_anderson_test,
    run_shapiro_test,
    summarize_distribution,
)
from src.stats.hypothesis_tests import result_to_dataframe
from src.visualization.stats_plots import plot_histogram_with_normal, plot_qq

st.set_page_config(page_title="Normality", page_icon="📈", layout="wide")
initialize_report_state()

st.title("04 — Normality & Distribution Analysis")
st.markdown(
    """
    Preliminary check of the distribution of a numeric variable. 
    This module helps decide whether to use parametric tests with caution or consider non-parametric alternatives.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()

if not numeric_cols:
    st.warning("The dataset contains no numeric columns.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    column = st.selectbox("Numeric variable", numeric_cols)
    alpha = st.number_input("Alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01, format="%.3f")
    show_anderson = st.checkbox("Also show Anderson-Darling", value=False)

series = df[column]
summary = summarize_distribution(series)
shapiro = run_shapiro_test(series, alpha=alpha)
interpretation = interpret_normality_result(shapiro, summary)

st.subheader("Distribution summary")
summary_df = pd.DataFrame([summary]).T.reset_index()
summary_df.columns = ["metric", "value"]
st.dataframe(summary_df, use_container_width=True)

st.subheader("Normality test")
st.dataframe(result_to_dataframe(shapiro), use_container_width=True)
if shapiro.get("warning"):
    st.warning(shapiro["warning"])

st.info(interpretation)

left, right = st.columns(2)
with left:
    hist_fig = plot_histogram_with_normal(series, column)
    st.plotly_chart(hist_fig, use_container_width=True)
with right:
    qq_fig = plot_qq(series, column)
    st.plotly_chart(qq_fig, use_container_width=True)

if show_anderson:
    st.subheader("Anderson-Darling")
    ad_df = run_anderson_test(series)
    if ad_df.empty:
        st.warning("Insufficient data for Anderson-Darling.")
    else:
        st.dataframe(ad_df, use_container_width=True)

if st.button("Add normality check to report"):
    add_analysis_to_report(
        title=f"Normality check — {column}",
        module="Normality",
        description=f"Normality analysis for variable {column} with alpha={alpha}.",
        interpretation=interpretation,
        tables={"summary": summary_df, "shapiro": result_to_dataframe(shapiro)},
        figures={"histogram": hist_fig, "qq_plot": qq_fig},
        metadata={"column": column, "alpha": alpha, **page_provenance(st.session_state)},
    )
    st.success("Analysis added to the report.")
