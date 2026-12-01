import numpy as np
import streamlit as st

from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.eda_plots import (
    plot_bar_chart,
    plot_boxplot,
    plot_correlation_heatmap,
    plot_histogram,
    plot_line_chart,
    plot_scatter,
)

st.set_page_config(page_title="Graphical Analysis", page_icon="📈", layout="wide")
initialize_report_state()

st.title("03 — Graphical Analysis")
st.markdown("Basic exploratory charts to analyze distributions, relationships and frequencies.")

if "data" not in st.session_state:
    st.warning("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
non_numeric_cols = df.select_dtypes(exclude=np.number).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
all_cols = df.columns.tolist()

chart_type = st.selectbox(
    "Chart type",
    [
        "Histogram",
        "Box plot",
        "Bar chart",
        "Scatter plot",
        "Line plot",
        "Correlation heatmap",
    ],
)

fig = None
chart_description = ""

if chart_type == "Histogram":
    if not numeric_cols:
        st.warning("There are no numeric columns to build a histogram.")
        st.stop()

    col = st.selectbox("Numeric variable", numeric_cols)
    group_col = st.selectbox("Optional group", [None] + non_numeric_cols)
    fig = plot_histogram(df, col, group_col)
    chart_description = f"Histogram of variable {col}."

elif chart_type == "Box plot":
    if not numeric_cols:
        st.warning("There are no numeric columns to build a box plot.")
        st.stop()

    col = st.selectbox("Numeric variable", numeric_cols)
    group_col = st.selectbox("Optional group", [None] + non_numeric_cols)
    fig = plot_boxplot(df, col, group_col)
    chart_description = f"Box plot of variable {col}."

elif chart_type == "Bar chart":
    if not non_numeric_cols:
        st.warning("There are no categorical columns to build a bar chart.")
        st.stop()

    col = st.selectbox("Categorical variable", non_numeric_cols)
    fig = plot_bar_chart(df, col)
    chart_description = f"Bar chart of the frequencies of variable {col}."

elif chart_type == "Scatter plot":
    if len(numeric_cols) < 2:
        st.warning("At least two numeric columns are required to build a scatter plot.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox("X", numeric_cols)
    y_col = c2.selectbox("Y", [c for c in numeric_cols if c != x_col])
    group_col = c3.selectbox("Optional group", [None] + non_numeric_cols)
    fig = plot_scatter(df, x_col, y_col, group_col)
    chart_description = f"Scatter plot of {y_col} versus {x_col}."

elif chart_type == "Line plot":
    if not numeric_cols:
        st.warning("At least one numeric column is required for Y.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    x_candidates = datetime_cols + all_cols
    x_col = c1.selectbox("X axis / order", x_candidates)
    y_col = c2.selectbox("Y", numeric_cols)
    group_col = c3.selectbox("Optional group", [None] + non_numeric_cols)
    fig = plot_line_chart(df, x_col, y_col, group_col)
    chart_description = f"Line plot of {y_col} versus {x_col}."

elif chart_type == "Correlation heatmap":
    if len(numeric_cols) < 2:
        st.warning("At least two numeric columns are required to build a correlation heatmap.")
        st.stop()

    selected_cols = st.multiselect("Numeric variables", numeric_cols, default=numeric_cols[: min(8, len(numeric_cols))])
    if len(selected_cols) < 2:
        st.warning("Select at least two numeric variables.")
        st.stop()
    fig = plot_correlation_heatmap(df, selected_cols)
    chart_description = "Correlation heatmap between numeric variables."

if fig is not None:
    st.plotly_chart(fig, use_container_width=True)

    interpretation = st.text_area(
        "Optional comment to include in the report",
        value="",
        placeholder="Write a comment on the chart if you want to save it in the report.",
    )

    if st.button("Add chart to report"):
        add_analysis_to_report(
            title=chart_type,
            module="Graphical Analysis",
            description=chart_description,
            interpretation=interpretation or None,
            figures={chart_type: fig},
            metadata=page_provenance(st.session_state),
        )
        st.success("Chart added to the report.")
