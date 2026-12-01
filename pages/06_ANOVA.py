import pandas as pd
import streamlit as st

from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.stats.anova import (
    interpret_one_way_anova,
    interpret_two_way_anova,
    run_one_way_anova,
    run_two_way_anova,
)
from src.visualization.model_plots import (
    plot_anova_box,
    plot_interaction,
    plot_main_effects,
    plot_qq_residuals,
    plot_residuals_vs_fitted,
)

st.set_page_config(page_title="ANOVA", page_icon="📐", layout="wide")
initialize_report_state()

st.title("06 — ANOVA")
st.markdown(
    """
    Analysis of variance to compare means across groups and evaluate main effects and interactions.  
    This page includes **one-way ANOVA**, **two-way ANOVA** and **Tukey post-hoc** for the one-way ANOVA.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()

if not numeric_cols or not cat_cols:
    st.warning("At least one numeric column and one categorical column are required.")
    st.stop()

with st.sidebar:
    st.header("ANOVA settings")
    analysis_type = st.selectbox("ANOVA type", ["One-way ANOVA", "Two-way ANOVA"])
    alpha = st.number_input("Alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01, format="%.3f")

result = None
interpretation = None
figures = {}

try:
    if analysis_type == "One-way ANOVA":
        st.subheader("One-way ANOVA")
        st.markdown("Compare the mean of a numeric variable across several levels of a single factor.")
        c1, c2 = st.columns(2)
        with c1:
            y_col = st.selectbox("Response variable Y", numeric_cols)
        with c2:
            group_col = st.selectbox("Factor / group", cat_cols)

        preview = df[[y_col, group_col]].dropna()
        if preview[group_col].nunique() < 2:
            st.warning("The selected factor must have at least two levels.")
            st.stop()

        fig_box = plot_anova_box(preview, y_col, group_col)
        figures["boxplot"] = fig_box
        st.plotly_chart(fig_box, use_container_width=True)

        if st.button("Run ANOVA"):
            result = run_one_way_anova(df, y_col, group_col, alpha=alpha)
            interpretation = interpret_one_way_anova(result)

    else:
        st.subheader("Two-way ANOVA")
        st.markdown("Evaluate two categorical factors and, optionally, their interaction.")
        c1, c2, c3 = st.columns(3)
        with c1:
            y_col = st.selectbox("Response variable Y", numeric_cols)
        with c2:
            factor_a = st.selectbox("Factor A", cat_cols)
        with c3:
            factor_b_options = [c for c in cat_cols if c != factor_a]
            if not factor_b_options:
                st.warning("At least two distinct categorical factors are required.")
                st.stop()
            factor_b = st.selectbox("Factor B", factor_b_options)
        include_interaction = st.checkbox("Include A × B interaction", value=True)

        preview = df[[y_col, factor_a, factor_b]].dropna()
        if preview[factor_a].nunique() < 2 or preview[factor_b].nunique() < 2:
            st.warning("Both factors must have at least two levels.")
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            fig_main_a = plot_main_effects(preview, y_col, factor_a)
            figures["main_effect_a"] = fig_main_a
            st.plotly_chart(fig_main_a, use_container_width=True)
        with c2:
            fig_main_b = plot_main_effects(preview, y_col, factor_b)
            figures["main_effect_b"] = fig_main_b
            st.plotly_chart(fig_main_b, use_container_width=True)
        fig_inter = plot_interaction(preview, y_col, factor_a, factor_b)
        figures["interaction"] = fig_inter
        st.plotly_chart(fig_inter, use_container_width=True)

        if st.button("Run ANOVA"):
            result = run_two_way_anova(df, y_col, factor_a, factor_b, alpha=alpha, include_interaction=include_interaction)
            interpretation = interpret_two_way_anova(result)

except Exception as exc:
    st.error(f"Error running the ANOVA: {exc}")

if result is not None:
    st.subheader("Results")
    st.markdown("### ANOVA table")
    st.dataframe(result["anova_table"], use_container_width=True)

    if analysis_type == "One-way ANOVA":
        st.markdown("### Statistics by group")
        st.dataframe(result["group_summary"], use_container_width=True)
        st.markdown("### Tukey post-hoc")
        st.dataframe(result["tukey_table"], use_container_width=True)
    else:
        st.markdown("### Decisions by term")
        st.dataframe(result["decisions"], use_container_width=True)

    st.info(interpretation)

    st.markdown("### Residual diagnostics")
    c1, c2 = st.columns(2)
    with c1:
        fig_resid = plot_residuals_vs_fitted(result["fitted"], result["residuals"], title="ANOVA residuals vs fitted")
        figures["residuals_vs_fitted"] = fig_resid
        st.plotly_chart(fig_resid, use_container_width=True)
    with c2:
        fig_qq = plot_qq_residuals(result["residuals"], title="ANOVA residual Q-Q plot")
        figures["qq_residuals"] = fig_qq
        st.plotly_chart(fig_qq, use_container_width=True)

    if st.button("Add ANOVA to report"):
        tables = {"anova_table": result["anova_table"]}
        if analysis_type == "One-way ANOVA":
            tables["group_summary"] = result["group_summary"]
            tables["tukey_table"] = result["tukey_table"]
        else:
            tables["decisions"] = result["decisions"]
        add_analysis_to_report(
            title=analysis_type,
            module="ANOVA",
            description=f"{analysis_type} analysis on response variable {y_col}.",
            interpretation=interpretation,
            tables=tables,
            figures=figures,
            metadata={"analysis_type": analysis_type, "alpha": alpha, **page_provenance(st.session_state)},
        )
        st.success("ANOVA added to the report.")
