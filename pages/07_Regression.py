import pandas as pd
import streamlit as st

from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.stats.regression import (
    calculate_correlation_matrix,
    interpret_regression_result,
    metrics_to_dataframe,
    run_multiple_linear_regression,
    run_simple_linear_regression,
)
from src.visualization.eda_plots import plot_correlation_heatmap
from src.visualization.model_plots import (
    plot_observed_vs_predicted,
    plot_qq_residuals,
    plot_regression_line,
    plot_residuals_vs_fitted,
)

st.set_page_config(page_title="Regression", page_icon="📈", layout="wide")
initialize_report_state()

st.title("07 — Regression")
st.markdown(
    """
    Correlation and linear regression analysis to study associations between variables, estimate effects and check the model diagnostics.  
    Regression is a powerful tool, but it does not demonstrate causality without an adequate analytical design.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()
all_cols = df.columns.tolist()

if not numeric_cols:
    st.warning("Numeric columns are required for this module.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    analysis_type = st.selectbox(
        "Analysis",
        ["Correlation analysis", "Simple linear regression", "Multiple linear regression"],
    )
    alpha = st.number_input("Alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01, format="%.3f")

result = None
interpretation = None
figures = {}

try:
    if analysis_type == "Correlation analysis":
        st.subheader("Correlation analysis")
        selected = st.multiselect("Numeric variables", numeric_cols, default=numeric_cols[: min(5, len(numeric_cols))])
        method = st.selectbox("Method", ["pearson", "spearman", "kendall"])
        if len(selected) >= 2:
            corr_result = calculate_correlation_matrix(df, selected, method=method)
            st.markdown("### Correlation matrix")
            st.dataframe(corr_result["correlation"], use_container_width=True)
            st.markdown("### P-value")
            st.dataframe(corr_result["p_values"], use_container_width=True)
            fig = plot_correlation_heatmap(df[selected], selected)
            figures["correlation_heatmap"] = fig
            st.plotly_chart(fig, use_container_width=True)

            interpretation = (
                f"The matrix shows the {method} correlations calculated on {corr_result['n']} complete observations. "
                "Remember that correlation measures association, not causality."
            )
            st.info(interpretation)

            if st.button("Add correlation to report"):
                add_analysis_to_report(
                    title="Correlation analysis",
                    module="Regression",
                    description=f"Correlation matrix, {method} method.",
                    interpretation=interpretation,
                    tables={"correlation": corr_result["correlation"], "p_values": corr_result["p_values"]},
                    figures=figures,
                    metadata={"method": method, "columns": selected, **page_provenance(st.session_state)},
                )
                st.success("Correlation analysis added to the report.")
        else:
            st.warning("Select at least two numeric variables.")

    elif analysis_type == "Simple linear regression":
        st.subheader("Simple linear regression")
        c1, c2 = st.columns(2)
        with c1:
            y_col = st.selectbox("Response variable Y", numeric_cols)
        with c2:
            x_options = [c for c in numeric_cols if c != y_col]
            if not x_options:
                st.warning("At least two distinct numeric columns are required.")
                st.stop()
            x_col = st.selectbox("Variable X", x_options)

        if st.button("Run regression"):
            result = run_simple_linear_regression(df, y_col, x_col, alpha=alpha)
            interpretation = interpret_regression_result(result)

    else:
        st.subheader("Multiple linear regression")
        y_col = st.selectbox("Response variable Y", numeric_cols)
        x_options = [c for c in all_cols if c != y_col]
        default_x = [c for c in numeric_cols if c != y_col][: min(3, max(0, len(numeric_cols) - 1))]
        x_cols = st.multiselect(
            "X variables — numeric or categorical",
            x_options,
            default=default_x,
            help="Categorical variables are automatically encoded with dummy variables, drop_first=True.",
        )
        if st.button("Run regression"):
            result = run_multiple_linear_regression(df, y_col, x_cols, alpha=alpha)
            interpretation = interpret_regression_result(result)

except Exception as exc:
    st.error(f"Error in the regression analysis: {exc}")

if result is not None:
    st.subheader("Model results")
    st.markdown("### Metrics")
    metrics_df = metrics_to_dataframe(result["metrics"])
    st.dataframe(metrics_df, use_container_width=True)

    st.markdown("### Coefficients")
    st.dataframe(result["coef_table"], use_container_width=True)

    if result["model_name"] == "Multiple linear regression":
        st.markdown("### VIF — Variance Inflation Factor")
        st.dataframe(result["vif_table"], use_container_width=True)
        high_vif = result["vif_table"].dropna()
        high_vif = high_vif[high_vif["vif"] > 5]
        if not high_vif.empty:
            st.warning("Some variables have VIF > 5: possible multicollinearity to investigate.")

    st.info(interpretation)

    st.markdown("### Diagnostic charts")
    c1, c2 = st.columns(2)
    with c1:
        if result["model_name"] == "Simple linear regression":
            fig_line = plot_regression_line(result["prepared_data"], result["x_cols"][0], result["y_col"], result["predictions"])
            figures["regression_line"] = fig_line
            st.plotly_chart(fig_line, use_container_width=True)
        fig_resid = plot_residuals_vs_fitted(result["predictions"], result["residuals"])
        figures["residuals_vs_fitted"] = fig_resid
        st.plotly_chart(fig_resid, use_container_width=True)
    with c2:
        fig_obs = plot_observed_vs_predicted(result["target"], result["predictions"])
        figures["observed_vs_predicted"] = fig_obs
        st.plotly_chart(fig_obs, use_container_width=True)
        fig_qq = plot_qq_residuals(result["residuals"])
        figures["qq_residuals"] = fig_qq
        st.plotly_chart(fig_qq, use_container_width=True)

    if st.button("Add regression to report"):
        tables = {"metrics": metrics_df, "coefficients": result["coef_table"]}
        if result["model_name"] == "Multiple linear regression":
            tables["vif"] = result["vif_table"]
        add_analysis_to_report(
            title=result["model_name"],
            module="Regression",
            description=f"{result['model_name']} model for response {result['y_col']}.",
            interpretation=interpretation,
            tables=tables,
            figures=figures,
            metadata={"alpha": alpha, "x_cols": result["x_cols"], "y_col": result["y_col"], **page_provenance(st.session_state)},
        )
        st.success("Regression added to the report.")
