import pandas as pd
import streamlit as st

from src.agent.manual_results import page_provenance
from src.agent.tools.logistic_tools import LOGISTIC, LOGISTIC_SELECTION
from src.agent.tools.manual_execution import run_registered
from src.agent.tools.selection_tools import run_for_page
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.stats.logistic import MODEL_COLUMN_LIMIT, binary_levels
from src.stats.regression import (
    calculate_correlation_matrix,
    interpret_regression_result,
    metrics_to_dataframe,
    run_multiple_linear_regression,
    run_simple_linear_regression,
)
from src.visualization.eda_plots import plot_correlation_heatmap
from src.visualization.model_plots import (
    plot_logistic_event_shares,
    plot_observed_vs_predicted,
    plot_qq_residuals,
    plot_regression_line,
    plot_residuals_vs_fitted,
)

SELECTION = "Multiple linear regression with selection of the columns"
LOGISTIC_LABEL = "Logistic regression"
LOGISTIC_SELECTION_LABEL = "Logistic regression with selection of the columns"

st.set_page_config(page_title="Regression", page_icon="📈", layout="wide")
initialize_report_state()

st.title("07 — Regression")
st.markdown(
    """
    Study associations with correlation, linear regression for numeric responses, or logistic regression for binary responses.
    Regression is a powerful tool, but it does not demonstrate causality without an adequate analytical design.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()
all_cols = df.columns.tolist()

with st.sidebar:
    st.header("Settings")
    analysis_type = st.selectbox(
        "Analysis",
        ["Correlation analysis", "Simple linear regression", "Multiple linear regression", SELECTION,
         LOGISTIC_LABEL, LOGISTIC_SELECTION_LABEL],
    )
    alpha = st.number_input("Alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01, format="%.3f")

if not numeric_cols and analysis_type not in (LOGISTIC_LABEL, LOGISTIC_SELECTION_LABEL):
    st.warning("Numeric columns are required for this analysis.")
    st.stop()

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

    elif analysis_type in (LOGISTIC_LABEL, LOGISTIC_SELECTION_LABEL):
        selecting = analysis_type == LOGISTIC_SELECTION_LABEL
        capability_id = LOGISTIC_SELECTION if selecting else LOGISTIC
        st.subheader(analysis_type)
        if selecting:
            st.markdown("Forward selection tests a candidate's contribution to the model on the same rows. "
                        "The lowest p-value enters when it is below alpha divided by the number of candidates "
                        "and every VIF remains below 5.")
        binary = {column: levels for column in all_cols if (levels := binary_levels(df[column]))}
        if not binary:
            st.warning("Choose a dataset with a response column containing 2 observed outcome values.")
            st.stop()
        y_col = st.selectbox("Binary response Y", list(binary), key=f"{capability_id}_y")
        event = st.selectbox("Event value", binary[y_col], index=None, format_func=repr, key=f"{capability_id}_event_{y_col}")
        x_cols = st.multiselect("Candidate columns — numeric or categorical" if selecting else "Predictors — numeric or categorical",
                                [column for column in all_cols if column != y_col],
                                max_selections=30 if selecting else MODEL_COLUMN_LIMIT, key=f"{capability_id}_x")
        asked = {"y_col": y_col, "success_value": event, "x_cols": x_cols, "alpha": alpha}
        if selecting:
            asked["group_cols"] = st.multiselect("Numeric candidates to read by groups",
                                               [column for column in x_cols if column in numeric_cols],
                                               key=f"{capability_id}_groups") or None
        provenance = page_provenance(st.session_state)
        revision = provenance["dataset_fingerprint"]
        run_label = "Run logistic selection" if selecting else "Run logistic regression"
        if st.button(run_label, disabled=event is None):
            st.session_state[capability_id] = (asked, revision, *run_registered(capability_id, df, asked))
        saved = st.session_state.get(capability_id)
        found, issues = saved[2:] if saved and saved[:2] == (asked, revision) else (None, [])
        if issues:
            st.error(" ".join(issue.message for issue in issues))
        elif found is not None:
            metrics = {name: value for name, value in found.key_metrics.items()
                       if name not in {"y_col", "success_value", "x_cols", "group_cols"}}
            metrics_table = metrics_to_dataframe(metrics).astype(str)
            st.dataframe(metrics_table, use_container_width=True)
            report_tables = {"metrics": metrics_table}
            table_names = {"candidates": "Reading of every candidate column", "steps": "Steps of the forward selection",
                           "not_tested": "Columns refused at a step", "coefficients": "Coefficients and odds ratios",
                           "columns": "Likelihood-ratio test by column", "encoding": "Categorical reference levels",
                           "vif": "VIF — Variance Inflation Factor"}
            for name, label in table_names.items():
                if found.tables_as_records.get(name):
                    st.markdown(f"### {label}")
                    report_tables[name] = pd.DataFrame(found.tables_as_records[name])
                    st.dataframe(report_tables[name], use_container_width=True)
            logistic_figures = {}
            if found.tables_as_records["event_shares"]:
                st.markdown("### Observed and predicted event shares")
                report_tables["event_shares"] = pd.DataFrame(found.tables_as_records["event_shares"])
                chart = plot_logistic_event_shares(report_tables["event_shares"], found.artifacts["x_col"])
                logistic_figures["event_shares"] = chart
                st.plotly_chart(chart, use_container_width=True)
            st.info(found.deterministic_interpretation)
            report_label = "Add logistic selection to report" if selecting else "Add logistic regression to report"
            if st.button(report_label):
                add_analysis_to_report(title=analysis_type, module="Regression", description=f"Event {event!r} in `{y_col}`.",
                                       interpretation=found.deterministic_interpretation, tables=report_tables,
                                       figures=logistic_figures, metadata={**asked, **page_provenance(st.session_state)})
                st.success(f"{analysis_type} added to the report.")

    elif analysis_type == SELECTION:
        st.subheader(SELECTION)
        st.markdown(
            "Among the candidate columns, the selection keeps those that explain Y together: the full model when it "
            "can be estimated, otherwise forward selection; each column is tested with the partial F test of all its "
            "terms at alpha divided by the number of candidates. Provisional criterion of the application."
        )
        y_col = st.selectbox("Response variable Y", numeric_cols, key="selection_y")
        x_options = [c for c in all_cols if c != y_col]
        candidates = st.multiselect(
            "Candidate columns — numeric or categorical",
            x_options,
            default=[c for c in numeric_cols if c != y_col][: min(5, max(0, len(numeric_cols) - 1))],
            key="selection_x",
        )
        group_cols = st.multiselect(
            "Numeric candidates to read by groups",
            [c for c in candidates if c in numeric_cols],
            key="selection_groups",
            help="Each value becomes a group, compared with the reference group.",
        )
        asked = {"y_col": y_col, "x_cols": candidates, "group_cols": group_cols or None, "alpha": alpha}
        if st.button("Run selection"):
            st.session_state["regression_selection"] = (asked, id(df), *run_for_page(df, asked))
        kept = st.session_state.get("regression_selection")
        found, refusal = kept[2:] if kept and kept[:2] == (asked, id(df)) else (None, None)
        if refusal:
            st.error(f"Selection not run: {refusal}")
        elif found is not None:
            m, tables = found.key_metrics, found.tables_as_records
            st.markdown("### Selection")
            st.dataframe(metrics_to_dataframe({
                "method": m["method"], "threshold": m["threshold"], "selected columns": ", ".join(m["selected_columns"])
                or "none", "rows in the table": m["rows_in_table"], "rows used by the final model": m["n"],
                "rows left out": m["rows_left_out"], "column limit reached": m["column_limit_reached"],
                "response with two values (linear on 0/1)": m["y_two_values"]}), use_container_width=True)
            st.markdown("### Reading of every candidate column")
            st.dataframe(pd.DataFrame(tables["candidates"]), use_container_width=True)
            if tables["steps"]:
                st.markdown("### Steps of the forward selection")
                st.dataframe(pd.DataFrame(tables["steps"]), use_container_width=True)
            if tables["not_tested"]:
                st.markdown("### Columns refused at a step")
                st.dataframe(pd.DataFrame(tables["not_tested"]), use_container_width=True)
            for warning in found.warnings:
                st.warning(warning)
            st.info(found.deterministic_interpretation)
            selection_figures = {}
            final = found.artifacts.get("result")
            if final is not None:
                st.markdown("### Final model: coefficients")
                st.dataframe(final["coef_table"], use_container_width=True)
                st.markdown("### VIF — Variance Inflation Factor")
                st.dataframe(final["vif_table"], use_container_width=True)
                c1, c2 = st.columns(2)
                with c1:
                    selection_figures["residuals_vs_fitted"] = plot_residuals_vs_fitted(final["predictions"], final["residuals"])
                    st.plotly_chart(selection_figures["residuals_vs_fitted"], use_container_width=True)
                with c2:
                    selection_figures["qq_residuals"] = plot_qq_residuals(final["residuals"])
                    st.plotly_chart(selection_figures["qq_residuals"], use_container_width=True)
            if st.button("Add selection to report"):
                report_tables = {"candidates": pd.DataFrame(tables["candidates"])}
                if tables["steps"]:
                    report_tables["steps"] = pd.DataFrame(tables["steps"])
                if final is not None:
                    report_tables["coefficients"] = final["coef_table"]
                add_analysis_to_report(
                    title=SELECTION,
                    module="Regression",
                    description=f"Selection of the columns for response {m['y_col']} among {m['n_candidates']} candidates.",
                    interpretation=found.deterministic_interpretation,
                    tables=report_tables,
                    figures=selection_figures,
                    metadata={"alpha": m["alpha"], "y_col": m["y_col"], "x_cols": m["x_cols"],
                              "group_cols": m["group_cols"] or None, **page_provenance(st.session_state)},
                )
                st.success("Selection added to the report.")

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
