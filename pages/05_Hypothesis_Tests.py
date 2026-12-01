import numpy as np
import pandas as pd
import streamlit as st

from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.stats.hypothesis_tests import (
    interpret_test_result,
    mann_whitney_test,
    one_proportion_test,
    one_sample_ttest,
    paired_ttest,
    result_to_dataframe,
    two_proportion_test,
    two_sample_ttest,
    wilcoxon_test,
)
from src.visualization.stats_plots import plot_before_after, plot_group_box

st.set_page_config(page_title="Hypothesis Tests", page_icon="🧪", layout="wide")
initialize_report_state()

st.title("05 — Hypothesis Tests")
st.markdown(
    """
    Main statistical tests for typical Lean Six Sigma comparisons. 
    Tests on means, paired comparisons, non-parametric alternatives and tests on proportions are available.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
all_cols = df.columns.tolist()

with st.sidebar:
    st.header("General settings")
    test_type = st.selectbox(
        "Test to run",
        [
            "One-sample t-test",
            "Two-sample / Welch t-test",
            "Paired t-test",
            "Mann-Whitney U test",
            "Wilcoxon signed-rank test",
            "One proportion z-test",
            "Two proportion z-test",
        ],
    )
    alpha = st.number_input("Alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01, format="%.3f")
    alternative_label = st.selectbox("Alternative hypothesis", ["Two-sided", "Greater", "Less"])

result = None
result_df = None
interpretation = None
fig = None

try:
    if test_type == "One-sample t-test":
        st.subheader("One-sample t-test")
        st.markdown("Check whether the mean of a numeric variable is different from, greater than or less than a target.")
        if not numeric_cols:
            st.warning("There are no numeric columns.")
            st.stop()
        col = st.selectbox("Numeric variable", numeric_cols)
        target = st.number_input("Target / hypothesized value", value=float(pd.to_numeric(df[col], errors="coerce").mean()))
        if st.button("Run test"):
            result = one_sample_ttest(df[col], target=target, alpha=alpha, alternative=alternative_label)
            interpretation = interpret_test_result(result)

    elif test_type in ["Two-sample / Welch t-test", "Mann-Whitney U test"]:
        st.subheader(test_type)
        st.markdown("Compare two independent groups on a numeric variable.")
        if not numeric_cols or not cat_cols:
            st.warning("At least one numeric column and one categorical column are required.")
            st.stop()
        value_col = st.selectbox("Numeric variable Y", numeric_cols)
        group_col = st.selectbox("Group variable", cat_cols)
        levels = df[group_col].dropna().unique().tolist()
        if len(levels) < 2:
            st.warning("The group variable must have at least two levels.")
            st.stop()
        c1, c2 = st.columns(2)
        with c1:
            group_a = st.selectbox("Group A", levels, index=0)
        with c2:
            group_b = st.selectbox("Group B", levels, index=1 if len(levels) > 1 else 0)
        equal_var = False
        if test_type == "Two-sample / Welch t-test":
            equal_var = st.checkbox("Assume equal variances", value=False, help="Recommended default: Welch, so variances are not necessarily equal.")
        fig = plot_group_box(df[df[group_col].isin([group_a, group_b])], value_col, group_col)
        st.plotly_chart(fig, use_container_width=True)
        if st.button("Run test"):
            if test_type == "Two-sample / Welch t-test":
                result = two_sample_ttest(df, value_col, group_col, group_a, group_b, alpha=alpha, alternative=alternative_label, equal_var=equal_var)
            else:
                result = mann_whitney_test(df, value_col, group_col, group_a, group_b, alpha=alpha, alternative=alternative_label)
            interpretation = interpret_test_result(result)

    elif test_type in ["Paired t-test", "Wilcoxon signed-rank test"]:
        st.subheader(test_type)
        st.markdown("Compare two paired measurements, for example before/after on the same items.")
        if len(numeric_cols) < 2:
            st.warning("At least two numeric columns are required.")
            st.stop()
        c1, c2 = st.columns(2)
        with c1:
            before_col = st.selectbox("Before column", numeric_cols, index=0)
        with c2:
            after_col = st.selectbox("After column", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
        fig = plot_before_after(df[before_col], df[after_col], before_name=before_col, after_name=after_col)
        st.plotly_chart(fig, use_container_width=True)
        if st.button("Run test"):
            if test_type == "Paired t-test":
                result = paired_ttest(df[before_col], df[after_col], alpha=alpha, alternative=alternative_label)
            else:
                result = wilcoxon_test(df[before_col], df[after_col], alpha=alpha, alternative=alternative_label)
            interpretation = interpret_test_result(result)

    elif test_type == "One proportion z-test":
        st.subheader("One proportion z-test")
        st.markdown("Check whether an observed proportion is different from a target proportion.")
        mode = st.radio("Input mode", ["Manual", "From binary dataset"], horizontal=True)
        if mode == "Manual":
            successes = st.number_input("Successes / defectives / events", min_value=0, value=10, step=1)
            nobs = st.number_input("Number of observations", min_value=1, value=100, step=1)
            target = st.number_input("Target proportion", min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.4f")
        else:
            outcome_col = st.selectbox("Binary outcome column", all_cols)
            values = df[outcome_col].dropna().unique().tolist()
            success_value = st.selectbox("Value to treat as success/event", values)
            successes = int((df[outcome_col] == success_value).sum())
            nobs = int(df[outcome_col].notna().sum())
            target = st.number_input("Target proportion", min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.4f")
            st.write(f"Successes found: **{successes}** out of **{nobs}** observations.")
        if st.button("Run test"):
            result = one_proportion_test(int(successes), int(nobs), target_prop=float(target), alpha=alpha, alternative=alternative_label)
            interpretation = interpret_test_result(result)

    elif test_type == "Two proportion z-test":
        st.subheader("Two proportion z-test")
        st.markdown("Compare two independent proportions.")
        mode = st.radio("Input mode", ["Manual", "From binary dataset + group"], horizontal=True)
        if mode == "Manual":
            c1, c2 = st.columns(2)
            with c1:
                successes_a = st.number_input("Successes group A", min_value=0, value=10, step=1)
                nobs_a = st.number_input("Observations group A", min_value=1, value=100, step=1)
            with c2:
                successes_b = st.number_input("Successes group B", min_value=0, value=20, step=1)
                nobs_b = st.number_input("Observations group B", min_value=1, value=100, step=1)
        else:
            if not cat_cols:
                st.warning("Categorical columns are required for outcome and group.")
                st.stop()
            outcome_col = st.selectbox("Binary outcome column", all_cols)
            group_col = st.selectbox("Group column", cat_cols)
            outcome_values = df[outcome_col].dropna().unique().tolist()
            group_values = df[group_col].dropna().unique().tolist()
            success_value = st.selectbox("Success/event value", outcome_values)
            c1, c2 = st.columns(2)
            with c1:
                group_a = st.selectbox("Group A", group_values, index=0)
            with c2:
                group_b = st.selectbox("Group B", group_values, index=1 if len(group_values) > 1 else 0)
            da = df[df[group_col] == group_a]
            db = df[df[group_col] == group_b]
            successes_a = int((da[outcome_col] == success_value).sum())
            nobs_a = int(da[outcome_col].notna().sum())
            successes_b = int((db[outcome_col] == success_value).sum())
            nobs_b = int(db[outcome_col].notna().sum())
            st.write(f"Group A: **{successes_a}/{nobs_a}** — Group B: **{successes_b}/{nobs_b}**")
        if st.button("Run test"):
            result = two_proportion_test(int(successes_a), int(nobs_a), int(successes_b), int(nobs_b), alpha=alpha, alternative=alternative_label)
            interpretation = interpret_test_result(result)

except Exception as exc:
    st.error(f"Error running the test: {exc}")

if result is not None:
    st.subheader("Results")
    result_df = result_to_dataframe(result)
    st.dataframe(result_df, use_container_width=True)
    st.info(interpretation)

    if st.button("Add test to report"):
        add_analysis_to_report(
            title=result.get("test_name", test_type),
            module="Hypothesis Tests",
            description=f"Test run: {test_type}.",
            interpretation=interpretation,
            tables={"result": result_df},
            figures={"plot": fig} if fig is not None else {},
            metadata={"test_type": test_type, "alpha": alpha, "alternative": alternative_label, **page_provenance(st.session_state)},
        )
        st.success("Test added to the report.")
