import streamlit as st

from src.quality.control_charts import (
    calculate_c_chart,
    calculate_imr_chart,
    calculate_p_chart,
    calculate_xbar_r_chart,
    interpret_control_chart,
)
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.quality_plots import (
    plot_c_chart,
    plot_imr_chart,
    plot_p_chart,
    plot_xbar_r_chart,
)

st.set_page_config(page_title="Control Charts", page_icon="📉", layout="wide")
initialize_report_state()

st.title("09 — Control Charts")
st.markdown(
    """
    Control charts to check process stability.  
    I-MR, Xbar-R, P chart and C chart are available, with first automatic rules for special causes.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()
all_cols = df.columns.tolist()

if not numeric_cols:
    st.warning("Numeric columns are required to build control charts.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    chart_type = st.selectbox("Chart type", ["I-MR", "Xbar-R", "P", "C"])

try:
    if chart_type == "I-MR":
        value_col = st.selectbox("Measurement variable", numeric_cols)
        order_options = [None] + all_cols
        order_col = st.selectbox("Optional order/time column", order_options, format_func=lambda x: "None" if x is None else x)
        result = calculate_imr_chart(df, value_col=value_col, order_col=order_col)
        interpretation = interpret_control_chart(result)
        fig_i, fig_mr = plot_imr_chart(result)
        st.plotly_chart(fig_i, use_container_width=True)
        st.plotly_chart(fig_mr, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### I chart limits")
            st.dataframe(result["individual_limits"], use_container_width=True)
            st.markdown("### I chart violations")
            st.dataframe(result["violations_individual"], use_container_width=True)
        with c2:
            st.markdown("### MR chart limits")
            st.dataframe(result["mr_limits"], use_container_width=True)
            st.markdown("### MR chart violations")
            st.dataframe(result["violations_mr"], use_container_width=True)
        st.info(interpretation)
        if st.button("Add I-MR to report"):
            add_analysis_to_report(
                title="I-MR chart",
                module="Control Charts",
                description=f"I-MR chart for {value_col}.",
                interpretation=interpretation,
                tables={"individual_limits": result["individual_limits"], "mr_limits": result["mr_limits"], "violations_individual": result["violations_individual"], "violations_mr": result["violations_mr"]},
                figures={"i_chart": fig_i, "mr_chart": fig_mr},
                metadata={"value_col": value_col, "order_col": order_col, **page_provenance(st.session_state)},
            )
            st.success("I-MR chart added to the report.")

    elif chart_type == "Xbar-R":
        value_col = st.selectbox("Measurement variable", numeric_cols)
        subgroup_col = st.selectbox("Subgroup column", [c for c in all_cols if c != value_col])
        order_options = [None] + [c for c in all_cols if c not in [value_col, subgroup_col]]
        order_col = st.selectbox("Optional order column", order_options, format_func=lambda x: "None" if x is None else x)
        result = calculate_xbar_r_chart(df, value_col=value_col, subgroup_col=subgroup_col, order_col=order_col)
        interpretation = interpret_control_chart(result)
        fig_x, fig_r = plot_xbar_r_chart(result)
        st.plotly_chart(fig_x, use_container_width=True)
        st.plotly_chart(fig_r, use_container_width=True)
        st.markdown("### Subgroup summary")
        st.dataframe(result["summary"], use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Xbar violations")
            st.dataframe(result["violations_xbar"], use_container_width=True)
        with c2:
            st.markdown("### R violations")
            st.dataframe(result["violations_r"], use_container_width=True)
        st.info(interpretation)
        if st.button("Add Xbar-R to report"):
            add_analysis_to_report(
                title="Xbar-R chart",
                module="Control Charts",
                description=f"Xbar-R chart for {value_col} by subgroup {subgroup_col}.",
                interpretation=interpretation,
                tables={"summary": result["summary"], "violations_xbar": result["violations_xbar"], "violations_r": result["violations_r"]},
                figures={"xbar_chart": fig_x, "r_chart": fig_r},
                metadata={"value_col": value_col, "subgroup_col": subgroup_col, "order_col": order_col, **page_provenance(st.session_state)},
            )
            st.success("Xbar-R chart added to the report.")

    elif chart_type == "P":
        defective_col = st.selectbox("Defectives / 0-1 outcome column", numeric_cols)
        use_n = st.checkbox("I have a column with the total inspected per sample", value=False)
        sample_size_col = None
        if use_n:
            sample_size_col = st.selectbox("Total inspected column", [c for c in numeric_cols if c != defective_col])
        order_options = [None] + all_cols
        order_col = st.selectbox("Optional order/sample column", order_options, format_func=lambda x: "None" if x is None else x)
        result = calculate_p_chart(df, defective_col=defective_col, sample_size_col=sample_size_col, order_col=order_col)
        interpretation = interpret_control_chart(result)
        fig = plot_p_chart(result)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### P chart data")
        st.dataframe(result["data"], use_container_width=True)
        st.markdown("### Violations")
        st.dataframe(result["violations"], use_container_width=True)
        st.info(interpretation)
        if st.button("Add P chart to report"):
            add_analysis_to_report(
                title="P chart",
                module="Control Charts",
                description=f"P chart for {defective_col}.",
                interpretation=interpretation,
                tables={"p_chart_data": result["data"], "violations": result["violations"]},
                figures={"p_chart": fig},
                metadata={"defective_col": defective_col, "sample_size_col": sample_size_col, "order_col": order_col, **page_provenance(st.session_state)},
            )
            st.success("P chart added to the report.")

    else:
        count_col = st.selectbox("Defect count column", numeric_cols)
        order_options = [None] + all_cols
        order_col = st.selectbox("Optional order/time column", order_options, format_func=lambda x: "None" if x is None else x)
        result = calculate_c_chart(df, count_col=count_col, order_col=order_col)
        interpretation = interpret_control_chart(result)
        fig = plot_c_chart(result, count_col=count_col)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### Limits")
        st.dataframe(result["limits"], use_container_width=True)
        st.markdown("### Violations")
        st.dataframe(result["violations"], use_container_width=True)
        st.info(interpretation)
        if st.button("Add C chart to report"):
            add_analysis_to_report(
                title="C chart",
                module="Control Charts",
                description=f"C chart for {count_col}.",
                interpretation=interpretation,
                tables={"limits": result["limits"], "violations": result["violations"]},
                figures={"c_chart": fig},
                metadata={"count_col": count_col, "order_col": order_col, **page_provenance(st.session_state)},
            )
            st.success("C chart added to the report.")

except Exception as exc:
    st.error(str(exc))
