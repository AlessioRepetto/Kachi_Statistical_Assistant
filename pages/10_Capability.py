import streamlit as st

from src.quality.capability import calculate_capability, interpret_capability
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.quality_plots import plot_capability_histogram
from src.visualization.stats_plots import plot_qq

st.set_page_config(page_title="Capability Analysis", page_icon="🎯", layout="wide")
initialize_report_state()

st.title("10 — Capability Analysis")
st.markdown(
    """
    Normal capability analysis for continuous data.  
    Enter at least one specification limit. The interpretation is more reliable if the process is stable and the distribution is reasonably compatible with the normal.
    """
)

if "data" not in st.session_state:
    st.info("Upload a dataset from the Data Upload page first.")
    st.stop()

df = st.session_state["data"]
numeric_cols = df.select_dtypes(include="number").columns.tolist()

if not numeric_cols:
    st.warning("Numeric columns are required for the capability analysis.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    value_col = st.selectbox("Measurement variable", numeric_cols)
    use_lsl = st.checkbox("Use LSL", value=True)
    lsl = st.number_input("LSL", value=0.0, disabled=not use_lsl)
    use_usl = st.checkbox("Use USL", value=True)
    usl = st.number_input("USL", value=100.0, disabled=not use_usl)
    use_target = st.checkbox("Use target", value=False)
    target = st.number_input("Target", value=50.0, disabled=not use_target)
    cpk_threshold = st.number_input("Reference Cpk threshold", min_value=0.0, value=1.33, step=0.01)

try:
    result = calculate_capability(
        df,
        value_col=value_col,
        lsl=lsl if use_lsl else None,
        usl=usl if use_usl else None,
        target=target if use_target else None,
    )
    interpretation = interpret_capability(result, cpk_threshold=cpk_threshold)
    fig_hist = plot_capability_histogram(result, value_col=value_col)
    fig_qq = plot_qq(result["values"], value_col)

    st.subheader("Capability histogram")
    st.plotly_chart(fig_hist, use_container_width=True)
    st.subheader("Capability summary")
    st.dataframe(result["summary"], use_container_width=True)
    st.subheader("Q-Q plot")
    st.plotly_chart(fig_qq, use_container_width=True)
    st.info(interpretation)

    if st.button("Add capability to report"):
        add_analysis_to_report(
            title="Capability analysis",
            module="Capability",
            description=f"Normal capability analysis for {value_col}.",
            interpretation=interpretation,
            tables={"capability_summary": result["summary"]},
            figures={"capability_histogram": fig_hist, "qq_plot": fig_qq},
            metadata={"value_col": value_col, "lsl": lsl if use_lsl else None, "usl": usl if use_usl else None, "target": target if use_target else None, **page_provenance(st.session_state)},
        )
        st.success("Capability analysis added to the report.")
except Exception as exc:
    st.error(str(exc))
