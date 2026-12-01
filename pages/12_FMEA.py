import streamlit as st

from src.quality.fmea import calculate_rpn, create_empty_fmea
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.quality_plots import plot_fmea_rpn, plot_fmea_severity_occurrence

st.set_page_config(page_title="FMEA", page_icon="⚠️", layout="wide")
initialize_report_state()

st.title("12 — Simplified FMEA")
st.markdown(
    """
    Fill in an essential FMEA, assign Severity, Occurrence and Detection from 1 to 10, and calculate the RPN ranking.  
    This version is designed for training and initial prioritization, not as a substitute for a validated company procedure.
    """
)

with st.sidebar:
    n_rows = st.number_input("Number of initial rows", min_value=1, max_value=50, value=6, step=1)
    if st.button("Reset FMEA template"):
        st.session_state["fmea_template"] = create_empty_fmea(int(n_rows))

if "fmea_template" not in st.session_state:
    st.session_state["fmea_template"] = create_empty_fmea(int(n_rows))

st.subheader("FMEA table")
config = {
    "severity": st.column_config.NumberColumn("severity", min_value=1, max_value=10, step=1),
    "occurrence": st.column_config.NumberColumn("occurrence", min_value=1, max_value=10, step=1),
    "detection": st.column_config.NumberColumn("detection", min_value=1, max_value=10, step=1),
    "due_date": st.column_config.DateColumn("due_date"),
}
edited = st.data_editor(
    st.session_state["fmea_template"],
    use_container_width=True,
    num_rows="dynamic",
    column_config=config,
)
st.session_state["fmea_template"] = edited

try:
    ranked = calculate_rpn(edited)
    interpretation = __import__("src.quality.fmea", fromlist=["interpret_fmea"]).interpret_fmea(ranked)
    fig_rpn = plot_fmea_rpn(ranked)
    fig_so = plot_fmea_severity_occurrence(ranked)

    st.subheader("FMEA sorted by RPN")
    st.dataframe(ranked, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(fig_rpn, use_container_width=True)
    with right:
        st.plotly_chart(fig_so, use_container_width=True)
    st.info(interpretation)

    if st.button("Add FMEA to report"):
        add_analysis_to_report(
            title="Simplified FMEA",
            module="Quality Tools",
            description="FMEA ranking based on RPN = Severity × Occurrence × Detection.",
            interpretation=interpretation,
            tables={"fmea_ranked": ranked},
            figures={"rpn_ranking": fig_rpn, "severity_occurrence": fig_so},
            metadata=page_provenance(st.session_state),
        )
        st.success("FMEA added to the report.")
except Exception as exc:
    st.error(str(exc))
