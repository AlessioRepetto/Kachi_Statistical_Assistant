import pandas as pd
import streamlit as st

from src.quality.cause_effect_matrix import (
    build_relationship_matrix,
    calculate_weighted_scores,
    interpret_cause_effect_scores,
)
from src.agent.manual_results import page_provenance
from src.reporting.report_state import add_analysis_to_report, initialize_report_state
from src.visualization.quality_plots import plot_cem_heatmap, plot_cem_ranking

st.set_page_config(page_title="Cause & Effect Matrix", page_icon="🧩", layout="wide")
initialize_report_state()

st.title("11 — Cause & Effect Matrix")
st.markdown(
    """
    The Cause & Effect matrix helps prioritize the process Xs against the outputs/CTQs.  
    Use the classic 0 / 1 / 3 / 9 scale: no, weak, medium, strong relationship.
    """
)

with st.sidebar:
    st.header("Matrix setup")
    ctq_text = st.text_area("CTQ / outputs, one per line", "Cycle Time\nDefect Rate\nCustomer Satisfaction")
    input_text = st.text_area("Process inputs, one per line", "Machine\nOperator\nMaterial Lot\nSetup Temperature")

ctqs = [x.strip() for x in ctq_text.splitlines() if x.strip()]
inputs = [x.strip() for x in input_text.splitlines() if x.strip()]

if not ctqs or not inputs:
    st.info("Enter at least one CTQ and at least one input variable.")
    st.stop()

st.subheader("CTQ weights")
weight_cols = st.columns(min(len(ctqs), 4))
weights = {}
for i, ctq in enumerate(ctqs):
    with weight_cols[i % len(weight_cols)]:
        weights[ctq] = st.number_input(f"Weight — {ctq}", min_value=1.0, max_value=10.0, value=5.0, step=1.0)

st.subheader("Relationship matrix")
st.caption("Edit the values using 0, 1, 3, 9.")
base_matrix = build_relationship_matrix(inputs, ctqs)
editor_config = {ctq: st.column_config.NumberColumn(ctq, min_value=0, max_value=9, step=1) for ctq in ctqs}
edited = st.data_editor(base_matrix, use_container_width=True, num_rows="dynamic", column_config=editor_config)

try:
    scores = calculate_weighted_scores(edited, weights)
    interpretation = interpret_cause_effect_scores(scores)
    fig_heatmap = plot_cem_heatmap(edited)
    fig_rank = plot_cem_ranking(scores)

    left, right = st.columns(2)
    with left:
        st.subheader("Relationship heatmap")
        st.plotly_chart(fig_heatmap, use_container_width=True)
    with right:
        st.subheader("Input ranking")
        st.plotly_chart(fig_rank, use_container_width=True)

    st.subheader("Weighted scores")
    st.dataframe(scores, use_container_width=True)
    st.info(interpretation)

    if st.button("Add Cause & Effect Matrix to report"):
        add_analysis_to_report(
            title="Cause & Effect Matrix",
            module="Quality Tools",
            description="Prioritization of the process Xs through the Cause & Effect matrix.",
            interpretation=interpretation,
            tables={"relationship_matrix": edited, "weighted_scores": scores},
            figures={"cem_heatmap": fig_heatmap, "cem_ranking": fig_rank},
            metadata={"ctq_weights": weights, **page_provenance(st.session_state)},
        )
        st.success("Analysis added to the report.")
except Exception as exc:
    st.error(str(exc))
