from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.capability_registry import get_capability
from src.agent.memory import Provenance, SessionFocus
from src.agent.planning import reuse_outcome
from src.agent.schemas import IssueCode, WorkflowStatus
from src.agent.state import AgentState, failure, trace_step
from src.agent.validation import build_dataset_metadata, dataset_fingerprint


def _stated_outcome(state: AgentState, focus: SessionFocus | None) -> str | None:
    """The Y the user stated explicitly, in this message or earlier (validated against the dataset by the focus)."""
    facts = state.get("analytical_facts") or {}
    if facts.get("primary_outcome") and (facts.get("primary_outcome_source") or Provenance.USER_EXPLICIT.value) == Provenance.USER_EXPLICIT.value:
        return facts["primary_outcome"]
    context = focus.analytical if focus is not None else None
    if context is not None and context.primary_outcome and context.primary_outcome_source == Provenance.USER_EXPLICIT:
        return context.primary_outcome
    return None


def resolve_dataset_node(state: AgentState, datasets: Mapping[str, pd.DataFrame],
                         focus: SessionFocus | None = None) -> AgentState:
    active = state["plan"].active_steps()
    if not any(get_capability(step.capability_id).dataset_required for step in active):
        return {"status": WorkflowStatus.OK, "dataset_ref": None,
                "trace": trace_step("resolve_dataset", "not_required")}
    if not datasets:
        return {**failure("resolve_dataset", IssueCode.NO_DATASET,
                          "This analysis requires a dataset provided by you: upload one (CSV, XLSX or XLS) from the Data Upload page or from the assistant's “Dataset” panel. I did not run any analysis."),
                "awaiting": "dataset", "dataset_ref": None}
    ref = state.get("dataset_ref")
    if (ref is not None and ref not in datasets) or (ref is None and len(datasets) > 1):
        return {**failure("resolve_dataset", IssueCode.DATASET_AMBIGUOUS, "Select the dataset to analyze."),
                "awaiting": "dataset", "dataset_ref": None, "dataset_candidates": list(datasets)}
    ref = ref if ref is not None else next(iter(datasets))
    update: AgentState = {"status": WorkflowStatus.OK, "dataset_ref": ref,
                          "dataset_fingerprint": dataset_fingerprint(datasets[ref], ref),
                          "dataset_metadata": build_dataset_metadata(datasets[ref])}
    outcome = _stated_outcome(state, focus)
    proposals, reused = reuse_outcome(state["plan"], state.get("step_arguments", {}), outcome,
                                      {str(column) for column in datasets[ref].columns}, state.get("interpretation"))
    if reused:
        # Only the response role is completed, with the Y the user stated; the dataset gates still validate it.
        update["step_arguments"] = proposals
        update["validation_information"] = [
            f"As the response variable I use {outcome}, which you indicated as the variable of interest ("
            + ", ".join(OPERATION_REGISTRY[operation].method_name for operation in reused) + ")."]
    return {**update, "trace": trace_step("resolve_dataset", "selected", dataset_ref=ref,
                                          **({"outcome_reused_for": reused} if reused else {}))}
