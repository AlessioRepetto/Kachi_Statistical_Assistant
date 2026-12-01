from __future__ import annotations

import copy
import logging
from typing import Any

import pandas as pd

from src.agent import summary_table
from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.artifacts import ArtifactStore
from src.agent.calendar_parts import result_warnings
from src.agent.capability_registry import get_capability
from src.agent.evidence import EvidenceStore, input_scope_revision
from src.agent.planning import approval_signature
from src.agent.schemas import AgentToolResult, IssueCode, WorkflowStatus
from src.agent.state import AgentState, failure, trace_step
from src.agent.validation import validate_tool_result


def _current_step(state: AgentState):
    plan = state.get("plan")
    active = plan.active_steps() if plan else []
    index = state.get("step_index", 0)
    return plan, (active[index] if 0 <= index < len(active) else None)


def _step_input(capability, step, data: pd.DataFrame | None, tables: Any, arguments: dict[str, Any]):
    """The effective input of one step: dataset (optionally projected), structured table copy, or nothing."""
    if capability.dataset_required:
        if data is None:
            return None, arguments, False
        return (data[step.scope_columns].copy() if step.scope_columns else data), arguments, True
    if capability.table_kind:
        entry = tables.get(arguments.get("table_ref")) if tables is not None else None
        if entry is None:
            return None, arguments, False
        return entry.frame.copy(), {**arguments, "_table_meta": copy.deepcopy(entry.meta)}, True
    return None, arguments, True


def execute_next_step_node(state: AgentState, data: pd.DataFrame | None, store: EvidenceStore,
                           tables: Any = None, artifacts: ArtifactStore | None = None) -> AgentState:
    """Execute exactly one approved step of the finite plan with its registered executor."""
    plan, step = _current_step(state)
    capability = get_capability(step.capability_id) if step else None
    internal = failure("execute_next_step", IssueCode.INTERNAL_ERROR,
                       "Execution blocked because of a controlled internal error.")
    if capability is None:
        return internal
    arguments = state.get("step_arguments", {}).get(step.step_id)
    if arguments is None:
        return internal
    scope, revision = input_scope_revision(capability, arguments, state.get("dataset_fingerprint"), tables,
                                           state.get("source_table"))
    if state.get("approvals", {}).get(step.step_id) != approval_signature(plan.plan_id, step, arguments, revision, scope):
        return internal
    frame, call_arguments, available = _step_input(capability, step, data, tables, arguments)
    if not available:
        return internal
    mirror = {"capability_id": capability.id, "approved_arguments": arguments}

    cached = store.lookup(plan.plan_id, step.step_id, capability.id, arguments, step.scope_columns, revision, scope)
    if cached is not None:
        return {**mirror, "status": WorkflowStatus.OK, "tool_result": cached,
                "trace": trace_step("execute_next_step", "reused", step_id=step.step_id)}

    try:
        result = capability.executor(frame, call_arguments)
    except Exception as exc:
        logging.getLogger("sixsigma.agent").exception("Executor failed: %s", capability.id)
        failed = failure("execute_next_step", IssueCode.EXECUTION_ERROR,
                         "The calculation was not completed because of a controlled internal error; no result was produced.",
                         error_type=type(exc).__name__, step_id=step.step_id)
        failed["trace"] = trace_step("execute_next_step", "error", failed["status"],
                                     error_type=type(exc).__name__, step_id=step.step_id)
        return {**mirror, **failed, "diagnostic": {"stage": "execution", "category": "unexpected",
                                                   "error": type(exc).__name__}}

    if isinstance(result, AgentToolResult):
        if capability.dataset_required:
            result.warnings.extend(result_warnings(capability.id, data, arguments))
        source = tables.get(state["source_table"]) if state.get("source_table") and tables is not None else None
        if source is not None:  # every result on a summary table says where its rows come from
            used = (state.get("summary_renamed") or {}).get(step.step_id)
            result.deterministic_interpretation = (summary_table.provenance_sentence(source) + " "
                                                   + (summary_table.renamed_sentence(used) + " " if used else "")
                                                   + result.deterministic_interpretation)
            if capability.id == "c_chart" and (warning := summary_table.different_exposure(
                    source, arguments.get("count_col"))):
                result.warnings.append(warning)
        if artifacts is not None:
            artifacts.stage(plan.plan_id, step.step_id, result.artifacts)
        payload = result.model_dump()
    else:
        payload = result
    return {**mirror, "status": WorkflowStatus.OK, "tool_result": payload,
            "trace": trace_step("execute_next_step", "executed", step_id=step.step_id)}


def _artifact_label(step, arguments: dict[str, Any]) -> str:
    method = OPERATION_REGISTRY[step.operation].method_name
    names = [str(value) for value in arguments.values() if isinstance(value, str) and not value.startswith("_")]
    names += [str(item) for value in arguments.values() if isinstance(value, list)
              for item in value if isinstance(item, str)]
    return (f"{method} — {', '.join(names[:3])}" if names else method)[:120]


def validate_step_result_node(state: AgentState, store: EvidenceStore, tables: Any = None,
                              artifacts: ArtifactStore | None = None) -> AgentState:
    """Only a payload that satisfies the capability contract becomes evidence/artifact (and advances the step index)."""
    plan, step = _current_step(state)
    try:
        result = AgentToolResult.model_validate(state.get("tool_result"))
        capability = get_capability(step.capability_id)
        payload = validate_tool_result(capability, result)
    except Exception as exc:
        logging.getLogger("sixsigma.agent").exception("Result validation failed")
        if artifacts is not None:
            artifacts.discard_staged()
        return {**failure("validate_step_result", IssueCode.RESULT_CONTRACT_VIOLATION,
                          "The result of the calculation does not meet the expected contract: the analysis was stopped and no unvalidated data was used.",
                          error_type=type(exc).__name__, step_id=step.step_id if step else None),
                "diagnostic": {"stage": "result_validation", "category": "contract", "error": type(exc).__name__}}

    arguments = state["step_arguments"][step.step_id]
    scope, revision = input_scope_revision(capability, arguments, state.get("dataset_fingerprint"), tables,
                                           state.get("source_table"))
    from src.agent.coverage import questions_of_operation

    frame_instances = (state.get("problem_frame") or {}).get("question_instances", [])
    question_ids = [item["question_id"] for item in frame_instances if item["kind"] in questions_of_operation(step.operation)]
    key = store.record(plan.plan_id, step.step_id, capability.id, arguments, step.scope_columns, revision, payload, scope,
                       project_id=state.get("project_id"), question_ids=question_ids)
    artifact_ids = dict(state.get("artifact_ids", {}))
    if artifacts is not None and revision is not None:
        artifact_ids[step.step_id] = artifacts.commit(plan.plan_id, step.step_id, capability.id,
                                                      _artifact_label(step, arguments), arguments, scope, revision, payload)
    evidence = {"step_id": step.step_id, "operation": step.operation, "capability_id": capability.id,
                "scope_columns": list(step.scope_columns), "arguments": arguments, "result": payload,
                **({"summary_table": source.ref, "summary": source.meta["spec"]} if (source := (
                    tables.get(state["source_table"]) if state.get("source_table") and tables is not None else None))
                   is not None else {})}
    return {
        "status": WorkflowStatus.OK,
        "trace": trace_step("validate_step_result", "validated", step_id=step.step_id),
        "tool_result": payload,
        "deterministic_interpretation": result.deterministic_interpretation,
        "evidence": [*state.get("evidence", []), evidence],
        "artifact_ids": artifact_ids,
        "evidence_keys": {**state.get("evidence_keys", {}), **({step.step_id: key} if key else {})},
        "step_index": state.get("step_index", 0) + 1,
    }
