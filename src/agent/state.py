from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from src.agent.schemas import (
    Issue,
    IssueCode,
    PendingRequest,
    PlanSupport,
    ResolvedPlan,
    WorkflowStatus,
    issue_status,
)


def merge_issues(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Additive reducer that drops duplicates (same code/field/message/step) across loop iterations."""
    merged: list[dict] = []
    seen = set()
    for item in [*(left or []), *(right or [])]:
        key = (item.get("code"), item.get("field"), item.get("message"), item.get("step_id"))
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


def merge_information(left: list[str] | None, right: list[str] | None) -> list[str]:
    return list(dict.fromkeys([*(left or []), *(right or [])]))


class AgentState(TypedDict, total=False):
    user_request: str
    request_type: str
    relevance: str
    interpretation: dict[str, Any]
    capability_id: str | None
    help_topic_ids: list[str]
    knowledge_ids: list[str]
    proposed_arguments: dict[str, Any]
    dataset_available: bool
    dataset_metadata: dict[str, Any]
    validation_errors: list[dict]
    validation_warnings: Annotated[list[dict], merge_issues]
    validation_information: Annotated[list[str], merge_information]
    approved_arguments: dict[str, Any]
    tool_result: dict[str, Any]
    deterministic_interpretation: str | None
    final_response: str
    status: WorkflowStatus
    capability_candidates: list[str]
    dataset_ref: str | None
    dataset_candidates: list[str]
    dataset_fingerprint: str | None
    collected_arguments: dict[str, Any]
    missing_fields: list[str]
    awaiting: str | None
    awaiting_step_id: str | None
    continues_pending: bool
    turn_relation: str
    guidance_offer: dict[str, Any] | None
    pending: PendingRequest | None
    context: PendingRequest | None
    plan: ResolvedPlan | None
    plan_support: PlanSupport
    step_index: int
    step_arguments: dict[str, dict[str, Any]]
    step_collected: dict[str, dict[str, Any]]
    approvals: dict[str, str]
    step_revisions: dict[str, dict[str, str | None]]
    artifact_ids: dict[str, str]
    data_structure: str
    action_id: str | None
    action_arguments: dict[str, Any]
    action_result: dict[str, Any]
    evidence: list[dict[str, Any]]
    synthesis: dict[str, Any]
    confirmation: dict[str, Any]
    pending_cancelled: bool
    keep_pending: bool
    context_reference: str
    engagement_mode: str
    problem_frame: dict[str, Any] | None
    claims_removed: list[str]
    variable_profiles: dict[str, dict[str, Any]]
    analytical_facts: dict[str, Any]
    reference_action: str | None
    artifact_selector: dict[str, Any] | None
    focus_summary: dict[str, Any] | None
    session_summary: dict[str, Any]
    help_sources: dict[str, list[str]]
    response_kind: str | None
    control: Any
    control_action: str | None
    clarification: Any
    new_project: bool
    problem_relation: str
    fact_candidates: dict[str, Any]
    project_id: str | None
    task_revision: int
    diagnostic: dict[str, Any]
    correction_candidate: str | None
    correction_field: str | None
    correction_role: str | None
    methodological_route: Any
    route_notes: dict[str, Any]
    requirements: list[Any]
    evidence_keys: dict[str, str]
    question_limit_reached: bool
    protected_question_ids: list[str]
    shared_roles: list[str]
    criteria_subjects: list[str]
    trace: Annotated[list[dict], operator.add]


def trace_step(node: str, outcome: str, status: WorkflowStatus = WorkflowStatus.OK, **detail) -> list[dict]:
    return [{"node": node, "outcome": outcome, "status": status.value, **detail}]


def failure(node: str, code: IssueCode, message: str, **details) -> AgentState:
    status = issue_status(code)
    return {
        "status": status,
        "validation_errors": [Issue(code=code, message=message, details=details).model_dump(mode="json")],
        "trace": trace_step(node, code.value, status, **({"error_type": details["error_type"]} if "error_type" in details else {})),
    }
