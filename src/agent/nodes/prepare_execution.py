from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from src.agent.capability_registry import get_capability
from src.agent.evidence import input_scope_revision
from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.planning import PROJECTION_OPERATIONS, approval_signature, skip_optional_steps, skippable
from src.agent.schemas import Issue, IssueCode, PlanStep, WorkflowStatus
from src.agent.state import AgentState, failure, trace_step
from src.agent.validation import resolve_parameters


def _check_scope(step: PlanStep, data: pd.DataFrame) -> list[Issue]:
    """Validate an explicit column projection for a descriptive step; no column is ever chosen for the user."""
    issues = []
    kind = PROJECTION_OPERATIONS.get(step.operation, "numeric")
    for column in step.scope_columns:
        numeric = column in data.columns and pd.api.types.is_numeric_dtype(data[column])
        if column not in data.columns:
            issues.append(Issue(code=IssueCode.MISSING_COLUMN, field="columns",
                                message=f"Column '{column}' is not present in the dataset.",
                                details={"available_columns": [str(col) for col in data.columns]}))
        elif kind == "numeric" and not numeric:
            issues.append(Issue(code=IssueCode.WRONG_TYPE, field="columns",
                                message=f"Column '{column}' is not numeric: this analysis requires a numeric one."))
        elif kind == "categorical" and numeric:
            issues.append(Issue(code=IssueCode.WRONG_TYPE, field="columns",
                                message=f"Column '{column}' is numeric: the categorical summary requires non-numeric columns."))
    if not issues and step.scope_columns:
        checks = get_capability(step.capability_id).dataset_checks
        if checks is not None:
            issues.extend(checks(data[step.scope_columns]).errors)
    return issues


def _table_issues(capability, arguments: dict[str, Any], tables: Any) -> list[Issue]:
    entry = tables.get(arguments.get("table_ref")) if tables is not None else None
    if entry is None or capability.table_checks is None:
        return []
    return list(capability.table_checks(entry).errors)


NUMERIC_CHARTS = {"plot_histogram": "a histogram", "plot_boxplot": "a box plot"}


def _categorical_chart_alternative(plan, errors: list[Issue], data: pd.DataFrame | None) -> AgentState | None:
    """The user asked a numeric chart of a category: explain the incompatibility and offer the bar chart of the
    frequencies as a candidate to confirm. It is never substituted or executed here."""
    if data is None or not errors or any(issue.code not in {IssueCode.WRONG_TYPE, IssueCode.INSUFFICIENT_VALID_VALUES}
                                         or issue.field != "column" for issue in errors):
        return None
    failing = {issue.step_id for issue in errors}
    steps = [step for step in plan.active_steps() if step.step_id in failing]
    if len(steps) != 1 or steps[0].operation not in NUMERIC_CHARTS:
        return None
    column = (plan.step(steps[0].step_id) and (errors[0].details or {}).get("column")) or None
    if column is None:
        match = [str(name) for name in data.columns if f"'{name}'" in errors[0].message]
        column = match[0] if len(match) == 1 else None
    if column is None or column not in data.columns or pd.api.types.is_numeric_dtype(data[column]):
        return None
    from src.agent.safe_response import quoted

    message = (f"For {NUMERIC_CHARTS[steps[0].operation]} a numeric variable is needed, while {quoted(column)} is a "
               f"category. I can instead build the bar chart of its frequencies: do you want me to run it? "
               "Ask me for it or tell me what you prefer. I did not run any analysis.")
    update = failure("prepare_execution", IssueCode.CONFIRMATION_REQUIRED, message, cause="category_for_numeric_chart")
    update["trace"] = trace_step("prepare_execution", "confirmation_requested", update["status"], cause="category_chart")
    return {**update, "awaiting": "confirmation",
            "confirmation": {"goal_id": "graphical_exploration", "operations": ["plot_bar_chart"],
                             "variables": {"plot_bar_chart": {"column": column}}}}


def prepare_execution_plan_node(state: AgentState, data: pd.DataFrame | None, tables: Any = None) -> AgentState:
    """Validate every active step before any execution; only a fully valid plan receives approvals."""
    plan = state.get("plan")
    active = plan.active_steps() if plan else []
    if plan is None or (data is None and any(get_capability(step.capability_id).dataset_required for step in active)):
        return failure("prepare_execution", IssueCode.INTERNAL_ERROR, "Controlled internal error during validation.")
    pending = state.get("pending")
    continues = bool(state.get("continues_pending"))
    approved: dict[str, dict] = {}
    collected: dict[str, dict] = {}
    errors: list[Issue] = []
    warnings: list[Issue] = []
    missing: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    for step in active:
        capability = get_capability(step.capability_id)
        step_data = data if capability.dataset_required else None
        if continues and pending is not None and pending.plan_id == plan.plan_id and any(
                step.step_id == item.step_id and step.operation == item.operation
                for item in pending.plan_steps) and pending.awaiting_step_id in {step.step_id, None}:
            capability = replace(capability, parameters=tuple(
                replace(spec, required=True) if spec.name in pending.missing_fields else spec
                for spec in capability.parameters))
        result = resolve_parameters(capability, state["step_arguments"].get(step.step_id, {}), step_data, tables)
        scope_errors = _check_scope(step, data) if step.scope_columns else []
        table_errors = _table_issues(capability, result.approved, tables) if result.valid else []
        collected[step.step_id] = result.collected
        step_errors = [issue.model_copy(update={"step_id": step.step_id})
                       for issue in [*result.issues, *scope_errors, *table_errors]]
        if step_errors and skippable(plan, step):
            # An optional supporting step that cannot be validated is dropped and declared; it never blocks the rest.
            skipped[step.step_id] = "Not executed: " + "; ".join(dict.fromkeys(issue.message for issue in step_errors[:2]))
            continue
        errors.extend(step_errors)
        warnings.extend(issue.model_copy(update={"step_id": step.step_id}) for issue in result.warnings)
        if result.missing_fields:
            missing[step.step_id] = result.missing_fields
        if result.valid and not scope_errors and not table_errors:
            approved[step.step_id] = result.approved

    first_failing = next((issue.step_id for issue in errors), None)
    alternative = _categorical_chart_alternative(plan, errors, data)
    if alternative is not None:
        return alternative
    if errors:
        failing_step = plan.step(first_failing)
        awaited = failing_step.capability_id if failing_step else None
        table_codes = {IssueCode.NO_TABLE, IssueCode.TABLE_AMBIGUOUS, IssueCode.INVALID_TABLE}
        awaiting = "table" if errors[0].code in table_codes else "parameters"
        return {
            "status": WorkflowStatus.NEEDS_USER_INPUT,
            "awaiting": awaiting,
            "awaiting_step_id": first_failing,
            "capability_id": awaited,
            "validation_errors": [issue.model_dump(mode="json") for issue in errors],
            "validation_warnings": [issue.model_dump(mode="json") for issue in warnings],
            "step_collected": collected,
            "collected_arguments": collected.get(first_failing, {}),
            "missing_fields": missing.get(first_failing, []),
            "trace": trace_step("prepare_execution", WorkflowStatus.NEEDS_USER_INPUT.value, WorkflowStatus.NEEDS_USER_INPUT),
        }
    if skipped:
        plan = skip_optional_steps(plan, skipped)
        active = plan.active_steps()
    dataset_revision = state.get("dataset_fingerprint")
    revisions: dict[str, dict[str, str | None]] = {}
    approvals: dict[str, str] = {}
    for step in active:
        capability = get_capability(step.capability_id)
        scope, revision = input_scope_revision(capability, approved[step.step_id], dataset_revision, tables,
                                               state.get("source_table"))
        revisions[step.step_id] = {"scope": scope, "revision": revision}
        approvals[step.step_id] = approval_signature(plan.plan_id, step, approved[step.step_id], revision, scope)
    return {
        "status": WorkflowStatus.OK,
        "awaiting": None,
        "awaiting_step_id": None,
        "step_arguments": approved,
        "step_collected": collected,
        "approvals": approvals,
        "step_revisions": revisions,
        "step_index": 0,
        "evidence": [],
        "validation_warnings": [issue.model_dump(mode="json") for issue in warnings],
        **({"plan": plan, "plan_support": plan.support,
            "validation_information": [f"{OPERATION_REGISTRY[plan.step(step_id).operation].method_name}: {reason}"
                                       for step_id, reason in skipped.items()]} if skipped else {}),
        "trace": trace_step("prepare_execution", "OK", step_count=len(approvals), **({"skipped": sorted(skipped)} if skipped else {})),
    }
