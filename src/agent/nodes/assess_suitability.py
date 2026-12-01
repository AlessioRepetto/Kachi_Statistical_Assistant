"""Methodological suitability gate: runs after the dataset contracts and before parameter approval and execution.

It applies the approved suitability rules (analysis_knowledge) to the deterministic variable profiles. It never
substitutes a method and never chooses a variable: an unsuitable pairing the user stated stops the plan with the
methodological reason; an unscoped IQR check is only narrowed to the numeric columns for which it is meaningful
(disclosed), and a caution becomes a warning, never a block."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.analysis_knowledge import (
    ASSOCIATION_OPERATIONS,
    OPERATION_REGISTRY,
    PARAMETER_ROLES,
    ROLE_EXEMPT_OPERATIONS,
    suitability_rule,
)
from src.agent.capability_registry import get_capability
from src.agent.planning import skip_optional_steps, skippable, step_arguments
from src.agent.schemas import Issue, IssueCode, PlanStep, StepResolution, WorkflowStatus
from src.agent.state import AgentState, trace_step
from src.agent.variable_profile import HIGH_CARDINALITY, StatisticalType, Suitability, VariableProfile, profile_dataset


def assess_variable(operation: str, role: str, profile: VariableProfile) -> tuple[Suitability, str]:
    """Verdict and English reason for one variable in one role. Types the capability contract already judges
    (constant, all-missing, datetime, text where numbers are required) are left to the capability validators."""
    if (role == "group" and profile.statistical_type == StatisticalType.CATEGORICAL
            and profile.distinct_count > HIGH_CARDINALITY):
        return (Suitability.SUITABLE_WITH_CAUTION,
                f"has {profile.distinct_count} levels: with many small groups the comparison loses power and readability")
    rule = suitability_rule(role, profile.statistical_type, operation)
    return (rule.verdict, rule.reason) if rule is not None else (Suitability.SUITABLE, "")


def _roles_of(step: PlanStep, capability) -> list[tuple[str, str]]:
    """(parameter, role) pairs of a step; plots and the descriptive per-group summary are not judged."""
    if step.operation.startswith("plot_") or step.operation in ROLE_EXEMPT_OPERATIONS:
        return []
    pairs = [(spec.name, PARAMETER_ROLES[spec.name]) for spec in capability.parameters if spec.name in PARAMETER_ROLES]
    if step.operation in ASSOCIATION_OPERATIONS and any(spec.name == "columns" for spec in capability.parameters):
        pairs.append(("columns", "association"))
    return pairs


def _columns(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [item for item in items if isinstance(item, str)]


def _unsuitable_issue(step: PlanStep, field: str, column: str, role: str, reason: str) -> Issue:
    method = OPERATION_REGISTRY[step.operation].method_name
    return Issue(code=IssueCode.UNSUITABLE_VARIABLE, field=field, step_id=step.step_id,
                 message=(f"{method} is not suitable with “{column}”: {reason}. I did not run the analysis nor use "
                          "another one in its place: specify a suitable variable or another objective."),
                 details={"column": column, "role": role, "verdict": Suitability.UNSUITABLE.value})


def _caution_issue(step: PlanStep, column: str, role: str, reason: str) -> Issue:
    method = OPERATION_REGISTRY[step.operation].method_name
    return Issue(code=IssueCode.METHOD_CAUTION, step_id=step.step_id, message=f"{method} su «{column}»: {reason}.",
                 details={"column": column, "role": role, "verdict": Suitability.SUITABLE_WITH_CAUTION.value})


def assess_suitability_node(state: AgentState, data: pd.DataFrame | None) -> AgentState:
    plan = state["plan"]
    steps = [step for step in plan.active_steps() if get_capability(step.capability_id).dataset_required]
    profiles = profile_dataset(data) if steps else {}
    errors: list[Issue] = []
    warnings: list[Issue] = []
    information: list[str] = []
    skipped: dict[str, str] = {}
    updates: dict[str, PlanStep] = {}
    interpretation = state.get("interpretation") or {}
    for step in steps:
        capability = get_capability(step.capability_id)
        found: list[Issue] = []
        if step.operation == "detect_outliers":
            scope = step.scope_columns or [name for name, item in profiles.items()
                                           if pd.api.types.is_numeric_dtype(data[name])]
            kept: list[str] = []
            excluded: list[str] = []
            for column in scope:
                if column not in profiles:
                    kept.append(column)  # a missing/non-numeric column is the contract's business, not methodology's
                    continue
                verdict, reason = assess_variable(step.operation, "outlier_target", profiles[column])
                if verdict == Suitability.UNSUITABLE:
                    if step.scope_columns:
                        found.append(_unsuitable_issue(step, "columns", column, "outlier_target", reason))
                    excluded.append(column)
                else:
                    kept.append(column)
                    if verdict == Suitability.SUITABLE_WITH_CAUTION:
                        warnings.append(_caution_issue(step, column, "outlier_target", reason))
            if not step.scope_columns and excluded and not found:
                if kept:
                    updates[step.step_id] = step.model_copy(update={"scope_columns": kept})
                    information.append("IQR rule: I excluded the columns for which it is not meaningful (two-valued flags or "
                                       "identifiers): " + ", ".join(excluded) + ".")
                else:
                    found.append(_unsuitable_issue(step, "columns", ", ".join(excluded), "outlier_target",
                                                   "no numeric column is suitable for the IQR rule"))
        else:
            arguments, _ = step_arguments(step, interpretation, state.get("pending"), bool(state.get("continues_pending")))
            for field, role in _roles_of(step, capability):
                for column in _columns(arguments.get(field)):
                    profile = profiles.get(column)
                    if profile is None:
                        continue
                    verdict, reason = assess_variable(step.operation, role, profile)
                    if verdict in {Suitability.UNSUITABLE, Suitability.NEEDS_SEMANTIC_CONFIRMATION}:
                        found.append(_unsuitable_issue(step, field, column, role, reason))
                    elif verdict == Suitability.SUITABLE_WITH_CAUTION:
                        warnings.append(_caution_issue(step, column, role, reason))
        if found and skippable(plan, step):
            skipped[step.step_id] = "Not executed: " + found[0].message
        else:
            errors.extend(found)

    new_plan = plan
    if updates and not errors:
        new_plan = plan.model_copy(update={"steps": [updates.get(step.step_id, step) for step in plan.steps]})
    if skipped and not errors:
        new_plan = skip_optional_steps(new_plan, skipped)
    skipped_steps = [step for step in new_plan.steps if step.resolution == StepResolution.NOT_APPLICABLE
                     and step.step_id in skipped]
    information.extend(f"{OPERATION_REGISTRY[step.operation].method_name}: {step.reason}" for step in skipped_steps)
    status = WorkflowStatus.NEEDS_USER_INPUT if errors else WorkflowStatus.OK
    update: AgentState = {
        "status": status, "plan": new_plan, "plan_support": new_plan.support,
        "variable_profiles": {name: item.model_dump(mode="json") for name, item in profiles.items()},
        "validation_warnings": [issue.model_dump(mode="json") for issue in warnings],
        "validation_information": information,
        "trace": trace_step("assess_suitability", status.value, status, cautions=len(warnings), blocked=len(errors)),
    }
    if errors:
        update.update(validation_errors=[issue.model_dump(mode="json") for issue in errors], awaiting="dataset_fix",
                      awaiting_step_id=errors[0].step_id)
    return update
