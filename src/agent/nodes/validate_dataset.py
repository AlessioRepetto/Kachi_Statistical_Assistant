from __future__ import annotations

import pandas as pd

from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.capability_registry import get_capability
from src.agent.planning import apply_conditions, skip_optional_steps, skippable
from src.agent.schemas import IssueCode, StepResolution, WorkflowStatus
from src.agent.state import AgentState, failure, trace_step
from src.agent.validation import check_dataset_contract, validate_dataset_structure


def validate_dataset_for_plan_node(state: AgentState, data: pd.DataFrame | None) -> AgentState:
    """Structure checks (only when a step needs the dataset), condition activation, then each dataset contract."""
    plan = state["plan"]
    needs_dataset = any(get_capability(step.capability_id).dataset_required for step in plan.active_steps())
    structure = validate_dataset_structure(data) if needs_dataset else None
    if structure is not None and not structure.valid:
        return {"status": WorkflowStatus.NEEDS_USER_INPUT, "awaiting": "dataset_fix",
                "validation_errors": [issue.model_dump(mode="json") for issue in structure.errors],
                "trace": trace_step("validate_dataset", "NEEDS_USER_INPUT", WorkflowStatus.NEEDS_USER_INPUT)}

    columns = [str(column) for column in data.columns] if needs_dataset else []
    plan = apply_conditions(plan, state["interpretation"], columns)
    needs = [step for step in plan.steps if step.resolution == StepResolution.NEEDS_INFORMATION]
    if needs:
        step = needs[0]
        return {**failure("validate_dataset", IssueCode.INFORMATION_NEEDED, step.reason or "A clarification is needed.",
                          step_id=step.step_id),
                "plan": plan, "awaiting": "goal", "awaiting_step_id": step.step_id,
                "missing_fields": ["order_column"]}

    errors = []
    warnings = []
    skipped: dict[str, str] = {}
    structural = {issue.message for issue in structure.warnings} if structure is not None else set()
    for step in plan.active_steps():
        capability = get_capability(step.capability_id)
        if not capability.dataset_required:
            continue
        result = check_dataset_contract(capability, data)
        if result.errors and skippable(plan, step):
            skipped[step.step_id] = "Not executed: " + "; ".join(dict.fromkeys(issue.message for issue in result.errors[:2]))
            continue
        errors.extend(issue.model_copy(update={"step_id": step.step_id}) for issue in result.errors)
        warnings.extend(issue.model_copy(update={"step_id": step.step_id}) for issue in result.warnings
                        if issue.message not in structural)
    if skipped and not errors:
        plan = skip_optional_steps(plan, skipped)
    skipped = [step for step in plan.steps if step.resolution == StepResolution.NOT_APPLICABLE]
    information = (list(structure.information) if structure is not None else []) + [
        f"{OPERATION_REGISTRY[step.operation].method_name}: {step.reason}" for step in skipped]
    status = WorkflowStatus.NEEDS_USER_INPUT if errors else WorkflowStatus.OK
    structure_warnings = list(structure.warnings) if structure is not None else []
    return {
        "status": status,
        "plan": plan,
        "plan_support": plan.support,
        "awaiting": "dataset_fix" if errors else None,
        "awaiting_step_id": errors[0].step_id if errors else None,
        "validation_errors": [issue.model_dump(mode="json") for issue in errors],
        "validation_warnings": [issue.model_dump(mode="json") for issue in [*structure_warnings, *warnings]],
        "validation_information": information,
        "trace": trace_step("validate_dataset", status.value, status, support=plan.support.value),
    }
