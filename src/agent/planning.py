from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from src.agent.analysis_knowledge import CONDITIONS, GOAL_REGISTRY, OPERATION_REGISTRY, PARAMETER_ROLES
from src.agent.capability_registry import get_capability
from src.agent.schemas import (
    AnalysisPlanProposal,
    IssueCode,
    Ordering,
    PendingRequest,
    PendingStep,
    PlanStep,
    PlanStepProposal,
    PlanSupport,
    RequestInterpretation,
    ResolvedPlan,
    StepResolution,
)


MAX_PLAN_STEPS = 5

# Reviewable mapping from abstract operations to executable capabilities. None means "not executable by the agent".
OPERATION_CAPABILITY: dict[str, str | None] = {
    "describe_numeric_distribution": "numeric_summary",
    "describe_categorical_distribution": "categorical_summary",
    "describe_numeric_by_group": "grouped_numeric_summary",
    "profile_data_quality": "data_quality_profile",
    "detect_outliers": "iqr_outliers",
    "test_normality_shapiro": "normality_shapiro",
    "test_normality_anderson": "normality_anderson",
    "compare_mean_to_target": "one_sample_ttest",
    "compare_two_group_means": "two_sample_ttest",
    "compare_two_group_distributions": "mann_whitney_test",
    "compare_paired_means": "paired_ttest",
    "compare_paired_distributions": "wilcoxon_test",
    "test_one_proportion_counts": "one_proportion_test_counts",
    "test_two_proportions_counts": "two_proportion_test_counts",
    "test_one_proportion_dataset": "one_proportion_test_dataset",
    "test_two_proportions_dataset": "two_proportion_test_dataset",
    "test_categorical_independence": "chi_square_test_dataset",
    "compare_group_means_anova": "one_way_anova",
    "analyze_two_factor_anova": "two_way_anova",
    "assess_numeric_association": "correlation_matrix",
    "fit_simple_regression": "simple_linear_regression",
    "fit_multiple_regression": "multiple_linear_regression",
    "select_regression_columns": "multiple_regression_selection",
    "fit_logistic_regression": "logistic_regression",
    "select_logistic_columns": "logistic_regression_selection",
    "rank_category_contributions": "pareto_analysis",
    "assess_process_stability": None,
    "imr_chart": "imr_chart",
    "xbar_r_chart": "xbar_r_chart",
    "p_chart": "p_chart",
    "c_chart": "c_chart",
    "assess_normal_process_capability": "normal_capability",
    "prioritize_inputs_cause_effect": "cause_effect_matrix",
    "prioritize_failure_modes_fmea": "fmea_rpn",
    "design_factorial_experiment": "doe_full_factorial_2level_design",
    "analyze_doe_main_effects": "doe_main_effects",
    "analyze_doe_interactions": "doe_two_factor_interactions",
    "fit_doe_model": "doe_linear_model",
    "optimize_doe_response": "doe_response_optimization",
    "plot_histogram": "histogram_chart",
    "plot_boxplot": "boxplot_chart",
    "plot_bar_chart": "bar_chart",
    "plot_scatter": "scatter_chart",
    "plot_line": "line_chart",
    "plot_correlation_heatmap": "correlation_heatmap",
}

# Operations resolved through the structure of the observations declared by the user, never inferred.
STRUCTURE_RESOLVED = {"assess_process_stability"}
STABILITY_BY_STRUCTURE = {
    "individual_measurements": "imr_chart",
    "rational_subgroups": "xbar_r_chart",
    "defective_proportions": "p_chart",
    "defect_counts": "c_chart",
}
STRUCTURE_QUESTION = (
    "To assess stability we need to know the structure of the observations: individual measurements in order, "
    "rational subgroups, proportions of defective units or counts of defects per unit. "
    "Which one describes your data?")

CAPABILITY_OPERATION = {capability: operation for operation, capability in OPERATION_CAPABILITY.items() if capability}

# Operations whose executor summarises every column of one kind; explicit columns are applied as a local projection.
PROJECTION_OPERATIONS = {
    "describe_numeric_distribution": "numeric",
    "detect_outliers": "numeric",
    "describe_categorical_distribution": "categorical",
}


# Response modes that restrict the operations a planner may add on its own (explicit/direct operations are never dropped).
VISUAL_OPERATIONS = frozenset(op for op in OPERATION_CAPABILITY if op.startswith("plot_"))
MODE_OPERATIONS: dict[str, frozenset[str]] = {
    "visual": VISUAL_OPERATIONS,
    "descriptive": VISUAL_OPERATIONS | {"describe_numeric_distribution", "describe_categorical_distribution",
                                        "describe_numeric_by_group", "profile_data_quality", "detect_outliers"},
}


class PlanError(Exception):
    """A plan that cannot be accepted. `kind` tells the recovery logic why (structure errors are never recovered)."""

    def __init__(self, code: IssueCode, message: str, kind: str = "structure"):
        super().__init__(message)
        self.code = code
        self.message = message
        self.kind = kind


def requested_operations(interpretation: RequestInterpretation) -> set[str]:
    """Operations the user asked for: named methods and operations whose result the question asks for directly."""
    return set(interpretation.explicit_operations) | set(interpretation.direct_operations)


OUTCOME_KEYS = {"response_col", "value_col", "y_col", "numeric_col", "column", "columns"}


def non_outcome_values(arguments: dict[str, Any]) -> set[str]:
    """String values the user gave to a role other than the response (group, factor, predictor, order...): such a
    column is named for its current role and does not become the outcome of the problem."""
    values: set[str] = set()
    for key, value in arguments.items():
        if key in OUTCOME_KEYS:
            continue
        values.update(item for item in (value if isinstance(value, list) else [value]) if isinstance(item, str))
    return values


def operation_available(operation_id: str) -> bool:
    return get_capability(OPERATION_CAPABILITY.get(operation_id)) is not None


def explicit_plan(interpretation: RequestInterpretation) -> AnalysisPlanProposal | None:
    """Minimal plan of the operations the user named, in the order named, without a model call.

    Still an untrusted proposal for `validate_plan`. Only the column scope of a projection step comes from the user's
    own arguments; every other argument is merged by `step_arguments` and validated before any execution."""
    operations = list(dict.fromkeys([*interpretation.explicit_operations, *interpretation.direct_operations]))
    if not operations:
        return None
    stated = interpretation.proposed_arguments
    # Variables the user named that no other role of the message takes: the only candidates for a column the operation needs.
    named = [name for name in dict.fromkeys(interpretation.target_variables) if name not in non_outcome_values(stated)]
    steps = []
    for index, operation in enumerate(operations, start=1):
        variables: dict[str, Any] = {}
        if operation in PROJECTION_OPERATIONS:
            variables = {key: stated[key] for key in ("columns", "column") if key in stated}
            if not variables and named:
                variables = {"columns": list(named)}
        else:
            parameter = accepted_name(operation, "column")
            if parameter and "column" not in stated and parameter not in stated and len(named) == 1:
                variables = {"column": named[0]}
        steps.append(PlanStepProposal(step_id=f"s{index}", operation=operation,
                                      purpose=OPERATION_REGISTRY[operation].method_name, variables=variables))
    return AnalysisPlanProposal(goal_id="explicit_methods", steps=steps)


def accepted_name(operation: str, key: str) -> str | None:
    """Name under which a step of `operation` takes the user's value `key`, or None when the step has no such role.

    The abstract «column» of a plan maps to the only numeric column parameter; a projection step keeps «column(s)»
    as its column scope."""
    if operation in PROJECTION_OPERATIONS:
        return key if key in {"column", "columns"} else None
    capability = get_capability(OPERATION_CAPABILITY.get(operation))
    if capability is None:
        return None
    names = {spec.name for spec in capability.parameters}
    if key in names:
        return key
    if key == "column":
        numeric = [spec.name for spec in capability.parameters if spec.kind == "numeric_column"]
        return numeric[0] if len(numeric) == 1 else None
    return None


_ABSENT = object()


def route_updates(steps: list[PendingStep], updates: dict[str, Any],
                  expected_step_id: str | None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Assign each value the user states in a resumed turn to the step(s) it belongs to.

    A value equal to the current one changes nothing. One compatible step takes it; several steps sharing the same
    current value take it together (the same variable corrected everywhere); otherwise the expected step takes it,
    and without one the key is returned as ambiguous: the user is asked, no step is modified by guess."""
    routed: dict[str, dict[str, Any]] = {}
    ambiguous: list[str] = []
    for key, value in updates.items():
        targets = []
        for step in steps:
            name = accepted_name(step.operation, key)
            if name is None:
                continue
            current = {**step.variables, **step.arguments}.get(name, _ABSENT)
            if current != value:
                targets.append((step, name, current))
        if len(targets) > 1:
            shared = {json.dumps(None if current is _ABSENT else [current], sort_keys=True, default=str)
                      for _, _, current in targets}
            if len(shared) > 1 or targets[0][2] is _ABSENT:
                expected = [item for item in targets if item[0].step_id == expected_step_id]
                if not expected:
                    ambiguous.append(key)
                    continue
                targets = expected
        for step, name, _ in targets:
            routed.setdefault(step.step_id, {})[name] = value
    return routed, ambiguous


def outcome_parameter(capability_id: str | None) -> str | None:
    """The required numeric parameter that carries the response (Y) of a capability, when it is unique."""
    capability = get_capability(capability_id)
    if capability is None:
        return None
    names = [spec.name for spec in capability.parameters if spec.required and spec.kind == "numeric_column"
             and (PARAMETER_ROLES.get(spec.name) == "response" or spec.name == "column")]
    return names[0] if len(names) == 1 else None


def reuse_outcome(plan: ResolvedPlan, proposals: dict[str, dict[str, Any]], outcome: str | None,
                  columns: set[str], interpretation: dict | None = None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Complete only the response role of a step with the Y the user stated explicitly (already verified by the caller).

    Nothing else is reused: predictors, groups, limits, order and targets stay the user's choice. Skipped when the Y no
    longer exists in the dataset, when the role already has a value, when the message names another variable that no
    other role takes, or when the Y is the column the step uses for another role. Returns the proposals and the
    operations that received it."""
    if not outcome or outcome not in columns:
        return proposals, []
    stated = interpretation or {}
    taken = non_outcome_values(stated.get("proposed_arguments") or {})
    if any(name != outcome and name not in taken for name in stated.get("target_variables", [])):
        return proposals, []
    updated = {step_id: dict(arguments) for step_id, arguments in proposals.items()}
    reused: list[str] = []
    for step in plan.active_steps():
        parameter = outcome_parameter(step.capability_id)
        arguments = updated.setdefault(step.step_id, {})
        if parameter is None or arguments.get(parameter) not in (None, ""):
            continue
        if outcome in {item for value in arguments.values() for item in (value if isinstance(value, list) else [value])
                       if isinstance(item, str)}:
            continue
        arguments[parameter] = outcome
        reused.append(step.operation)
    return (updated, reused) if reused else (proposals, [])


def _user_stated_variables(variables: dict[str, Any], interpretation: RequestInterpretation) -> dict[str, Any]:
    stated, names = interpretation.proposed_arguments, set(interpretation.target_variables)
    kept = {}
    for key, value in variables.items():
        if key in stated and stated[key] == value:
            kept[key] = value
        elif isinstance(value, str) and value in names:
            kept[key] = value
        elif isinstance(value, list) and value and all(isinstance(item, str) and item in names for item in value):
            kept[key] = value
    return kept


def _has_cycle(steps: list[Any]) -> bool:
    graph = {step.step_id: list(step.depends_on) for step in steps}
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        if state.get(node) == 1:
            return True
        if state.get(node) == 2:
            return False
        state[node] = 1
        if any(visit(parent) for parent in graph[node]):
            return True
        state[node] = 2
        return False

    return any(visit(node) for node in graph)


def _filter_by_mode(steps: list[Any], interpretation: RequestInterpretation, notes: list[str] | None) -> list[Any]:
    """Drop the operations the planner added that do not fit the declared response mode (requested ones stay)."""
    allowed = MODE_OPERATIONS.get(interpretation.response_mode.value)
    if allowed is None:
        return steps
    requested = requested_operations(interpretation)
    kept = [step for step in steps if step.operation in requested or step.operation in allowed]
    dropped = {step.step_id for step in steps} - {step.step_id for step in kept}
    if dropped and notes is not None:
        notes.extend(sorted({OPERATION_REGISTRY[step.operation].method_name for step in steps if step.step_id in dropped}))
    if not kept:
        raise PlanError(IssueCode.INVALID_PLAN,
                        "No operation of the plan is compatible with the requested answer type.", kind="empty_after_mode")
    return [step.model_copy(update={"depends_on": [parent for parent in step.depends_on if parent not in dropped]})
            for step in kept]


def validate_plan(proposal: AnalysisPlanProposal, interpretation: RequestInterpretation, *,
                  from_planner: bool = True, mode_notes: list[str] | None = None,
                  normalized: list[str] | None = None) -> list[PlanStep]:
    """Fail-closed checks of an untrusted abstract plan; returns steps with Python-decided essentiality/conditions.

    Essentiality does not depend on the goal the model happened to choose: an operation is essential when the goal
    declares it so or when the user requested it (named method or directly requested result)."""
    goal = GOAL_REGISTRY.get(proposal.goal_id)
    if goal is None:
        raise PlanError(IssueCode.INVALID_PLAN, "The proposed objective does not belong to the approved knowledge.")
    steps = proposal.steps
    if len(steps) > MAX_PLAN_STEPS:
        raise PlanError(IssueCode.INVALID_PLAN, f"The plan exceeds the limit of {MAX_PLAN_STEPS} steps.")
    ids = [step.step_id for step in steps]
    if len(ids) != len(set(ids)):
        raise PlanError(IssueCode.INVALID_PLAN, "The step identifiers are not unique.")
    for step in steps:
        if step.operation not in OPERATION_REGISTRY:
            raise PlanError(IssueCode.UNKNOWN_CAPABILITY,
                            "The proposed operation is not among those available: I did not run any analysis.")
    steps = _filter_by_mode(steps, interpretation, mode_notes)
    ids = [step.step_id for step in steps]
    for step in steps:
        if step.condition is not None and step.condition not in CONDITIONS and normalized is not None:
            # Advisory: the condition is always recomputed from the approved goal, an unknown label has no effect.
            normalized.append("condition")
        if any(parent not in ids or parent == step.step_id for parent in step.depends_on):
            raise PlanError(IssueCode.INVALID_PLAN, "The plan contains invalid dependencies.")
    if _has_cycle(steps):
        raise PlanError(IssueCode.INVALID_PLAN, "The plan contains cyclic dependencies.")
    for index, step in enumerate(steps):
        if any(parent not in ids[:index] for parent in step.depends_on):
            raise PlanError(IssueCode.INVALID_PLAN, "A step depends on a later step.")

    explicit = requested_operations(interpretation)
    seen = set()
    resolved = []
    for step in steps:
        allowed = explicit if goal.open_ended else set(goal.operations) | explicit
        if step.operation not in allowed:
            raise PlanError(IssueCode.INVALID_PLAN,
                            "An operation of the plan is not relevant to the recognized objective.", kind="not_pertinent")
        variables = _user_stated_variables(step.variables, interpretation) if from_planner else dict(step.variables)
        signature = json.dumps([step.operation, variables], sort_keys=True, default=str)
        if signature in seen:
            raise PlanError(IssueCode.INVALID_PLAN, "The plan contains duplicate equivalent steps.")
        seen.add(signature)
        essential = step.operation in goal.essential or step.operation in explicit
        scope = []
        if step.operation in PROJECTION_OPERATIONS:
            columns = variables.get("columns")
            if isinstance(columns, list):
                scope = [item for item in columns if isinstance(item, str)]
            elif isinstance(variables.get("column"), str):
                scope = [variables["column"]]
        resolved.append(PlanStep(
            step_id=step.step_id, operation=step.operation, purpose=step.purpose, essential=essential,
            condition=goal.condition_for(step.operation), depends_on=list(step.depends_on),
            expected_limits=step.expected_limits, variables=variables, scope_columns=list(dict.fromkeys(scope)),
        ))
    missing = explicit - {step.operation for step in resolved}
    if missing:
        raise PlanError(IssueCode.INVALID_PLAN, "The plan does not include a method requested by the user.",
                        kind="missing_requested")
    if not any(step.essential for step in resolved):
        raise PlanError(IssueCode.INVALID_PLAN, "The plan contains no step essential for the objective.",
                        kind="no_essential")
    return resolved


def resolve_plan(steps: list[PlanStep], goal_id: str, plan_id: str | None = None,
                 interpretation: dict | None = None) -> ResolvedPlan:
    """Map abstract steps to live registered capabilities; never substitutes a similar tool."""
    structure = (interpretation or {}).get("data_structure", "unknown")
    resolved: list[PlanStep] = []
    by_id: dict[str, PlanStep] = {}
    for step in steps:
        capability_id = OPERATION_CAPABILITY.get(step.operation)
        if step.operation in STRUCTURE_RESOLVED:
            capability_id = STABILITY_BY_STRUCTURE.get(structure)
        capability = get_capability(capability_id)
        update: dict[str, Any] = {}
        blocked_parent = next((by_id[parent] for parent in step.depends_on
                               if by_id[parent].resolution != StepResolution.SUPPORTED), None)
        if step.operation in STRUCTURE_RESOLVED and capability_id is None:
            if step.essential:
                update = {"resolution": StepResolution.NEEDS_INFORMATION, "capability_id": None,
                          "reason": STRUCTURE_QUESTION}
            else:
                update = {"resolution": StepResolution.NOT_APPLICABLE, "capability_id": None,
                          "reason": "Not executed: the structure of the observations was not declared."}
        elif capability is None:
            method = OPERATION_REGISTRY[step.operation].method_name
            update = {"resolution": StepResolution.UNSUPPORTED, "capability_id": None,
                      "reason": f"{method} is not available among the assistant's capabilities."}
        elif blocked_parent is not None:
            update = {"resolution": StepResolution.NOT_APPLICABLE, "capability_id": None,
                      "reason": "It depends on an analysis that is not available or not applicable."}
        else:
            update = {"resolution": StepResolution.SUPPORTED, "capability_id": capability.id}
        item = step.model_copy(update=update)
        by_id[item.step_id] = item
        resolved.append(item)
    return ResolvedPlan(plan_id=plan_id or uuid.uuid4().hex[:12], goal_id=goal_id,
                        support=plan_support(resolved), steps=resolved)


def plan_support(steps: list[PlanStep]) -> PlanSupport:
    open_states = {StepResolution.SUPPORTED, StepResolution.NEEDS_INFORMATION}
    if any(step.essential and step.resolution not in open_states for step in steps):
        return PlanSupport.NONE
    supported = [step for step in steps if step.resolution == StepResolution.SUPPORTED]
    asking = any(step.resolution == StepResolution.NEEDS_INFORMATION for step in steps)
    if not supported:
        return PlanSupport.PENDING if asking else PlanSupport.NONE
    if any(step.essential and step.resolution == StepResolution.NEEDS_INFORMATION for step in steps):
        return PlanSupport.PENDING
    return PlanSupport.COMPLETE if len(supported) == len(steps) else PlanSupport.PARTIAL


def skippable(plan: ResolvedPlan, step: PlanStep) -> bool:
    """A step that is not essential and on which no essential step depends may be dropped without blocking the plan."""
    return not step.essential and not any(step.step_id in other.depends_on and other.essential for other in plan.steps)


def skip_optional_steps(plan: ResolvedPlan, reasons: dict[str, str]) -> ResolvedPlan:
    """Mark optional steps that failed validation as not applicable (declared, never executed) and their dependents."""
    steps: list[PlanStep] = []
    by_id: dict[str, PlanStep] = {}
    for step in plan.steps:
        update: dict[str, Any] = {}
        if step.step_id in reasons:
            update = {"resolution": StepResolution.NOT_APPLICABLE, "reason": reasons[step.step_id]}
        elif step.resolution == StepResolution.SUPPORTED and any(
                by_id[parent].resolution != StepResolution.SUPPORTED for parent in step.depends_on if parent in by_id):
            update = {"resolution": StepResolution.NOT_APPLICABLE, "reason": "It depends on an analysis that cannot be run."}
        item = step.model_copy(update=update)
        by_id[item.step_id] = item
        steps.append(item)
    return plan.model_copy(update={"steps": steps, "support": plan_support(steps)})


def essential_gaps(plan: ResolvedPlan) -> list[PlanStep]:
    return [step for step in plan.steps
            if step.essential and step.resolution not in {StepResolution.SUPPORTED, StepResolution.NEEDS_INFORMATION}]


def information_needed(plan: ResolvedPlan) -> list[PlanStep]:
    return [step for step in plan.steps if step.resolution == StepResolution.NEEDS_INFORMATION]


def evaluate_condition(condition: str, interpretation: RequestInterpretation | dict, columns: list[str]) -> tuple[str, str]:
    """Return ("true"|"false"|"unknown", reason). Only user statements checked against the dataset count."""
    ordering = interpretation["ordering"] if isinstance(interpretation, dict) else interpretation.ordering.value
    order_column = interpretation["order_column"] if isinstance(interpretation, dict) else interpretation.order_column
    if condition == "time_order_confirmed":
        if ordering == Ordering.ABSENT.value:
            return "false", "The user indicated that there is no time order."
        if ordering == Ordering.ROW_ORDER.value:
            return "true", "The user declared that the rows are already in chronological order."
        if ordering == Ordering.CONFIRMED.value:
            if order_column in columns:
                return "true", f"Order confirmed by the user through column '{order_column}'."
            return "unknown", "The specified order column is not present in the dataset."
        return "unknown", "It was not confirmed which column defines the time order."
    return "unknown", "Condition not recognized."


def apply_conditions(plan: ResolvedPlan, interpretation: dict, columns: list[str]) -> ResolvedPlan:
    """Activate or skip conditional steps once the dataset is known (false and unknown are distinct)."""
    steps: list[PlanStep] = []
    by_id: dict[str, PlanStep] = {}
    for step in plan.steps:
        update: dict[str, Any] = {}
        if step.condition:
            state, reason = evaluate_condition(step.condition, interpretation, columns)
            update["condition_state"] = state
            if step.resolution == StepResolution.SUPPORTED and state != "true":
                if state == "unknown" and step.essential:
                    update.update(resolution=StepResolution.NEEDS_INFORMATION, reason=reason)
                else:
                    update.update(resolution=StepResolution.NOT_APPLICABLE,
                                  reason=("Skipped: " if state == "false" else "Not executed, unknown condition: ") + reason)
            elif step.resolution == StepResolution.UNSUPPORTED:
                update["reason"] = f"{step.reason} {reason}"
        elif any(by_id[parent].resolution != StepResolution.SUPPORTED for parent in step.depends_on
                 if parent in by_id) and step.resolution == StepResolution.SUPPORTED:
            update.update(resolution=StepResolution.NOT_APPLICABLE, reason="It depends on an analysis that cannot be run.")
        item = step.model_copy(update=update)
        by_id[item.step_id] = item
        steps.append(item)
    return plan.model_copy(update={"steps": steps, "support": plan_support(steps)})


def step_arguments(step: PlanStep, interpretation: dict, pending: PendingRequest | None,
                   continues: bool) -> tuple[dict[str, Any], int]:
    """Merge proposals for one step: previous snapshot < what the user states now < step variables.

    A step resumed from the snapshot receives the user's new values only through its own variables (routed to the
    step they belong to by `route_updates`), never from the turn's arguments as a whole: a value stated now beats the
    old one, and an update meant for one step does not alter the others.

    Returns the arguments allowed by the capability and the number of ignored (non-parameter) keys."""
    capability = get_capability(step.capability_id)
    allowed = {spec.name for spec in capability.parameters} if capability else set()
    merged: dict[str, Any] = {}
    previous = None
    unrouted: set[str] = set()
    if continues and pending is not None and pending.plan_id:
        previous = next((item for item in pending.plan_steps
                         if item.step_id == step.step_id and item.operation == step.operation), None)
    if previous is not None:
        merged.update(previous.arguments)
        unrouted = {key for key in interpretation.get("proposed_arguments", {}) if accepted_name(step.operation, key) is None}
    else:
        merged.update(interpretation.get("proposed_arguments", {}))
    merged.update(step.variables)
    if capability is not None and "column" in merged and "column" not in allowed:
        # Abstract plans name a single variable "column"; map it to the capability's only numeric column parameter.
        numeric = [spec.name for spec in capability.parameters if spec.kind == "numeric_column"]
        if len(numeric) == 1 and numeric[0] not in merged:
            merged[numeric[0]] = merged.pop("column")
    if "order_mode" in allowed and "order_mode" not in merged:
        # Order declared by the user in the interpretation; still validated against the dataset before approval.
        ordering = interpretation.get("ordering")
        if ordering == Ordering.CONFIRMED.value and interpretation.get("order_column"):
            merged.update(order_mode="column", order_col=interpretation["order_column"])
        elif ordering == Ordering.ROW_ORDER.value:
            merged.update(order_mode="row_order")
    return {key: value for key, value in merged.items() if key in allowed}, len((set(merged) | unrouted) - allowed)


def approval_signature(plan_id: str, step: PlanStep, arguments: dict[str, Any], revision: str | None,
                       input_scope: str = "dataset") -> str:
    payload = {"plan": plan_id, "step": step.step_id, "capability": step.capability_id,
               "arguments": arguments, "scope": step.scope_columns, "input": input_scope, "revision": revision}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
