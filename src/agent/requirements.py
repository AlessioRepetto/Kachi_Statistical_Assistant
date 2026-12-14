"""Question binding and requirements: one authority for «which variable plays which role in which question».

Pure functions (no executor, no model): roles are bound per question *instance* before the gates run and propagated only
to the steps of that same instance; requirements and clarifications are typed objects derived from the capability
contracts and from the final reconciliation, never from notes written before the result existed."""
from __future__ import annotations

import re
import unicodedata
import uuid
from typing import Any

from src.agent.analysis_knowledge import QUESTION_REGISTRY, QUESTIONS
from src.agent.capability_registry import CAPABILITY_REGISTRY, Capability, get_capability
from src.agent.planning import OPERATION_CAPABILITY
from src.agent.schemas import (
    MAX_QUESTION_INSTANCES,
    AnalyticalQuestionInstance,
    Clarification,
    Estimand,
    IssueCode,
    PerformanceCriterion,
    Requirement,
    RequirementCode,
    RequirementKind,
    RequirementState,
)

# Parameters that carry a role, in the order they are looked up (a role maps to a parameter only when it is unique).
RESPONSE_PARAMETERS = ("response_col", "numeric_col", "value_col", "y_col")
ROLE_OF_PARAMETER = {
    "response_col": "response", "numeric_col": "response", "value_col": "response", "y_col": "response",
    "group_col": "group", "x_col": "predictors", "x_cols": "predictors", "before_col": "before",
    "after_col": "after", "factor_cols": "factors", "factors": "factors", "order_col": "order",
    "success_value": "event",
}

# Estimands that each registered question kind may carry (the mapping describes the question, it authorises nothing).
KIND_ESTIMANDS: dict[str, tuple[Estimand, ...]] = {
    "assess_data_adequacy": (Estimand.DATA_QUALITY,),
    "characterize_outcome": (Estimand.NUMERIC_DISTRIBUTION, Estimand.NORMALITY_ASSESSMENT, Estimand.CATEGORY_FREQUENCIES),
    "assess_performance_against_criterion": (Estimand.MEAN_VS_TARGET, Estimand.SPECIFICATION_PERFORMANCE,
                                             Estimand.EVENT_PROPORTION, Estimand.THRESHOLD_EVENT),
    "assess_process_stability": (Estimand.TEMPORAL_STABILITY,),
    "compare_outcome_across_groups": (Estimand.GROUP_MEAN_DIFFERENCE, Estimand.GROUP_DISTRIBUTION_DIFFERENCE),
    "assess_numeric_associations": (Estimand.NUMERIC_ASSOCIATION,),
    "assess_multivariable_explanation": (Estimand.MODEL_RELATIONSHIP,),
    "identify_investigation_priorities": (Estimand.PRIORITY_RANKING,),
    "assess_action_readiness": (Estimand.ACTION_READINESS,),
}
OPERATION_ESTIMAND: dict[str, Estimand] = {
    "profile_data_quality": Estimand.DATA_QUALITY, "detect_outliers": Estimand.DATA_QUALITY,
    "describe_numeric_distribution": Estimand.NUMERIC_DISTRIBUTION, "plot_histogram": Estimand.NUMERIC_DISTRIBUTION,
    "plot_boxplot": Estimand.NUMERIC_DISTRIBUTION, "test_normality_shapiro": Estimand.NORMALITY_ASSESSMENT,
    "test_normality_anderson": Estimand.NORMALITY_ASSESSMENT, "describe_categorical_distribution":
        Estimand.CATEGORY_FREQUENCIES, "plot_bar_chart": Estimand.CATEGORY_FREQUENCIES,
    "compare_mean_to_target": Estimand.MEAN_VS_TARGET, "assess_normal_process_capability":
        Estimand.SPECIFICATION_PERFORMANCE, "compare_two_group_means": Estimand.GROUP_MEAN_DIFFERENCE,
    "compare_group_means_anova": Estimand.GROUP_MEAN_DIFFERENCE, "describe_numeric_by_group":
        Estimand.GROUP_MEAN_DIFFERENCE, "compare_two_group_distributions": Estimand.GROUP_DISTRIBUTION_DIFFERENCE,
    "assess_numeric_association": Estimand.NUMERIC_ASSOCIATION, "plot_scatter": Estimand.NUMERIC_ASSOCIATION,
    "plot_correlation_heatmap": Estimand.NUMERIC_ASSOCIATION, "fit_simple_regression": Estimand.NUMERIC_ASSOCIATION,
    "fit_multiple_regression": Estimand.MODEL_RELATIONSHIP, "analyze_two_factor_anova": Estimand.MODEL_RELATIONSHIP,
    "select_regression_columns": Estimand.MODEL_RELATIONSHIP,
    "test_categorical_independence": Estimand.GROUP_DISTRIBUTION_DIFFERENCE,
    "fit_logistic_regression": Estimand.MODEL_RELATIONSHIP, "select_logistic_columns": Estimand.MODEL_RELATIONSHIP,
    "assess_process_stability": Estimand.TEMPORAL_STABILITY, "rank_category_contributions": Estimand.PRIORITY_RANKING,
    "test_one_proportion_counts": Estimand.EVENT_PROPORTION, "test_one_proportion_dataset": Estimand.EVENT_PROPORTION,
}


def _plain(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(char))


def value_in_message(value: Any, text: str) -> bool:
    """The value (a column name or level) is written, as a whole token sequence, in the user's own message.

    Accent- and case-insensitive. A name that only exists in the dataset metadata is not a choice of the user."""
    if not isinstance(value, str) or not value.strip():
        return False
    needle = _plain(value).strip()
    hay = _plain(text)
    return bool(re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", hay))


def question_kind_of(operation: str) -> str | None:
    """The question an operation contributes to (the first of the approved knowledge)."""
    return next((question.id for question in QUESTIONS if operation in question.operations), None)


def response_parameter(capability: Capability | None) -> str | None:
    """The parameter that carries the response of a capability, only when it is unique."""
    if capability is None:
        return None
    names = [spec.name for spec in capability.parameters if spec.name in RESPONSE_PARAMETERS]
    if not names:
        numeric = [spec.name for spec in capability.parameters if spec.name == "column" and spec.kind == "numeric_column"]
        if len(numeric) == 1 and sum(1 for spec in capability.parameters if spec.kind == "numeric_column") == 1:
            return "column"
        return None
    return names[0] if len(names) == 1 else None


def role_parameter(capability: Capability | None, role: str) -> str | None:
    """Parameter of `capability` that receives `role`, or None (the role does not apply to that capability)."""
    if capability is None:
        return None
    names = {spec.name for spec in capability.parameters}
    if role == "response":
        return response_parameter(capability)
    if role == "group":
        return "group_col" if "group_col" in names else None
    if role == "predictors":
        return "x_col" if "x_col" in names else ("x_cols" if "x_cols" in names else None)
    if role == "before":
        return "before_col" if "before_col" in names else None
    if role == "after":
        return "after_col" if "after_col" in names else None
    if role == "factors":
        return "factor_cols" if "factor_cols" in names else ("factors" if "factors" in names else None)
    if role == "order":
        return "order_col" if "order_col" in names else None
    if role == "event":
        return "success_value" if "success_value" in names else None
    return None


def roles_from_arguments(capability: Capability | None, arguments: dict[str, Any]) -> dict[str, Any]:
    """Roles carried by the explicit arguments of one step (bounded, only declared roles)."""
    roles: dict[str, Any] = {}
    if capability is None:
        return roles
    for role in ("response", "group", "predictors", "before", "after", "factors", "order", "event"):
        parameter = role_parameter(capability, role)
        value = arguments.get(parameter) if parameter else None
        if value not in (None, "", []):
            roles[role] = value
    return roles


def bind_question_roles(kind: str, interpretation: dict[str, Any] | None, previous: AnalyticalQuestionInstance | None,
                        registry: dict[str, Capability] | None = None) -> dict[str, Any]:
    """Roles the user stated for THIS question: the arguments of the message over those of the previous instance of
    the same question. Nothing is taken from another question or from the project (Y is added separately, response only)."""
    roles: dict[str, Any] = dict(previous.roles) if previous is not None else {}
    stated = (interpretation or {}).get("proposed_arguments") or {}
    operations = QUESTION_REGISTRY[kind].operations if kind in QUESTION_REGISTRY else ()
    registry = registry or CAPABILITY_REGISTRY
    for operation in operations:
        capability = registry.get(OPERATION_CAPABILITY.get(operation) or "")
        for role, value in roles_from_arguments(capability, stated).items():
            roles[role] = value  # the message beats the previous instance
    if "column" in stated and "response" not in roles and kind in {"characterize_outcome", "assess_performance_against_criterion"}:
        roles["response"] = stated["column"]
    return {key: value for key, value in roles.items() if value not in (None, "", [])}


def estimand_for(kind: str, operations: list[str] | tuple[str, ...], interpretation: dict[str, Any] | None = None) -> Estimand:
    """The estimand of a question: the one its requested operations answer, else UNSPECIFIED (never invented)."""
    allowed = set(KIND_ESTIMANDS.get(kind, ()))
    for operation in operations:
        estimand = OPERATION_ESTIMAND.get(operation)
        if estimand in allowed:
            return estimand
    if len(allowed) == 1:
        return next(iter(allowed))
    return Estimand.UNSPECIFIED


def constraints_from(interpretation: dict[str, Any] | None) -> dict[str, Any]:
    """Execution-relevant, typed constraints stated by the user (alpha, alternative, ordering...)."""
    interpretation = interpretation or {}
    stated = interpretation.get("proposed_arguments") or {}
    constraints: dict[str, Any] = {}
    if isinstance(stated.get("alpha"), (int, float)) and not isinstance(stated.get("alpha"), bool) and 0 < stated["alpha"] < 1:
        constraints["alpha"] = float(stated["alpha"])
    if isinstance(stated.get("alternative"), str) and len(stated["alternative"]) <= 200:
        constraints["alternative"] = stated["alternative"]
    if interpretation.get("ordering") not in (None, "unknown"):
        constraints["ordering"] = interpretation["ordering"]
        if interpretation.get("order_column"):
            constraints["order_column"] = interpretation["order_column"]
    if interpretation.get("data_structure") not in (None, "unknown"):
        constraints["data_structure"] = interpretation["data_structure"]
    return constraints


def question_instances_for(kinds: list[str], interpretation: dict[str, Any] | None, *,
                           context_questions: list[AnalyticalQuestionInstance] | None = None,
                           criteria: list[PerformanceCriterion] | None = None, dataset_ref: str | None = None,
                           revision: str | None = None, scope: str = "unresolved",
                           outcome: str | None = None) -> list[AnalyticalQuestionInstance]:
    """Provisional instances of the questions a frame raised, bound to the roles stated for each of them.

    An instance with the same semantic identity as one already in the project keeps its id; the input scope/ref/revision
    is final only once the dataset is resolved (until then the instance is `unresolved`)."""
    interpretation = interpretation or {}
    requested = [*(interpretation.get("explicit_operations") or []), *(interpretation.get("direct_operations") or [])]
    existing = list(context_questions or [])
    by_criteria = {item.criterion_id: item for item in criteria or []}
    built: list[AnalyticalQuestionInstance] = []
    for kind in kinds:
        if kind not in QUESTION_REGISTRY:
            continue
        previous = next((item for item in existing if item.kind == kind and item.coverage == "NOT_ASSESSED"
                         and not item.evidence_refs), None)
        roles = bind_question_roles(kind, interpretation, None)
        if outcome and "response" not in roles and kind in {"characterize_outcome", "assess_performance_against_criterion",
                                                           "assess_process_stability", "compare_outcome_across_groups",
                                                           "assess_numeric_associations",
                                                           "assess_multivariable_explanation"}:
            roles["response"] = outcome
        estimand = estimand_for(kind, [op for op in requested if op in QUESTION_REGISTRY[kind].operations]
                                or list(QUESTION_REGISTRY[kind].answered_by), interpretation)
        stated_criteria = [item.criterion_id for item in (criteria or []) if item.subject == roles.get("response")][:3]
        instance = AnalyticalQuestionInstance(
            question_id=uuid.uuid4().hex, kind=kind, estimand=estimand, input_scope=scope if scope else "unresolved",
            input_ref=dataset_ref, input_revision=revision, roles=roles, criterion_ids=stated_criteria,
            constraints=constraints_from(interpretation))
        key = instance.semantic_key(by_criteria)
        match = next((item for item in existing if item.semantic_key(by_criteria) == key), None)
        if match is not None:
            instance = instance.model_copy(update={"question_id": match.question_id, "coverage": match.coverage,
                                                   "evidence_refs": list(match.evidence_refs),
                                                   "evidence_availability": match.evidence_availability})
        elif previous is not None:
            instance = instance.model_copy(update={"question_id": previous.question_id})
        built.append(instance)
    return built


def add_instance(questions: list[AnalyticalQuestionInstance], new: AnalyticalQuestionInstance,
                 protected: set[str]) -> tuple[list[AnalyticalQuestionInstance], bool]:
    """Insert or replace an instance by id. Beyond nine, the oldest non-protected instance is dropped first; when none
    is removable the insertion is refused (the caller asks the user to narrow the work): nothing is truncated."""
    items = [item for item in questions if item.question_id != new.question_id]
    replaced = len(items) != len(questions)
    items.append(new)
    if len(items) <= MAX_QUESTION_INSTANCES:
        return items, True
    removable = [item for item in items if item.question_id not in protected and item.question_id != new.question_id]
    if not removable:
        return questions, False
    items.remove(removable[0])
    return items, True


# --------------------------------------------------------------------------------------- sharing roles inside a question
def share_roles_within_questions(steps: list[Any], proposals: dict[str, dict[str, Any]],
                                 registry: dict[str, Capability] | None = None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Propagate a role value to the other steps of the SAME question instance that lack it.

    Steps are grouped by the question their operation answers. A role is shared only when every step of the group that
    states it states the same value (a conflict is never overwritten); a step never receives a role its capability does
    not declare. Returns the new proposals and the shared role names (for the trace)."""
    registry = registry or CAPABILITY_REGISTRY
    updated = {step_id: dict(arguments) for step_id, arguments in proposals.items()}
    groups: dict[str, list[Any]] = {}
    for step in steps:
        kind = question_kind_of(step.operation)
        if kind is not None:
            groups.setdefault(kind, []).append(step)
    shared: list[str] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        stated: dict[str, list[Any]] = {}
        for step in members:
            capability = registry.get(step.capability_id or "")
            for role, value in roles_from_arguments(capability, updated.get(step.step_id, {})).items():
                stated.setdefault(role, []).append(value)
        for role, values in stated.items():
            if any(value != values[0] for value in values):
                continue
            for step in members:
                capability = registry.get(step.capability_id or "")
                parameter = role_parameter(capability, role)
                arguments = updated.setdefault(step.step_id, {})
                if parameter and arguments.get(parameter) in (None, "", []):
                    arguments[parameter] = values[0]
                    shared.append(role)
    return updated, sorted(set(shared))


# ------------------------------------------------------------------------------------------------- requirements
def _requirement_id(question_id: str, field: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_OID, f"{question_id}:{field}").hex


def requirement_kind_of(capability: Capability | None, field: str) -> RequirementKind:
    spec = next((item for item in (capability.parameters if capability else ()) if item.name == field), None)
    if field in ROLE_OF_PARAMETER and ROLE_OF_PARAMETER[field] not in {"response"}:
        return RequirementKind.ROLE
    if field == "data_structure":
        return RequirementKind.STRUCTURE
    if field in {"order_col", "order_mode"}:
        return RequirementKind.ORDERING
    if spec is None:
        return RequirementKind.PARAMETER
    if spec.kind in {"numeric_column", "column", "column_list"}:
        return RequirementKind.COLUMN
    if spec.kind == "table_ref":
        return RequirementKind.TABLE
    if spec.kind == "boolean":
        return RequirementKind.CONFIRMATION
    return RequirementKind.PARAMETER


def requirements_for_task(question_id: str, plan: Any, errors: list[dict[str, Any]], *,
                          candidates: dict[str, list[str]] | None = None) -> list[Requirement]:
    """Typed requirements of the current task from the gate issues (state and field come from the contracts)."""
    requirements: dict[str, Requirement] = {}
    for issue in errors:
        code = issue["code"]
        field = issue.get("field") or ""
        if not field and code not in {IssueCode.NO_DATASET.value, IssueCode.DATASET_AMBIGUOUS.value}:
            continue
        step = plan.step(issue.get("step_id")) if plan is not None and issue.get("step_id") else None
        capability = get_capability(step.capability_id) if step else None
        if code in {IssueCode.NO_DATASET.value, IssueCode.DATASET_AMBIGUOUS.value}:
            kind, state, reason = RequirementKind.DATASET, RequirementState.MISSING, RequirementCode.INPUT_MISSING.value
            field = field or "dataset"
        elif code in {IssueCode.NO_TABLE.value, IssueCode.TABLE_AMBIGUOUS.value, IssueCode.INVALID_TABLE.value}:
            kind, state, reason = RequirementKind.TABLE, RequirementState.MISSING, code
        else:
            kind = requirement_kind_of(capability, field)
            state = (RequirementState.MISSING if code == IssueCode.MISSING_PARAMETER.value else RequirementState.INVALID)
            reason = code
            if code == IssueCode.MISSING_PARAMETER.value and kind == RequirementKind.ROLE:
                reason = RequirementCode.ROLE_MISSING.value
        requirement_id = _requirement_id(question_id, field)
        existing = requirements.get(requirement_id)
        step_ids = list(dict.fromkeys([*(existing.step_ids if existing else []), *([step.step_id] if step else [])]))[:5]
        requirements[requirement_id] = Requirement(
            requirement_id=requirement_id, question_id=question_id, step_ids=step_ids, kind=kind, field=field[:120],
            state=state, candidate_values=list((candidates or {}).get(field, []))[:12], reason_code=reason)
    return list(requirements.values())


def build_clarification(requirements: list[Requirement], *, question_id: str | None, revision: str | None,
                        engagement_mode: str | None, collected: dict[str, Any] | None = None,
                        correction_candidate: str | None = None) -> Clarification | None:
    """The single active clarification for the open requirements (None when nothing is asked)."""
    open_items = [item for item in requirements if item.state in {RequirementState.MISSING, RequirementState.INVALID,
                                                                  RequirementState.AMBIGUOUS}]
    if not open_items and correction_candidate is None:
        return None
    first = open_items[0] if open_items else None
    role = ROLE_OF_PARAMETER.get(first.field) if first else None
    try:
        bounded = {key: value for key, value in (collected or {}).items()}
        return Clarification(
            clarification_id=uuid.uuid4().hex, requirement_ids=[item.requirement_id for item in open_items][:12],
            primary_question_id=question_id, expected_field=first.field if first else None, expected_role=role,
            input_revision=revision, correction_candidate=correction_candidate, scope_question_id=question_id,
            engagement_mode=engagement_mode, collected=bounded)
    except ValueError:
        return Clarification(clarification_id=uuid.uuid4().hex, requirement_ids=[item.requirement_id for item in open_items][:12],
                             primary_question_id=question_id, expected_field=first.field if first else None,
                             expected_role=role, input_revision=revision, scope_question_id=question_id,
                             engagement_mode=engagement_mode)


def reconcile_requirements(requirements: list[Requirement], *, executed_steps: set[str], failed_steps: set[str],
                           provided_fields: dict[str, set[str]], unavailable_steps: set[str] | None = None,
                           not_requested_steps: set[str] | None = None) -> list[Requirement]:
    """Recompute the state of the requirements after the run: a field that was supplied and used is SATISFIED, a step
    that was not requested is NOT_APPLICABLE, an unavailable method is UNAVAILABLE; the rest keep their open state."""
    final: list[Requirement] = []
    for item in requirements:
        state = item.state
        if all(step in executed_steps and item.field in provided_fields.get(step, set()) for step in item.step_ids) and item.step_ids:
            state = RequirementState.SATISFIED
        elif item.step_ids and all(step in (not_requested_steps or set()) for step in item.step_ids):
            state = RequirementState.NOT_APPLICABLE
        elif item.step_ids and any(step in (unavailable_steps or set()) for step in item.step_ids):
            state = RequirementState.UNAVAILABLE
        final.append(item.model_copy(update={"state": state}))
    return final


def open_requirements(requirements: list[Requirement]) -> list[Requirement]:
    return [item for item in requirements if item.state in {RequirementState.MISSING, RequirementState.INVALID,
                                                            RequirementState.AMBIGUOUS}]


# Questions that cannot start before the user chooses one variable: what is asked, where the answer goes and which
# operation the answered question names (the comparison/relationship the user already asked for; never chosen by Python).
ROLE_QUESTIONS: dict[str, dict[str, Any]] = {
    "compare_outcome_across_groups": {
        "field": "group_col", "role": "group", "numeric": False, "operation": "compare_group_means_anova",
        "response_param": "response_col",
        "ask": "Which column defines the groups to compare?"},
    "assess_numeric_associations": {
        "field": "x_col", "role": "predictors", "numeric": True, "operation": "fit_simple_regression",
        "response_param": "y_col",
        "ask": "With which numeric variable do you want to look for a relationship with the response variable?"},
}


def missing_role_question(frame: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """The first question of the frame that waits for a role the user has not chosen: (kind, spec, instance)."""
    for kind, spec in ROLE_QUESTIONS.items():
        instance = next((item for item in frame.get("question_instances", []) if item["kind"] == kind), None)
        if instance is not None and spec["role"] not in instance["roles"]:
            return kind, spec, instance
    return None


# What each question needs from the user, as roles (the requirement is satisfied by the roles the question really used).
ROLE_NEEDS: dict[str, tuple[tuple[str, str], ...]] = {
    "compare_outcome_across_groups": (("group", "group_col"),),
    "assess_numeric_associations": (("predictors", "x_col"),),
    "assess_multivariable_explanation": (("predictors", "x_cols"),),
}


def final_requirements(instances: list[AnalyticalQuestionInstance], coverage: dict[str, str], *,
                       criterion_subjects: list[str], ordering_declared: bool, structure_declared: bool) -> list[Requirement]:
    """Requirements recomputed after the results, one set per question instance: a role the question really used is
    SATISFIED, one it never received is MISSING, a not applicable question needs nothing. Notes written before the
    calculation are never copied here."""
    final: list[Requirement] = []
    for instance in instances:
        status = coverage.get(instance.question_id, "NOT_ASSESSED")
        applicable = status != "NOT_APPLICABLE"

        def make(kind: RequirementKind, field: str, satisfied: bool, code: str) -> Requirement:
            state = (RequirementState.NOT_APPLICABLE if not applicable else
                     RequirementState.SATISFIED if satisfied else RequirementState.MISSING)
            return Requirement(requirement_id=_requirement_id(instance.question_id, field), question_id=instance.question_id,
                               kind=kind, field=field, state=state, reason_code=code)

        for role, field in ROLE_NEEDS.get(instance.kind, ()):
            final.append(make(RequirementKind.ROLE, field, role in instance.roles, RequirementCode.ROLE_MISSING.value))
        if instance.kind == "assess_process_stability":
            final.append(make(RequirementKind.ORDERING, "order", ordering_declared, RequirementCode.ORDERING_MISSING.value))
            final.append(make(RequirementKind.STRUCTURE, "data_structure", structure_declared,
                              RequirementCode.STRUCTURE_MISSING.value))
        if instance.kind == "assess_performance_against_criterion":
            subject = instance.roles.get("response")
            final.append(make(RequirementKind.PARAMETER, "criterion",
                              bool(instance.criterion_ids) or (subject is not None and subject in criterion_subjects),
                              RequirementCode.CRITERION_MISSING.value))
    return final
