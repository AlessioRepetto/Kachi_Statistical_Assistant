"""Question-aware synthesis: which analytical questions the validated evidence answers, and which claims it allows.

Everything here is deterministic and computed from validated evidence, the resolved plan and the problem frame; the
explanation model never decides coverage. The claim boundaries list what the evidence cannot support (no problem,
performance judgement without a criterion, stability, capability, causality, an established action); the Italian and
English patterns that removed such sentences from an explanation of the previous workflow were removed on 2026-10-27
(LANGUAGE_INDEPENDENCE_PLAN.md, user decision 2.29).
"""
from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Callable

from src.agent.analysis_knowledge import (
    ESTIMAND_ANSWERED_BY,
    ESTIMAND_PARTIAL_BY,
    OPERATION_REGISTRY,
    QUESTION_REGISTRY,
    QUESTIONS,
)
from src.agent.capability_registry import get_capability
from src.agent.requirements import roles_from_arguments
from src.agent.schemas import AnalyticalQuestionInstance


class CoverageStatus(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIALLY_ANSWERED = "PARTIALLY_ANSWERED"
    NOT_ASSESSED = "NOT_ASSESSED"
    BLOCKED = "BLOCKED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


STATUS_LABELS = {
    CoverageStatus.ANSWERED.value: "answered", CoverageStatus.PARTIALLY_ANSWERED.value: "partially answered",
    CoverageStatus.NOT_ASSESSED.value: "not assessed", CoverageStatus.BLOCKED.value: "not executable",
    CoverageStatus.NOT_APPLICABLE.value: "not applicable",
}
OPEN_STATUSES = {CoverageStatus.PARTIALLY_ANSWERED.value, CoverageStatus.NOT_ASSESSED.value, CoverageStatus.BLOCKED.value}
CRITERION_ARGUMENTS = ("target", "lsl", "usl")
OUTCOME_BOUND = {"characterize_outcome", "assess_performance_against_criterion", "assess_process_stability",
                 "compare_outcome_across_groups", "assess_numeric_associations", "assess_multivariable_explanation"}
CRITERION_TEXT = "a target, specification limits or a benchmark to judge the observed level"

_NOTES = {
    ("assess_data_adequacy", "ANSWERED"): "for the checks performed (completeness, duplicates, constant columns): it does not rule out other quality problems",
    ("assess_data_adequacy", "PARTIALLY_ANSWERED"): "only the IQR rule on the extremes was run: it does not cover completeness and data quality",
    ("characterize_outcome", "ANSWERED"): "location, spread and shape described: it is a description, not a judgment",
    ("characterize_outcome", "PARTIALLY_ANSWERED"): "only a graphical representation: the descriptive statistics are missing",
    ("assess_performance_against_criterion", "NOT_ASSESSED"): "a target, specification limits or a benchmark provided by the user are needed",
    ("assess_performance_against_criterion", "ANSWERED"): "assessed against the criterion indicated by the user",
    ("assess_process_stability", "ANSWERED"): "limited to the implemented rules: the absence of signals does not prove general stability",
    ("assess_process_stability", "NOT_ASSESSED"): "the order of the observations and a control chart are needed: a summary does not establish it",
    ("compare_outcome_across_groups", "PARTIALLY_ANSWERED"): "only description by group: no comparison test was run",
    ("compare_outcome_across_groups", "ANSWERED"): "statistical difference between groups; it does not by itself indicate an action or practical relevance",
    ("compare_outcome_across_groups", "NOT_ASSESSED"): "the grouping variable chosen by the user is needed",
    ("assess_numeric_associations", "PARTIALLY_ANSWERED"): "only a graphical representation: no measure of association",
    ("assess_numeric_associations", "ANSWERED"): "observed association: it is not a relationship of causality",
    ("assess_numeric_associations", "NOT_ASSESSED"): "the numeric variables chosen by the user are needed",
    ("assess_multivariable_explanation", "ANSWERED"): "observational explanatory model: it does not demonstrate causes",
    ("assess_multivariable_explanation", "NOT_ASSESSED"): "the predictors or factors chosen by the user are needed",
    ("identify_investigation_priorities", "ANSWERED"): "ranks the categories by frequency: it does not identify the root cause",
    ("assess_action_readiness", "NOT_ASSESSED"): "not reached: with only observed associations, investigation priorities and hypotheses remain, not proven interventions",
}


def questions_of_operation(operation: str) -> list[str]:
    """Analytical questions an executed operation contributes to (from the approved knowledge)."""
    return [question.id for question in QUESTIONS if operation in question.operations]


def criterion_known(executed: list[dict[str, Any]]) -> bool:
    return any(item["arguments"].get(key) is not None for item in executed for key in CRITERION_ARGUMENTS)


def criterion_subjects(executed: list[dict[str, Any]]) -> list[str]:
    """Variables a criterion was stated for in the executed steps (each judges only its own column)."""
    subjects: list[str] = []
    for item in executed:
        if any(item["arguments"].get(key) is not None for key in CRITERION_ARGUMENTS):
            capability = get_capability(item["capability_id"])
            roles = roles_from_arguments(capability, item["arguments"])
            column = roles.get("response") or next((name for name in item["scope_columns"]), None)
            if isinstance(column, str):
                subjects.append(column)
    return list(dict.fromkeys(subjects))


def _columns(item: dict[str, Any]) -> set[str]:
    names = set(item["scope_columns"])
    for value in item["arguments"].values():
        for entry in value if isinstance(value, list) else [value]:
            if isinstance(entry, str):
                names.add(entry)
    return names


def _covers_outcome(item: dict[str, Any], outcome: str | None) -> bool:
    names = _columns(item)
    return outcome is None or not names or outcome in names


def _status(question, executed: list[dict[str, Any]], outcome: str | None, earlier: set[str], blocked: set[str],
            skipped: set[str]) -> str:
    here = [item for item in executed if item["operation"] in question.operations
            and (question.id not in OUTCOME_BOUND or _covers_outcome(item, outcome))]
    if any(item["operation"] in question.answered_by for item in here):
        return CoverageStatus.ANSWERED.value
    if here:
        return CoverageStatus.PARTIALLY_ANSWERED.value
    if question.id in earlier:
        return CoverageStatus.ANSWERED.value
    operations = set(question.operations)
    if operations & blocked:
        return CoverageStatus.BLOCKED.value
    if operations & skipped:
        return CoverageStatus.NOT_APPLICABLE.value
    return CoverageStatus.NOT_ASSESSED.value


# ---------------------------------------------------------------- claim boundaries

_CLAIM_RULES: tuple[tuple[str, str, Callable[[set[str], bool, bool], bool]], ...] = (
    ("no_problem_claim",
     "Do not conclude that “there is no problem” or that no improvement is needed: summary, data quality and the IQR rule do not establish it.",
     lambda ops, known, doe: True),
    ("no_performance_judgment",
     "Without a target, specifications or a benchmark do not judge the observed level good, bad, satisfactory or problematic.",
     lambda ops, known, doe: not known),
    ("no_stability_claim",
     "Do not state that the process is stable or in control without evidence from a control chart.",
     lambda ops, known, doe: "assess_process_stability" not in ops),
    ("no_capability_claim",
     "Do not state that the process is capable or conforming to the specifications without a capability analysis.",
     lambda ops, known, doe: "assess_normal_process_capability" not in ops),
    ("no_causal_claim",
     "Do not attribute causality: observed associations and differences are hypotheses to investigate.",
     lambda ops, known, doe: True),
    ("no_established_action",
     "Actions are investigation priorities or hypotheses, not interventions proven by the observed evidence.",
     lambda ops, known, doe: True),
)


def claim_boundaries(executed: list[dict[str, Any]], coverage: list[dict[str, Any]]) -> dict[str, Any]:
    """What the validated evidence allows and forbids saying; the active rule ids also drive the explanation guard."""
    operations = {item["operation"] for item in executed}
    known = criterion_known(executed)
    doe = any(getattr(get_capability(item["capability_id"]), "category", None) == "doe" for item in executed)
    active = [(rule_id, statement) for rule_id, statement, applies in _CLAIM_RULES if applies(operations, known, doe)]
    allowed = ["Report the values and statistical conclusions of the calculations run, with their limitations."]
    allowed += [f"{entry['title']}: {STATUS_LABELS[entry['status']]}." for entry in coverage
                if entry["status"] in {CoverageStatus.ANSWERED.value, CoverageStatus.PARTIALLY_ANSWERED.value}]
    return {"allowed": allowed, "not_allowed": [statement for _, statement in active],
            "active_rules": [rule_id for rule_id, _ in active], "criterion_known": known}


# ---------------------------------------------------------------- coverage

def _roles_compatible(instance: AnalyticalQuestionInstance, item: dict[str, Any]) -> bool:
    """The step belongs to the instance only if every role both state has the same value (response, group, predictors...)."""
    capability = get_capability(item["capability_id"])
    step_roles = roles_from_arguments(capability, item["arguments"])
    for role, value in instance.roles.items():
        if role in step_roles and step_roles[role] != value:
            return False
    response = instance.roles.get("response")
    names = _columns(item)
    if instance.kind in OUTCOME_BOUND and isinstance(response, str) and names and response not in names:
        return False  # evidence about other columns does not answer the question on this response
    return True


def _instance_status(instance: AnalyticalQuestionInstance, executed: list[dict[str, Any]], blocked: set[str],
                     skipped: set[str]) -> tuple[str, list[dict[str, Any]]]:
    kind = QUESTION_REGISTRY[instance.kind]
    here = [item for item in executed if item["operation"] in kind.operations and _roles_compatible(instance, item)]
    estimand = instance.estimand.value
    full = set(ESTIMAND_ANSWERED_BY.get(estimand, ())) or set(kind.answered_by)
    partial = set(ESTIMAND_PARTIAL_BY.get(estimand, ()))
    if instance.estimand.value == "UNSPECIFIED":
        full = set(kind.answered_by)
    if instance.kind == "assess_action_readiness":
        full = set()  # an estimate or a design never makes an action ready
    if any(item["operation"] in full for item in here):
        return CoverageStatus.ANSWERED.value, here
    if any(item["operation"] in partial or item["operation"] in set(kind.operations) for item in here):
        return CoverageStatus.PARTIALLY_ANSWERED.value, here
    if instance.coverage == CoverageStatus.ANSWERED.value and instance.evidence_availability == "AVAILABLE":
        return CoverageStatus.ANSWERED.value, here
    operations = set(kind.operations)
    if operations & blocked:
        return CoverageStatus.BLOCKED.value, here
    if operations & skipped:
        return CoverageStatus.NOT_APPLICABLE.value, here
    return CoverageStatus.NOT_ASSESSED.value, here


def build_question_synthesis(executed: list[dict[str, Any]], plan: Any, not_executed: list[str], failed: bool,
                             gaps: list[dict[str, Any]], frame: dict[str, Any] | None,
                             criteria_subjects: list[str] | None = None) -> dict[str, Any]:
    """Coverage per question instance (kind + estimand + roles + criteria), validated findings, open questions, missing
    criteria and claim boundaries. Computed only from the validated evidence of the instance."""
    for item in executed:
        item["question_ids"] = questions_of_operation(item["operation"])
    blocked = {gap["operation"] for gap in gaps}
    if failed:
        blocked |= {step.operation for step in plan.steps if step.step_id in set(not_executed)}
    skipped = {step.operation for step in plan.steps if step.resolution.value == "NOT_APPLICABLE"}
    addressed = {qid for item in executed for qid in item["question_ids"]}
    instances = []
    raws = (frame or {}).get("question_instances")
    if not raws and (frame or {}).get("question_ids"):
        # a frame described only by question kinds: provisional instances bound to the frame's outcome
        from src.agent.requirements import question_instances_for

        raws = [item.model_dump(mode="json") for item in question_instances_for(
            list(frame["question_ids"]), None, outcome=frame.get("primary_outcome"))]
    for raw in raws or []:
        try:
            instances.append(AnalyticalQuestionInstance.model_validate(raw))
        except ValueError:
            continue
    # an executed operation whose question was not framed still gets an instance of its own (no silent loss)
    framed = {item.kind for item in instances}
    for kind in [question.id for question in QUESTIONS if question.id in addressed and question.id not in framed]:
        instances.append(AnalyticalQuestionInstance(question_id=uuid.uuid4().hex, kind=kind))
    order = {question.id: index for index, question in enumerate(QUESTIONS)}
    instances.sort(key=lambda item: order.get(item.kind, 99))
    coverage = []
    for instance in instances:
        status, here = _instance_status(instance, executed, blocked, skipped)
        note = _NOTES.get((instance.kind, status))
        earlier = status == CoverageStatus.ANSWERED.value and not here
        if earlier:
            note = "already assessed in a previous turn on the same data"
        coverage.append({"question_id": instance.question_id, "id": instance.kind,
                         "title": QUESTION_REGISTRY[instance.kind].title, "status": status, "note": note,
                         "estimand": instance.estimand.value, "framed": instance.kind in framed,
                         "availability": "AVAILABLE" if (here or earlier) else instance.evidence_availability,
                         "step_ids": [item["step_id"] for item in here]})
    boundaries = claim_boundaries(executed, coverage)
    subjects = list(dict.fromkeys([*(criteria_subjects or []), *criterion_subjects(executed)]))
    outcome = (frame or {}).get("primary_outcome")
    criterion_wanted = any(entry["id"] == "assess_performance_against_criterion" for entry in coverage)
    stated = (frame or {}).get("performance_criterion_status") == "stated"
    missing = [CRITERION_TEXT] if (criterion_wanted and not stated and (
        outcome is None or outcome not in subjects) and not boundaries["criterion_known"]) else []
    findings = [{"method": OPERATION_REGISTRY[item["operation"]].method_name, "columns": list(item["scope_columns"]),
                 "questions": [QUESTION_REGISTRY[qid].title for qid in item["question_ids"]]} for item in executed]
    boundaries["criterion_subjects"] = subjects
    return {
        "question_coverage": coverage,
        "validated_findings": findings,
        "open_questions": [entry["title"] for entry in coverage if entry["status"] in OPEN_STATUSES],
        "missing_criteria": missing,
        "methodological_cautions": [],
        "unsupported_gaps": [gap["method"] for gap in gaps],
        "claim_boundaries": boundaries,
        "question_instances": [item.model_dump(mode="json") for item in instances],
    }
