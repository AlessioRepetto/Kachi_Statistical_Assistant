"""Structured session focus: the only conversational memory of the assistant (remediation M, DP6).

It records *what* was completed or discussed (identifiers, approved arguments, input revisions, ages) and never text of
the conversation, rows, tables, figures or models. It is untrusted: it can only propose the meaning of the current
message; every execution it leads to goes through the full deterministic path again (see `nodes/resolve_reference.py`).
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.agent.analysis_knowledge import GOAL_REGISTRY, MANUAL_PAGES, OPERATION_REGISTRY, CONCEPT_REGISTRY, QUESTION_REGISTRY
from src.agent.application_guide import GUIDE_TOPIC_REGISTRY
from src.agent.capability_registry import get_capability
from src.agent.planning import CAPABILITY_OPERATION, MAX_PLAN_STEPS, OPERATION_CAPABILITY, STABILITY_BY_STRUCTURE
from src.agent.schemas import (  # noqa: F401 - Provenance is re-exported for the callers of this module
    MAX_QUESTION_INSTANCES,
    AnalyticalQuestionInstance,
    DmaicPhase,
    MethodologicalRoute,
    PerformanceCriterion,
    Provenance,
    _bounded_arguments,
)


FOCUS_MAX_AGE = 5
MAX_SCOPE_COLUMNS = 40
MAX_DISCUSSED = 12
MAX_ANALYSES = 12
MAX_FINDING_REFS = 12
MAX_QUESTIONS = 9
MAX_ANALYSIS_COLUMNS = 6
LANGUAGES = {"it", "en"}


class FocusStep(BaseModel):
    """One executed step of the last completed analysis (approved arguments are bounded and revalidated on reuse)."""

    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    step_id: str = Field(pattern=r"^[a-z0-9_]{1,24}$")
    operation: str = Field(max_length=60)
    capability_id: str = Field(max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    scope_columns: list[str] = Field(default_factory=list, max_length=MAX_SCOPE_COLUMNS)
    scope: str = Field(default="dataset", max_length=120)
    revision: str | None = Field(default=None, max_length=128)
    artifact_id: str | None = Field(default=None, max_length=40)

    @field_validator("arguments")
    @classmethod
    def bounded(cls, arguments):
        return _bounded_arguments(arguments)

    @field_validator("scope_columns")
    @classmethod
    def short_names(cls, names):
        if any(not isinstance(item, str) or len(item) > 200 for item in names):
            raise ValueError("Invalid column names.")
        return names


class LastCompleted(BaseModel):
    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    plan_id: str = Field(max_length=40)
    goal_id: str = Field(max_length=60)
    steps: list[FocusStep] = Field(min_length=1, max_length=MAX_PLAN_STEPS)
    dataset_ref: str | None = Field(default=None, max_length=200)
    dataset_fingerprint: str | None = Field(default=None, max_length=128)
    age: int = Field(default=0, ge=0)


class LastDiscussed(BaseModel):
    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    capability_ids: list[str] = Field(default_factory=list, max_length=MAX_DISCUSSED)
    operation_ids: list[str] = Field(default_factory=list, max_length=MAX_DISCUSSED)
    age: int = Field(default=0, ge=0)


class CompletedAnalysis(BaseModel):
    """An analysis completed with validated evidence: operation and columns only, never the evidence itself."""

    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    operation: str = Field(max_length=60)
    columns: list[str] = Field(default_factory=list, max_length=MAX_ANALYSIS_COLUMNS)

    @field_validator("columns")
    @classmethod
    def short_names(cls, names):
        if any(not isinstance(item, str) or len(item) > 200 for item in names):
            raise ValueError("Invalid column names.")
        return names


class FindingRef(BaseModel):
    """Reference to validated evidence held by the session `EvidenceStore`: ids only, never the evidence itself."""

    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    plan_id: str = Field(max_length=40)
    step_id: str = Field(max_length=24)
    operation: str = Field(max_length=60)


MAX_CRITERIA = 3
LEGACY_KEYS = ("dmaic_phase", "questions_answered", "questions_open", "performance_criterion")


class AnalyticalContext(BaseModel):
    """Bounded record of the project the user is working on (reliability block 1: ProjectContext).

    Only user-explicit facts (validated by Python) and facts derived from validated evidence enter it; never model
    prose, rows, results or response text. The question ledger (`questions`) is the single source of truth: the legacy
    views `dmaic_phase`, `questions_answered`, `questions_open` and `performance_criterion` are projections of it."""

    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    project_id: str | None = Field(default=None, max_length=40)
    goal_summary: str | None = Field(default=None, max_length=300)
    declared_phase: DmaicPhase | None = None
    primary_outcome: str | None = Field(default=None, max_length=120)
    primary_outcome_source: Provenance | None = None
    criteria: list[PerformanceCriterion] = Field(default_factory=list, max_length=MAX_CRITERIA)
    questions: list[AnalyticalQuestionInstance] = Field(default_factory=list, max_length=MAX_QUESTION_INSTANCES)
    methodological_route: MethodologicalRoute | None = None
    analyses_completed: list[CompletedAnalysis] = Field(default_factory=list, max_length=MAX_ANALYSES)
    validated_findings_refs: list[FindingRef] = Field(default_factory=list, max_length=MAX_FINDING_REFS)
    age_turns: int = Field(default=0, ge=0)
    dataset_revision: str | None = Field(default=None, max_length=128)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_views(cls, data):
        """Legacy keys become the ledger: a phase becomes the declared phase, answered/open kind lists become question
        instances (coverage is then only what they carry; v1 dumps are stripped of coverage by `apply_focus`)."""
        if not isinstance(data, dict) or not any(key in data for key in LEGACY_KEYS):
            return data
        data = dict(data)
        if data.get("declared_phase") is None and data.get("dmaic_phase") is not None:
            data["declared_phase"] = data["dmaic_phase"]
        questions = list(data.get("questions") or [])
        known = {item.get("kind") if isinstance(item, dict) else item.kind for item in questions}
        for kind, coverage in [*((item, "ANSWERED") for item in data.get("questions_answered") or []),
                               *((item, "NOT_ASSESSED") for item in data.get("questions_open") or [])]:
            if isinstance(kind, str) and kind not in known and len(questions) < MAX_QUESTION_INSTANCES:
                questions.append({"question_id": uuid.uuid4().hex, "kind": kind, "coverage": coverage})
                known.add(kind)
        data["questions"] = questions
        for key in LEGACY_KEYS:
            data.pop(key, None)
        return data

    @property
    def dmaic_phase(self) -> DmaicPhase | None:
        return self.declared_phase

    @property
    def questions_answered(self) -> list[str]:
        return list(dict.fromkeys(item.kind for item in self.questions if item.coverage == "ANSWERED"))

    @property
    def questions_open(self) -> list[str]:
        answered = set(self.questions_answered)
        return list(dict.fromkeys(item.kind for item in self.questions
                                  if item.coverage in {"PARTIALLY_ANSWERED", "NOT_ASSESSED", "BLOCKED"}
                                  and item.kind not in answered))

    @property
    def performance_criterion(self) -> Literal["stated", "unknown"] | None:
        if self.criteria:
            return "stated"
        return "unknown" if self.questions else None

    def criterion_for(self, subject: str | None) -> PerformanceCriterion | None:
        """A criterion applies only to the variable it was stated for."""
        return next((item for item in self.criteria if subject is not None and item.subject == subject), None)

    def is_empty(self) -> bool:
        return (self.declared_phase is None and self.primary_outcome is None and not self.analyses_completed
                and not self.questions and not self.criteria and self.methodological_route is None
                and self.goal_summary is None)


class SessionFocus(BaseModel):
    model_config = ConfigDict(extra="ignore", revalidate_instances="always")

    schema_version: int = 2
    last_completed: LastCompleted | None = None
    last_discussed: LastDiscussed | None = None
    analytical: AnalyticalContext | None = None
    last_request_type: str | None = Field(default=None, max_length=40)
    language: str | None = None

    def is_empty(self) -> bool:
        return (self.last_completed is None and self.last_discussed is None
                and (self.analytical is None or self.analytical.is_empty()))


def apply_focus(raw: SessionFocus | dict | None) -> SessionFocus | None:
    """Validate the stored focus against the live registries; anything inconsistent is discarded, never trusted.

    A v1 dump (no schema_version or 1) may still suggest phase, outcome and history, but its answered/completed lists
    certify nothing: coverage is only recomputed from validated evidence of the current revision."""
    if raw is None:
        return None
    legacy = isinstance(raw, dict) and int(raw.get("schema_version", 1) or 1) < 2
    try:
        focus = SessionFocus.model_validate(raw).model_copy(deep=True)
    except (ValidationError, TypeError, ValueError):
        return None
    done = focus.last_completed
    if done is not None and (done.goal_id not in GOAL_REGISTRY or any(
            get_capability(step.capability_id) is None or step.operation not in OPERATION_REGISTRY
            for step in done.steps)):
        focus.last_completed = None
    talked = focus.last_discussed
    if talked is not None:
        talked.capability_ids = [item for item in talked.capability_ids if get_capability(item)]
        talked.operation_ids = [item for item in talked.operation_ids if item in OPERATION_REGISTRY]
        if talked.age > FOCUS_MAX_AGE or not (talked.capability_ids or talked.operation_ids):
            focus.last_discussed = None
    context = focus.analytical
    if context is not None:
        context.analyses_completed = [item for item in context.analyses_completed if item.operation in OPERATION_REGISTRY]
        kept, seen = [], set()
        for question in context.questions:
            if question.kind not in QUESTION_REGISTRY or question.question_id in seen:
                continue
            seen.add(question.question_id)
            if legacy:
                question = question.model_copy(update={"coverage": "NOT_ASSESSED", "evidence_refs": [],
                                                       "evidence_availability": "NONE"})
            kept.append(question)
        context.questions = kept[:MAX_QUESTIONS]
        context.criteria = [item for item in context.criteria if item.subject.strip()][:MAX_CRITERIA]
        route = context.methodological_route
        if route is not None and any(op not in OPERATION_REGISTRY for phase in route.phases for op in phase.operation_ids):
            context.methodological_route = None
        live_plan = focus.last_completed.plan_id if focus.last_completed is not None else None
        context.validated_findings_refs = [item for item in context.validated_findings_refs
                                           if item.plan_id == live_plan and item.operation in OPERATION_REGISTRY]
        if context.primary_outcome is None:
            context.primary_outcome_source = None
        focus.analytical = None if context.is_empty() else context
    if focus.language not in LANGUAGES:
        focus.language = None
    return None if focus.is_empty() else focus


# ---------------------------------------------------------------- what was discussed

def operations_of_help(capability_id: str | None, knowledge_ids: list[str], topic_ids: list[str]) -> list[str]:
    """Operations covered by the sources of a help answer (capability, approved concepts, manual pages)."""
    operations: list[str] = []
    capability_operation = CAPABILITY_OPERATION.get(capability_id or "")
    if capability_operation:
        operations.append(capability_operation)
    for concept_id in knowledge_ids:
        concept = CONCEPT_REGISTRY.get(concept_id)
        operations.extend(concept.operations if concept else ())
    for topic_id in topic_ids:
        topic = GUIDE_TOPIC_REGISTRY.get(topic_id)
        if topic is not None and topic.title[:2].isdigit():
            operations.extend(op for op, page in MANUAL_PAGES.items() if page[:2] == topic.title[:2])
    return list(dict.fromkeys(operations))


def capabilities_of_operations(operations: list[str]) -> list[str]:
    result: list[str] = []
    for operation in operations:
        if operation == "assess_process_stability":
            result.extend(STABILITY_BY_STRUCTURE.values())
        elif OPERATION_CAPABILITY.get(operation):
            result.append(OPERATION_CAPABILITY[operation])
    return list(dict.fromkeys(item for item in result if get_capability(item)))


def discussed_capabilities(focus: SessionFocus | None) -> list[str]:
    """Distinct capabilities of the last help answer, whether named directly or reached through its operations."""
    talked = focus.last_discussed if focus else None
    if talked is None or talked.age > FOCUS_MAX_AGE:
        return []
    if talked.capability_ids:  # a capability named by the help answer is more specific than its concepts and pages
        return list(dict.fromkeys(talked.capability_ids))
    return capabilities_of_operations(talked.operation_ids)


# ---------------------------------------------------------------- what was completed

def revision_matches(done: LastCompleted | None, fingerprint: str | None, table_revisions: dict[str, str | None] | None) -> bool:
    """True when every input the last analysis used is still the current one (dataset, structured table, parameters)."""
    if done is None:
        return False
    tables = table_revisions or {}
    for step in done.steps:
        if step.scope == "dataset" and (fingerprint is None or step.revision != fingerprint):
            return False
        if step.scope.startswith("table:") and tables.get(step.scope[6:]) != step.revision:
            return False
    return True


def completed_from_state(state: dict[str, Any]) -> LastCompleted | None:
    """The focus entry of a successful run; only validated, executed steps (never tool results or text)."""
    plan = state.get("plan")
    evidence = state.get("evidence") or []
    if plan is None or not evidence or state.get("tool_result") is None:
        return None
    steps: list[FocusStep] = []
    for item in evidence:
        step = plan.step(item["step_id"])
        revisions = state.get("step_revisions", {}).get(item["step_id"], {})
        if step is None or step.capability_id is None:
            return None
        try:
            steps.append(FocusStep(
                step_id=step.step_id, operation=step.operation, capability_id=step.capability_id,
                arguments=dict(state.get("step_arguments", {}).get(step.step_id, {})),
                scope_columns=list(step.scope_columns), scope=revisions.get("scope") or "dataset",
                revision=revisions.get("revision"), artifact_id=state.get("artifact_ids", {}).get(step.step_id)))
        except ValueError:
            return None
    return LastCompleted(plan_id=plan.plan_id, goal_id=plan.goal_id, steps=steps, dataset_ref=state.get("dataset_ref"),
                         dataset_fingerprint=state.get("dataset_fingerprint"))


def step_columns(step: FocusStep) -> list[str]:
    """Columns a completed step used (declared scope plus column-typed approved arguments), names only."""
    columns = list(step.scope_columns)
    capability = get_capability(step.capability_id)
    for spec in capability.parameters if capability else ():
        value = step.arguments.get(spec.name)
        if spec.kind in {"numeric_column", "column", "column_list"} and value is not None:
            columns.extend(item for item in (value if isinstance(value, list) else [value])
                           if isinstance(item, str) and len(item) <= 60)
    return list(dict.fromkeys(columns))


def reconcile_analytical(focus: SessionFocus | None, fingerprint: str | None,
                         columns: set[str] | None) -> SessionFocus | None:
    """Dataset revision policy: a changed dataset invalidates the data-dependent part of the analytical context
    (completed analyses; the outcome only if its column is gone). Phase is a project fact and is kept."""
    context = focus.analytical if focus is not None else None
    if context is None or fingerprint is None:
        return focus
    if context.dataset_revision not in {None, fingerprint}:
        context.analyses_completed = []
        reopen_answered(context)
        if context.primary_outcome and columns is not None and context.primary_outcome not in columns:
            context.primary_outcome = context.primary_outcome_source = None
    context.dataset_revision = fingerprint
    if context.is_empty():
        focus.analytical = None
    return None if focus.is_empty() and focus.last_request_type is None else focus


def reopen_answered(context: AnalyticalContext) -> None:
    """Data-dependent findings are no longer valid (new dataset revision or another outcome): answered questions
    become not assessed again and the evidence references are dropped (the history of the instance stays)."""
    context.questions = [item.model_copy(update={
        "coverage": "NOT_ASSESSED", "evidence_refs": [],
        "evidence_availability": "STALE" if item.evidence_refs or item.coverage != "NOT_ASSESSED" else "NONE"})
        for item in context.questions]
    context.validated_findings_refs = []


def merge_question_state(context: AnalyticalContext, frame: dict[str, Any] | None,
                         coverage: list[dict[str, Any]] | None, *, evidence_refs: dict[str, list[str]] | None = None,
                         protected: set[str] | None = None, instances: list[dict[str, Any]] | None = None) -> bool:
    """Record the question instances the (Python-validated) frame raised and the deterministic coverage of the validated
    evidence, per instance. Nothing is read from explanation text. Returns False when an instance could not be added
    because all nine slots are protected (the caller asks the user to narrow the work)."""
    from src.agent.requirements import add_instance  # local: requirements imports the capability registry

    by_id = {entry.get("question_id"): entry for entry in coverage or [] if entry.get("question_id")}
    by_kind = {entry["id"]: entry for entry in coverage or [] if not entry.get("question_id") and entry.get("id")}
    protected = set(protected or set())
    if instances is None and not (frame or {}).get("question_instances"):
        from src.agent.requirements import question_instances_for

        kinds = [kind for kind in [*(frame or {}).get("question_ids", []), *by_kind] if kind in QUESTION_REGISTRY]
        instances = [item.model_dump(mode="json") for item in question_instances_for(list(dict.fromkeys(kinds)), None)]
    questions = list(context.questions)
    ok = True
    for raw in instances if instances is not None else (frame or {}).get("question_instances", []):
        try:
            instance = AnalyticalQuestionInstance.model_validate(raw)
        except ValidationError:
            continue
        if instance.kind not in QUESTION_REGISTRY:
            continue
        entry = by_id.get(instance.question_id) or by_kind.get(instance.kind)
        same = next((item for item in questions if item.question_id != instance.question_id
                     and item.semantic_key() == instance.semantic_key()), None)
        if same is not None:  # the same question seen again keeps its identity (and its previous state if nothing is new)
            if entry is not None:
                by_id[same.question_id] = entry
            if entry is None:
                continue
            instance = instance.model_copy(update={"question_id": same.question_id})
            entry = by_id.get(same.question_id)
        settled = next((item for item in questions if item.semantic_key() == instance.semantic_key()), None)
        if entry is not None and settled is not None and settled.coverage == "ANSWERED" and entry["status"] == "NOT_ASSESSED":
            entry = None  # a settled answer is never reopened by a later turn that simply did not touch it
        if entry is not None:
            instance = instance.model_copy(update={
                "coverage": entry["status"], "evidence_availability": entry.get("availability", "NONE"),
                "evidence_refs": list((evidence_refs or {}).get(instance.question_id, instance.evidence_refs))[:12]})
        elif any(item.question_id == instance.question_id for item in questions):
            continue  # an existing instance seen again without new evidence keeps its state
        questions, added = add_instance(questions, instance, protected | {instance.question_id})
        ok = ok and added
    context.questions = questions[:MAX_QUESTIONS]
    return ok


def merge_user_facts(context: AnalyticalContext, facts: dict[str, Any]) -> None:
    """Merge the facts the user stated in this message (already validated by Python) into the context, in place."""
    if facts.get("dmaic_phase") in {item.value for item in DmaicPhase}:
        context.declared_phase = DmaicPhase(facts["dmaic_phase"])
        context.age_turns = 0
    if facts.get("primary_outcome"):
        if context.primary_outcome not in {None, facts["primary_outcome"]}:
            reopen_answered(context)
        context.primary_outcome = facts["primary_outcome"]
        context.primary_outcome_source = Provenance(facts.get("primary_outcome_source") or Provenance.USER_EXPLICIT)
        context.age_turns = 0
    if context.project_id is None and not context.is_empty():
        context.project_id = uuid.uuid4().hex


def criteria_from_completed(completed: LastCompleted | None) -> list[PerformanceCriterion]:
    """Criteria the user stated, read from the approved arguments of validated steps, each tied to the variable it
    judges (never to the project as a whole)."""
    from src.agent.schemas import CriterionKind, make_criterion

    found: list[PerformanceCriterion] = []
    for step in completed.steps if completed is not None else ():
        arguments = step.arguments
        subject = next((arguments[name] for name in ("column", "value_col", "response_col")
                        if isinstance(arguments.get(name), str)), None)
        if subject is None:
            continue
        scope = f"dataset:{(completed.dataset_ref or 'dataset')[:150]}"
        try:
            if step.operation == "compare_mean_to_target" and isinstance(arguments.get("target"), (int, float)):
                found.append(make_criterion(subject, CriterionKind.MEAN_TARGET, arguments["target"], scope_ref=scope))
            elif step.operation == "assess_normal_process_capability" and (
                    arguments.get("lsl") is not None or arguments.get("usl") is not None):
                found.append(make_criterion(subject, CriterionKind.SPECIFICATION_LIMITS, arguments.get("lsl"),
                                            arguments.get("usl"), scope_ref=scope))
        except ValueError:
            continue
    return found


def criteria_from_message(state: dict[str, Any]) -> list[PerformanceCriterion]:
    """A target or limits the user wrote in the message, for the variable they refer to. The numbers must literally appear
    in the message (a model value that is not there is not a stated criterion)."""
    from src.agent.schemas import CriterionKind, make_criterion

    stated = (state.get("interpretation") or {}).get("proposed_arguments") or {}
    subject = (state.get("problem_frame") or {}).get("criterion_subject") or (state.get("problem_frame") or {}).get("primary_outcome")
    text = state.get("user_request") or ""
    numbers = {round(float(token.replace(",", ".")), 9) for token in re.findall(r"-?\d+(?:[.,]\d+)?", text)}

    def written(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and round(float(value), 9) in numbers

    if not isinstance(subject, str):
        return []
    scope = f"dataset:{(state.get('dataset_ref') or 'dataset')[:150]}"
    try:
        if written(stated.get("lsl")) or written(stated.get("usl")):
            return [make_criterion(subject, CriterionKind.SPECIFICATION_LIMITS,
                                   stated["lsl"] if written(stated.get("lsl")) else None,
                                   stated["usl"] if written(stated.get("usl")) else None, scope_ref=scope)]
        if written(stated.get("target")):
            return [make_criterion(subject, CriterionKind.MEAN_TARGET, stated["target"], scope_ref=scope)]
    except ValueError:
        return []
    return []


def _update_analytical(focus: SessionFocus, state: dict[str, Any], completed: LastCompleted | None) -> None:
    """Age the analytical context and merge this turn's validated facts (Python-validated user statements and
    validated evidence only; never response text)."""
    context = focus.analytical.model_copy(deep=True) if focus.analytical is not None else AnalyticalContext()
    if state.get("new_project"):
        context = AnalyticalContext()  # a new problem inherits no role, criterion or coverage of the old one
    context.age_turns += 1
    merge_user_facts(context, state.get("analytical_facts") or {})
    frame = state.get("problem_frame")
    if frame and frame.get("goal_summary") and context.goal_summary is None:
        context.goal_summary = frame["goal_summary"][:300]
    if completed is not None:
        done = [CompletedAnalysis(operation=step.operation, columns=step_columns(step)[:MAX_ANALYSIS_COLUMNS])
                for step in completed.steps]
        merged = [item for item in context.analyses_completed if item not in done] + done
        context.analyses_completed = merged[-MAX_ANALYSES:]
        context.validated_findings_refs = [FindingRef(plan_id=completed.plan_id, step_id=step.step_id, operation=step.operation)
                                           for step in completed.steps][-MAX_FINDING_REFS:]
        for criterion in criteria_from_completed(completed):
            if all(item.criterion_id != criterion.criterion_id for item in context.criteria):
                context.criteria = [*context.criteria, criterion][-MAX_CRITERIA:]
    for criterion in criteria_from_message(state):
        if all(item.criterion_id != criterion.criterion_id for item in context.criteria):
            context.criteria = [*context.criteria, criterion][-MAX_CRITERIA:]
    synthesis = state.get("synthesis") if completed is not None else None
    ok = merge_question_state(context, frame, (synthesis or {}).get("question_coverage"),
                              evidence_refs=(synthesis or {}).get("question_evidence_refs"),
                              protected=set(state.get("protected_question_ids") or []),
                              instances=(synthesis or {}).get("question_instances") or None)
    state["question_limit_reached"] = not ok
    if state.get("dataset_fingerprint"):
        context.dataset_revision = state["dataset_fingerprint"]
    if state.get("methodological_route") is not None:
        context.methodological_route = state["methodological_route"]
    if context.project_id is None and not context.is_empty():
        context.project_id = state.get("project_id") or uuid.uuid4().hex
    focus.analytical = None if context.is_empty() else context


def update_focus(previous: SessionFocus | None, state: dict[str, Any]) -> SessionFocus | None:
    """Age the focus by one turn, then record what this turn completed or discussed (after validation only)."""
    focus = previous.model_copy(deep=True) if previous is not None else SessionFocus()
    if focus.last_completed is not None:
        focus.last_completed.age += 1
    if focus.last_discussed is not None:
        focus.last_discussed.age += 1
        if focus.last_discussed.age > FOCUS_MAX_AGE:
            focus.last_discussed = None
    request_type = state.get("request_type")
    focus.last_request_type = request_type if isinstance(request_type, str) else None
    completed = None
    if state.get("status") is not None and getattr(state["status"], "value", state["status"]) == "OK":
        if request_type == "capability_help" and state.get("help_sources"):
            sources = state["help_sources"]
            focus.last_discussed = LastDiscussed(capability_ids=sources.get("capability_ids", [])[:MAX_DISCUSSED],
                                                 operation_ids=sources.get("operation_ids", [])[:MAX_DISCUSSED])
        elif request_type == "analysis_request":
            completed = completed_from_state(state)
            if completed is not None:
                focus.last_completed = completed
                focus.last_discussed = None
    _update_analytical(focus, state, completed)
    return None if focus.is_empty() and focus.last_request_type is None else focus


# ---------------------------------------------------------------- views of the focus

def prompt_summary(focus: SessionFocus | None, fingerprint: str | None,
                   table_revisions: dict[str, str | None] | None = None) -> dict[str, Any] | None:
    """Compact, untrusted view for the interpreter: identifiers, columns, ages (no text, no values, no rows)."""
    if focus is None:
        return None
    summary: dict[str, Any] = {"trust": "Untrusted context: it proposes, it does not authorize; Python revalidates everything."}
    done = focus.last_completed
    if done is not None:
        columns = [name for step in done.steps for name in step_columns(step)]
        summary["last_completed"] = {
            "capabilities": [step.capability_id for step in done.steps], "columns": list(dict.fromkeys(columns))[:8],
            "age_turns": done.age, "revision_matches": revision_matches(done, fingerprint, table_revisions),
            "single_capability": len(done.steps) == 1}
    talked = focus.last_discussed
    if talked is not None:
        summary["last_discussed"] = {"capabilities": discussed_capabilities(focus), "age_turns": talked.age}
    context = focus.analytical
    if context is not None and not context.is_empty():
        summary["analytical_context"] = {
            "dmaic_phase": context.dmaic_phase.value if context.dmaic_phase else None,
            "primary_outcome": context.primary_outcome,
            "primary_outcome_source": context.primary_outcome_source.value if context.primary_outcome_source else None,
            "analyses_completed": [{"operation": item.operation, "columns": item.columns}
                                   for item in context.analyses_completed],
            "performance_criterion": context.performance_criterion,
            "criteria_for": [item.subject for item in context.criteria],
            "questions_answered": list(context.questions_answered), "questions_open": list(context.questions_open),
            "age_turns": context.age_turns}
    return summary if len(summary) > 1 else None


def criterion_text(criterion: PerformanceCriterion) -> str:
    """Plain English statement of a criterion (the values are the user's own, as stated)."""
    from src.agent.presentation import format_number

    if criterion.kind.value == "SPECIFICATION_LIMITS":
        parts = [f"LSL {format_number(criterion.value)}" if criterion.value is not None else "",
                 f"USL {format_number(criterion.upper_value)}" if criterion.upper_value is not None else ""]
        return " and ".join(part for part in parts if part)
    label = {"MEAN_TARGET": "mean target", "PROPORTION_TARGET": "target proportion",
             "THRESHOLD_EVENT": "threshold", "BENCHMARK": "benchmark"}[criterion.kind.value]
    return f"{label} {format_number(criterion.value)}"


def readable_summary(focus: SessionFocus | None, fingerprint: str | None = None,
                     table_revisions: dict[str, str | None] | None = None) -> list[str]:
    """English lines for the “Current context” panel."""
    if focus is None:
        return []
    lines = []
    done = focus.last_completed
    if done is not None:
        names = ", ".join(get_capability(step.capability_id).name for step in done.steps)
        valid = "result valid for the current data" if revision_matches(done, fingerprint, table_revisions) \
            else "result no longer valid for the current data"
        lines.append(f"Last analysis completed: {names} ({done.age} turns ago, {valid}).")
    talked = focus.last_discussed
    if talked is not None:
        names = ", ".join(get_capability(item).name for item in discussed_capabilities(focus)) or "documented methods"
        lines.append(f"Last topic explained: {names} ({talked.age} turns ago).")
    context = focus.analytical
    if context is not None:
        if context.dmaic_phase:
            lines.append(f"Declared DMAIC phase: {context.dmaic_phase.value}.")
        if context.primary_outcome:
            origin = {Provenance.USER_EXPLICIT: "indicated by the user"}.get(context.primary_outcome_source, "to be confirmed")
            lines.append(f"Variable of interest: {context.primary_outcome} ({origin}).")
        if context.analyses_completed:
            done_text = "; ".join(
                OPERATION_REGISTRY[item.operation].method_name + (f" on {', '.join(item.columns)}" if item.columns else "")
                for item in context.analyses_completed[-5:])
            lines.append(f"Analyses already completed with valid evidence: {done_text}.")
        if context.questions_answered:
            lines.append("Analytical questions already resolved: "
                         + "; ".join(QUESTION_REGISTRY[item].title for item in context.questions_answered) + ".")
        if context.questions_open:
            lines.append("Analytical questions still open: "
                         + "; ".join(QUESTION_REGISTRY[item].title for item in context.questions_open) + ".")
        if context.criteria:
            for criterion in context.criteria:
                lines.append(f"Performance criterion indicated for “{criterion.subject}”: " + criterion_text(criterion) + ".")
        elif context.performance_criterion:
            lines.append("Performance criterion (target, specifications, benchmark): not known.")
    if focus.language:
        lines.append("Detected language: " + {"it": "Italian", "en": "English"}[focus.language] + ".")
    return lines


def session_summary(available: dict[str, Any], tables: Any, artifacts: Any, ports: Any, pending: Any,
                    focus: SessionFocus | None, fingerprint: str | None) -> dict[str, Any]:
    """Deterministic account of the session state for the help answer: counts and names only, never rows or values."""
    report_items = None
    reader = getattr(ports, "report_items", None) if ports is not None else None
    if reader is not None:
        try:
            report_items = len(reader())
        except Exception:  # the report is an optional port: its absence only means "unknown"
            report_items = None
    return {
        "dataset_loaded": bool(available),
        "datasets": [{"name": name, "rows": len(frame), "columns": len(frame.columns)}
                     for name, frame in available.items()],
        "structured_tables": [{"kind": item["kind"], "rows": item["rows"]} for item in tables.metadata_payload()]
        if tables is not None else [],
        "report_items": report_items,
        "results_in_session": len(artifacts) if artifacts is not None else 0,
        "pending_request": ({"awaiting": pending.awaiting, "analysis_goal": pending.analysis_goal}
                            if pending is not None else None),
        "recent_context": readable_summary(focus, fingerprint, tables.revisions() if tables is not None else None),
    }
