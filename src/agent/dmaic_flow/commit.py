"""The only writer of the project state: every change passes here, against the revision it was read from.

Two doors. `commit` takes the operations proposed by the model, which never carry a number of a result: a claim names a
field and Python reads the value. `record_run`, `dataset_changed` and `table_changed` are events of the program and are
not in the model's vocabulary. A patch is applied whole or not at all.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Any, Callable, Literal, Union

from pydantic import Field, StringConstraints, TypeAdapter, ValidationError

from src.agent.capability_registry import get_capability
from src.agent.column_fit import named_columns
from src.agent.conversation_actions import quoted_request
from src.agent.dmaic_flow.admission import ALLOWED, AdmissionRecord, order_admitted
from src.agent.dmaic_flow.manifest import (
    DESCRIPTOR_METRICS,
    DESCRIPTOR_TABLES,
    IMPLEMENTED_RULES,
    MANIFEST,
    MANIFEST_VERSION,
    OBSERVED_FIELDS,
    POLICY_VERSION,
    PREDICTED_FIELDS,
    PROJECT_TABLES,
    SIGNAL_FIELDS,
    rejects_null,
)
from src.agent.dmaic_flow.review import Change, ChangeKind, ReviewPlan, review_plan
from src.agent.dmaic_flow.state import (
    CTQ,
    AnalysisRun,
    Assertion,
    Baseline,
    Benefit,
    BenefitKind,
    ClaimNumber,
    ClaimType,
    CommitEntry,
    ControlItem,
    ControlPlan,
    ControlPlanStatus,
    AskMemory,
    CountGroup,
    DataSource,
    Declaration,
    DeclarationKind,
    DefineField,
    ImprovementDirection,
    StageTransition,
    TargetBasis,
    MemoryOutcome,
    Obstacle,
    ObstacleKind,
    QUESTION_MEANING,
    QuestionType,
    RECENT_DECLARATIONS,
    SourceRole,
    memory_key,
    CountInput,
    CountStructure,
    Dependency,
    Disposition,
    EventKind,
    EvidenceClaim,
    ExperimentExecution,
    ExperimentPlan,
    ExternalResult,
    ExternalValue,
    Factor,
    Hypothesis,
    Intervention,
    InterventionStatus,
    NativeResult,
    OutcomeStatus,
    PendingRequest,
    Phase,
    PHASE_REASONS,
    PhaseRecord,
    ProblemStatement,
    ProcessChange,
    ProjectState,
    Provenance,
    Question,
    QuestionStatus,
    Record,
    Requirement,
    RequirementKind,
    RequestKind,
    ResultUse,
    StructureFact,
    StructureKind,
    SupportTarget,
    TargetOutcome,
    Variability,
    VerificationPlan,
    VerificationStatus,
    confirmation_key,
    find,
    current_requirements,
    declared,
    structure_fact,
    baseline_ready,
    use_of,
)
from src.agent.manual_results import written_numbers
from src.agent.numeric_anchors import numbers_in_text
from src.agent.schemas import AgentToolResult, WorkflowStatus
from src.agent.validation import validate_tool_result


Text = Annotated[str, StringConstraints(min_length=1, max_length=600)]
Quote = Annotated[str, StringConstraints(max_length=600)]
EQUIVALENCE_ASSERTIONS = frozenset({"equivalence", "absence_of_effect", "equality"})
CONTROL_FIELDS = ("source", "sample_frequency", "criterion", "reaction", "owner")


class Refused(Exception):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code, self.detail = code, detail


class RecentMessage(Record):
    id: str
    text: str


def message_ref(text: str) -> str:
    return "m" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class CommitContext(Record):
    message: str = ""
    turn: int = 0
    author: Literal["model", "user_event", "program"] = "model"
    reason: str = ""
    columns: tuple[str, ...] = ()  # dataset column names: digits inside them are not numbers of a claim
    table_columns: tuple[str, ...] = ()  # column names of the session's summary tables: a declaration may name them
    earlier: tuple[str, ...] = ()  # the user's earlier messages the conversation still sees, newest first
    message_id: str | None = None  # id of the current message; None: read from its text
    recent: tuple[RecentMessage, ...] = ()  # the user's own recent messages shown to the model, newest first
    guided: bool = False  # the guided path of the project mode (step 3): its operations are accepted
    snapshot: Any = None  # the data the project mode reads in this turn (guide.Snapshot): results are judged on them
    held: str | None = None  # Stop or the veto of the turn: no new evidence is attributed while it holds
    data: Any = None  # the dataset of the turn and its tables: a new answer on the time order judges again, on them,
    tables: Any = None  # the charts already computed (`_no_longer_admitted`)


class Refusal(Record):
    code: str
    detail: str = ""
    operation: int | None = None


class CommitResult(Record):
    state: ProjectState
    applied: bool
    refusal: Refusal | None = None
    created: tuple[str, ...] = ()
    review: ReviewPlan | None = None


class FieldRef(Record):
    ref: str
    path: str
    source: Literal["native", "user"] = "native"


class SetProblem(Record):
    op: Literal["set_problem"]
    effect: Text
    recipient: Text | None = None
    quote: Quote | None = None


class SetPhase(Record):
    op: Literal["set_phase"]
    phase: Phase
    quote: Quote | None = None
    reason_id: str | None = None


class AddQuestion(Record):
    op: Literal["add_question"]
    kind: Literal["practical", "analytical"]
    text: Text
    original_request: Quote | None = None
    parent_ref: str | None = None
    intent: str | None = None


class UpdateQuestion(Record):
    op: Literal["update_question"]
    question_id: str
    status: QuestionStatus | None = None
    disposition: Disposition | None = None
    claim_refs: tuple[str, ...] = ()
    quote: Quote | None = None


class AddHypothesis(Record):
    op: Literal["add_hypothesis"]
    mechanism: Text
    prediction: Text
    alternatives: tuple[Text, ...] = ()
    question_ref: str | None = None
    quote: Quote | None = None


class AssessHypothesis(Record):
    op: Literal["assess_hypothesis"]
    hypothesis_id: str
    target: SupportTarget
    status: OutcomeStatus
    claim_refs: tuple[str, ...] = ()


class AddVerificationPlan(Record):
    op: Literal["add_verification_plan"]
    design: Text
    hypothesis_ref: str | None = None
    question_ref: str | None = None
    capabilities: tuple[str, ...] = ()
    response: str | None = None
    factors: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    direction: Literal["a_greater", "a_less", "different", "positive", "negative"] | None = None
    source_ref: str = "dataset"


class SetVerificationStatus(Record):
    op: Literal["set_verification_status"]
    plan_id: str
    status: VerificationStatus
    quote: Quote | None = None


class DeclareCTQ(Record):
    op: Literal["declare_ctq"]
    title: Text
    column: str | None = None
    unit: str | None = None
    definition: Text | None = None
    quote: Quote


class ReviseCTQ(Record):
    op: Literal["revise_ctq"]
    ctq_id: str
    title: Text | None = None
    unit: str | None = None
    definition: Text | None = None
    quote: Quote


class DeclareRequirement(Record):
    op: Literal["declare_requirement"]
    kind: RequirementKind
    column: str | None = None
    ctq_ref: str | None = None
    lsl: float | None = None
    usl: float | None = None
    target: float | None = None
    unit: str | None = None
    quote: Quote


class ReviseRequirement(Record):
    op: Literal["revise_requirement"]
    requirement_id: str
    lsl: float | None = None
    usl: float | None = None
    target: float | None = None
    quote: Quote


class AddBaseline(Record):
    op: Literal["add_baseline"]
    ctq_ref: str


class AttachBaselineRun(Record):
    op: Literal["attach_baseline_run"]
    baseline_id: str
    run_ref: str


class AssessVariability(Record):
    op: Literal["assess_variability"]
    baseline_id: str
    run_ref: str | None = None


class RecordProcessChange(Record):
    op: Literal["record_process_change"]
    baseline_id: str
    date: Text
    configuration: Text
    quote: Quote


class ConfirmStructure(Record):
    op: Literal["confirm_structure"]
    kind: StructureKind
    value: bool
    columns: tuple[str, ...] = ()
    question_ref: str | None = None
    quote: Quote


class CountEntry(Record):
    label: Text
    events: int
    total: int


class DeclareCounts(Record):
    op: Literal["declare_counts"]
    event: Text
    event_kind: EventKind
    unit: Text
    groups: tuple[CountEntry, ...]
    structure: CountStructure = "unknown"
    quote: Quote


class ReviseCounts(Record):
    op: Literal["revise_counts"]
    count_input_id: str
    groups: tuple[CountEntry, ...] | None = None
    structure: CountStructure | None = None
    quote: Quote


class ExternalEntry(Record):
    name: Text
    value: float | str
    unit: str | None = None


class RegisterExternalResult(Record):
    op: Literal["register_external_result"]
    method: Text
    values: tuple[ExternalEntry, ...] = ()
    establishes_equivalence: bool = False
    quote: Quote


class AskUser(Record):
    op: Literal["ask_user"]
    kind: RequestKind
    reason: Text
    fields: tuple[str, ...] = ()
    structure_kind: StructureKind | None = None
    columns: tuple[str, ...] = ()
    blocks_questions: tuple[str, ...] = ()
    blocks_actions: tuple[str, ...] = ()
    valid_values: dict[str, Any] = {}


class AnswerRequest(Record):
    op: Literal["answer_request"]
    request_id: str
    answered_fields: tuple[str, ...] = ()
    values: dict[str, Any] = {}
    cancelled: bool = False
    quote: Quote


class AddClaim(Record):
    op: Literal["add_claim"]
    claim_type: ClaimType
    assertion: Assertion = "none"
    statement: Text
    question_ref: str
    numbers: tuple[FieldRef, ...] = ()
    run_refs: tuple[str, ...] = ()
    external_refs: tuple[str, ...] = ()
    hypothesis_ref: str | None = None
    design_ref: str | None = None
    intervention_ref: str | None = None
    control_plan_ref: str | None = None
    alternatives: tuple[Text, ...] = ()
    limits: tuple[Text, ...] = ()
    rules: tuple[str, ...] = ()


class LinkResult(Record):
    op: Literal["link_result"]
    run_ref: str
    question_ref: str
    state: Literal["current", "historical_only"] = "current"
    reason: Text | None = None


class AddIntervention(Record):
    op: Literal["add_intervention"]
    mechanism: Text
    ctq_ref: str | None = None
    alternatives: tuple[Text, ...] = ()
    constraints: tuple[Text, ...] = ()


class SetInterventionStatus(Record):
    op: Literal["set_intervention_status"]
    intervention_id: str
    status: InterventionStatus
    quote: Quote | None = None
    claim_refs: tuple[str, ...] = ()
    reason: Text | None = None


class AddBenefit(Record):
    op: Literal["add_benefit"]
    intervention_id: str
    kind: BenefitKind
    description: Text
    value: float | None = None
    unit: str | None = None
    quote: Quote | None = None


class RecordExecution(Record):
    op: Literal["record_execution"]
    plan_ref: str | None = None
    response_col: str
    factor_cols: tuple[str, ...]
    runs_reported: int | None = None
    replicates_effective: int | None = None
    deviations: tuple[Text, ...] = ()
    quote: Quote


class AddControlPlan(Record):
    op: Literal["add_control_plan"]
    items: tuple[ControlItem, ...]
    specification_ref: str | None = None
    limits_run_ref: str | None = None


class SetControlPlanStatus(Record):
    op: Literal["set_control_plan_status"]
    plan_id: str
    status: ControlPlanStatus
    quote: Quote | None = None


class ReportChange(Record):
    op: Literal["report_change"]
    kind: ChangeKind
    ref: str | None = None
    quote: Quote


Operation = Annotated[Union[
    SetProblem, SetPhase, AddQuestion, UpdateQuestion, AddHypothesis, AssessHypothesis, AddVerificationPlan,
    SetVerificationStatus, DeclareCTQ, ReviseCTQ, DeclareRequirement, ReviseRequirement, AddBaseline, AttachBaselineRun,
    AssessVariability, RecordProcessChange, ConfirmStructure, DeclareCounts, ReviseCounts, RegisterExternalResult,
    AskUser, AnswerRequest, AddClaim, LinkResult, AddIntervention, SetInterventionStatus, AddBenefit, RecordExecution,
    AddControlPlan, SetControlPlanStatus, ReportChange,
], Field(discriminator="op")]
PATCH = TypeAdapter(list[Operation])


def _said(quote: str | None, context: CommitContext) -> str:
    words = quoted_request(quote, context.message)
    if words is None:
        raise Refused("quote_not_in_message", "The user's words were not found in the current message.")
    return words


def _user(quote: str | None, context: CommitContext, nature: str = "observation") -> Provenance:
    return Provenance(origin="user_statement", nature=nature, quote=_said(quote, context), turn=context.turn,
                      message_id=context.message_id or message_ref(context.message))


def _model(context: CommitContext, nature: str = "proposal") -> Provenance:
    return Provenance(origin="model_interpretation", nature=nature, turn=context.turn)


def _numeric_requirement_words(quote: str, context: CommitContext) -> str:
    # A digit inside an identifier (such as "KPIs_met >80%") is not an independently declared target.
    for column in sorted(context.columns, key=len, reverse=True):
        if any(char.isalpha() for char in column):
            quote = quote.replace(column, "")
    return quote


def _in_words(values: list[float | int | None], words: str) -> None:
    """A number the user declared stands in the words the user wrote: never one read from the data or computed."""
    known = numbers_in_text(words)
    for value in values:
        if value is not None and not any(abs(float(value) - item) <= 1e-9 * max(1.0, abs(item)) for item in known):
            raise Refused("number_not_in_user_words", f"{value} is not in the user's words.")


def _check_fact_numbers(values, quote: str) -> None:
    for value in values:
        if value and not numbers_in_text(value) <= numbers_in_text(quote):
            raise Refused("number_not_in_user_words", "A number of the fact is missing from its quoted words.")


def _new_id(state: ProjectState, prefix: str) -> tuple[ProjectState, str]:
    return state.model_copy(update={"next_id": state.next_id + 1}), f"{prefix}{state.next_id}"


def _append(state: ProjectState, field: str, record: Any) -> ProjectState:
    return state.model_copy(update={field: (*getattr(state, field), record)})


def _replace(state: ProjectState, field: str, record: Any) -> ProjectState:
    items = tuple(record if item.id == record.id else item for item in getattr(state, field))
    return state.model_copy(update={field: items})


def _required(items: tuple, item_id: str | None, kind: str) -> Any:
    found = find(items, item_id)
    if found is None:
        raise Refused("unknown_reference", f"Unknown {kind}: {item_id}.")
    return found


def _digest(native: NativeResult) -> str:
    return hashlib.sha256(native.model_dump_json().encode("utf-8")).hexdigest()


def _apply_review(state: ProjectState, plan: ReviewPlan, reason: str) -> ProjectState:
    """Everything a change reaches goes to review; the runs and their technical outcome are not touched."""
    uses = tuple(use.model_copy(update={"state": "needs_review", "reason": reason})
                 if (use.run_ref, use.question_ref) in plan.uses else use for use in state.uses)
    claims = tuple(item.model_copy(update={"status": "needs_review"}) if item.id in plan.claims else item
                   for item in state.claims)

    def outcome(item: TargetOutcome) -> TargetOutcome:
        return (item.model_copy(update={"status": "needs_review"}) if set(item.claim_refs) & set(plan.claims) else item)

    hypotheses = tuple(item.model_copy(update={"on_prediction": outcome(item.on_prediction),
                                               "on_mechanism": outcome(item.on_mechanism)})
                       if item.id in plan.hypotheses else item for item in state.hypotheses)
    questions = tuple(item.model_copy(update={"status": "needs_review"}) if item.id in plan.questions else item
                      for item in state.questions)
    interventions = tuple(item.model_copy(update={"status": "needs_review"}) if item.id in plan.interventions else item
                          for item in state.interventions)
    baselines = tuple(_baseline_to_review(item, plan) for item in state.baselines)
    control_plans = tuple(item.model_copy(update={"status": "needs_review"}) if item.id in plan.control_plans else item
                          for item in state.control_plans)
    return state.model_copy(update={"uses": uses, "claims": claims, "hypotheses": hypotheses, "questions": questions,
                                    "interventions": interventions, "baselines": baselines,
                                    "control_plans": control_plans})


def _baseline_to_review(item: Baseline, plan: ReviewPlan) -> Baseline:
    if item.id not in plan.baselines:
        return item
    return item.model_copy(update={"status": "needs_review",
                                   "variability": item.variability.model_copy(update={"status": "needs_review"})})


def _review(state: ProjectState, change: Change, reason: str) -> ProjectState:
    return _apply_review(state, review_plan(state, change), reason)


def _set_problem(state: ProjectState, op: SetProblem, context: CommitContext) -> tuple[ProjectState, str | None]:
    if op.quote is not None and context.guided:
        provenance, _ = _attested(op.quote, context, recent=True)
    elif op.quote is not None and quoted_request(op.quote, context.message) is not None:
        provenance = _user(op.quote, context)
    elif state.problem is not None and state.problem.provenance.origin == "user_statement":
        raise Refused("user_statement_kept", "A proposal never replaces what the user declared.")
    else:
        provenance = _model(context)
    problem = ProblemStatement(effect=op.effect, recipient=op.recipient, provenance=provenance)
    if state.problem and (state.problem.effect, state.problem.recipient, state.problem.provenance.origin) == (
            problem.effect, problem.recipient, provenance.origin):
        return state, None
    if context.guided and provenance.quote:
        _check_fact_numbers((op.effect, op.recipient), provenance.quote)
    history = (*state.problem_versions, state.problem) if state.problem else state.problem_versions
    return state.model_copy(update={"problem": problem, "problem_versions": history}), None


def baseline_sufficient(state: ProjectState, baseline: Baseline) -> bool:
    """The baseline rule of 18 November (decision 1): measured, no change of configuration, and its variation verified
    by a control chart or, when the user did not attest a time order, a hint from the shape of the distribution."""
    from src.agent.dmaic_flow import guide  # the guide reads the commit: imported when the rule is applied

    if baseline.status != "measured" or baseline.process_changes:
        return False
    found, _ = guide.variation(state, baseline)
    return found == "verified_by_chart" or (found == "hint_from_shape" and guide.order(state) != "attested")


def _set_phase(state: ProjectState, op: SetPhase, context: CommitContext) -> tuple[ProjectState, str | None]:
    declared = state.phase is not None and state.phase.provenance.origin == "user_statement"
    if op.quote is not None and quoted_request(op.quote, context.message) is not None:
        record = PhaseRecord(phase=op.phase, provenance=_user(op.quote, context, "decision"))
    elif declared and state.phase.phase == op.phase:
        return state, None  # the same phase proposed again keeps the user's declaration
    elif declared:
        raise Refused("user_statement_kept", "A proposed phase never replaces the phase the user declared.")
    elif op.reason_id is None:
        raise Refused("phase_reason_required", "A proposed phase says why it was recognised.")
    elif PHASE_REASONS.get(op.reason_id) != op.phase:
        raise Refused("phase_reason_not_of_this_phase", "The reason belongs to another phase, or is not in the list.")
    elif (op.phase in ("analyze", "improve", "control") and state.baselines
          and not any(baseline_sufficient(state, item) for item in state.baselines)):
        raise Refused("baseline_not_ready", "No baseline is sufficient for Analyze: with a declared time order its "
                                            "variation needs a control chart; without one, the shape of the "
                                            "distribution is a hint with its limit. A description alone is not "
                                            "enough.")
    else:
        record = PhaseRecord(phase=op.phase, provenance=_model(context), reason_id=op.reason_id)
    return state.model_copy(update={"phase": record}), None


def _add_question(state: ProjectState, op: AddQuestion, context: CommitContext) -> tuple[ProjectState, str | None]:
    if op.parent_ref is not None:
        _required(state.questions, op.parent_ref, "question")
    if op.kind == "analytical" and op.parent_ref is None and op.original_request is None:
        raise Refused("analytical_question_needs_parent", "An analytical question derives from a request.")
    original = _said(op.original_request, context) if op.kind == "practical" or op.original_request else None
    provenance = _user(op.original_request, context) if op.kind == "practical" else _model(context)
    if context.guided:
        for item in state.questions:
            if item.status != "cancelled" and (item.kind, item.text, item.parent_ref, item.original_request,
                    item.intent) == (op.kind, op.text, op.parent_ref, original, op.intent):
                return state, item.id
    state, new_id = _new_id(state, "q")
    question = Question(id=new_id, kind=op.kind, text=op.text, original_request=original, parent_ref=op.parent_ref,
                        intent=op.intent, provenance=provenance)
    return _append(state, "questions", question), new_id


QUESTION_MOVES = {
    "open": {"in_progress", "waiting", "resolved_in_scope", "cancelled"},
    "in_progress": {"waiting", "resolved_in_scope", "cancelled"},
    "waiting": {"in_progress", "cancelled"},
    "resolved_in_scope": {"needs_review"},
    "needs_review": {"in_progress", "resolved_in_scope", "cancelled"},
    "cancelled": set(),
}


def _active_claims(state: ProjectState, refs: tuple[str, ...]) -> list[EvidenceClaim]:
    claims = [_required(state.claims, ref, "claim") for ref in refs]
    if any(item.status != "active" for item in claims):
        raise Refused("claim_under_review", "A claim under review supports nothing until it is reassessed.")
    return claims


def _update_question(state: ProjectState, op: UpdateQuestion, context: CommitContext) -> tuple[ProjectState, str | None]:
    question = _required(state.questions, op.question_id, "question")
    update: dict[str, Any] = {}
    if op.disposition is not None:
        update["disposition"] = op.disposition
    if op.status is not None and op.status != question.status:
        if op.status not in QUESTION_MOVES[question.status]:
            raise Refused("transition_not_allowed", f"{question.status} -> {op.status}")
        if op.status == "cancelled":
            _said(op.quote, context)
        if op.status == "resolved_in_scope":
            if question.kind == "practical":
                _said(op.quote, context)  # a child answered does not close the decision the user has to take
            elif not _active_claims(state, op.claim_refs):
                raise Refused("resolution_needs_evidence", "An analytical question is resolved by claims.")
            update["evidence_refs"] = tuple(op.claim_refs)
        update["status"] = op.status
    if not update:
        return state, None
    return _replace(state, "questions", question.model_copy(update=update)), None


def _add_hypothesis(state: ProjectState, op: AddHypothesis, context: CommitContext) -> tuple[ProjectState, str | None]:
    if op.question_ref is not None:
        _required(state.questions, op.question_ref, "question")
    provenance = (_user(op.quote, context, "hypothesis") if op.quote else _model(context, "hypothesis"))
    if context.guided:
        if provenance.quote:
            _check_fact_numbers((op.mechanism, op.prediction, *op.alternatives), provenance.quote)
        for item in state.hypotheses:
            if (item.mechanism, item.prediction, item.alternatives, item.question_ref, item.provenance.origin) == (
                    op.mechanism, op.prediction, op.alternatives, op.question_ref, provenance.origin):
                return state, item.id
    state, new_id = _new_id(state, "h")
    return _append(state, "hypotheses", Hypothesis(id=new_id, mechanism=op.mechanism, prediction=op.prediction,
                                                   alternatives=op.alternatives, question_ref=op.question_ref,
                                                   provenance=provenance)), new_id


PREDICTION_CLAIMS = frozenset({"population_inference", "association"})


def _guided_model(state: ProjectState, context: CommitContext) -> bool:
    """A write of the model on a project whose guided path is started: what it attributes is checked by the guide."""
    return context.guided and context.author == "model" and state.guide.started


def _not_held(state: ProjectState, context: CommitContext) -> None:
    if _guided_model(state, context) and context.held is not None:
        raise Refused("held_by_the_turn", "Stop or the user's request for this message holds every new evidence.")


def _attributed(state: ProjectState, hypothesis_id: str, run_refs: tuple[str, ...], context: CommitContext,
                status: str | None = None) -> None:
    """On the guided path a result supports or contradicts the current prediction of a hypothesis only through the
    same check as the link of the verification (the comparison of its plan, on current data, admitted for inference),
    and with the outcome that result shows. A description describes; a historical result stays consultable."""
    from src.agent.dmaic_flow.guide_events import prediction_attribution

    if context.snapshot is None:
        raise Refused("attribution_needs_the_data", "The result is judged on the data loaded now.")
    for run_ref in run_refs:
        proposal = prediction_attribution(state, hypothesis_id, run_ref, context.snapshot)
        if not proposal.accepted:
            raise Refused(proposal.code, proposal.detail or "This result is not the planned verification.")
        if status is not None and proposal.prediction != status:
            raise Refused("outcome_not_shown_by_the_result",
                          f"The planned result shows {proposal.prediction or 'no decision'}, not {status}.")


def _assess_hypothesis(state: ProjectState, op: AssessHypothesis, context: CommitContext) -> tuple[ProjectState, str | None]:
    """The two outcomes are written apart: an observed prediction says nothing of the mechanism."""
    hypothesis = _required(state.hypotheses, op.hypothesis_id, "hypothesis")
    _not_held(state, context)
    if op.status in ("needs_review", "not_assessed"):
        raise Refused("transition_not_allowed", "Only a review sends an outcome to review.")
    claims = _active_claims(state, op.claim_refs)
    if not claims:
        raise Refused("outcome_needs_evidence", "An outcome needs claims in scope.")
    if all(item.claim_type == "priority" for item in claims):
        raise Refused("ranking_is_not_evidence", "A ranking updates priorities, not the support of a hypothesis.")
    only_not_rejected = all(item.assertion == "not_rejected" for item in claims)
    if op.status == "supported_in_scope" and only_not_rejected:
        raise Refused("not_rejected_supports_nothing", "Not rejecting a null hypothesis supports no outcome.")
    if op.status == "contradicted_in_scope" and only_not_rejected:
        raise Refused("not_rejected_does_not_contradict", "A p-value above alpha alone does not contradict a cause.")
    if op.target == "causal_mechanism" and op.status == "supported_in_scope" and not any(
            item.claim_type in ("causal_support_in_scope", "intervention_effect_in_scope")
            and item.hypothesis_ref == hypothesis.id for item in claims):
        raise Refused("mechanism_needs_causal_claim", "The mechanism needs its own claim, with design and alternatives.")
    if _guided_model(state, context) and op.target == "observable_prediction":
        for claim in claims:
            if claim.hypothesis_ref != hypothesis.id:
                raise Refused("claim_of_another_hypothesis", "The claim does not speak of this hypothesis.")
            _attributed(state, hypothesis.id, claim.run_refs, context, op.status)
    outcome = TargetOutcome(status=op.status, claim_refs=op.claim_refs)
    field = "on_prediction" if op.target == "observable_prediction" else "on_mechanism"
    return _replace(state, "hypotheses", hypothesis.model_copy(update={field: outcome})), None


def _add_verification_plan(state: ProjectState, op: AddVerificationPlan,
                           context: CommitContext) -> tuple[ProjectState, str | None]:
    hypothesis = _required(state.hypotheses, op.hypothesis_ref, "hypothesis") if op.hypothesis_ref else None
    unknown = [item for item in op.capabilities if get_capability(item) is None]
    if unknown:
        raise Refused("capability_not_available", "Not registered: " + ", ".join(unknown))
    if op.question_ref is not None:
        _required(state.questions, op.question_ref, "question")
    question = find(state.questions, op.question_ref or (hypothesis.question_ref if hypothesis else None))
    if question is not None and _opposed(_comparison(question.groups, question.direction),
                                         _comparison(op.groups, op.direction)):
        raise Refused("plan_against_the_question", "The plan verifies the opposite direction of the question.")
    state, new_id = _new_id(state, "v")
    state = _append(state, "verification_plans", VerificationPlan(
        id=new_id, design=op.design, hypothesis_ref=op.hypothesis_ref, question_ref=op.question_ref,
        question_version=question.version if question else 1,
        provenance=_model(context), capabilities=op.capabilities, response=op.response, factors=op.factors,
        groups=op.groups, direction=op.direction, source_ref=op.source_ref))
    if hypothesis is not None:
        state = _replace(state, "hypotheses", hypothesis.model_copy(update={"status": "test_planned"}))
    return state, new_id


VERIFICATION_MOVES = {
    "draft": {"ready", "cancelled"},
    "ready": {"reported_executed", "needs_review", "cancelled"},
    "reported_executed": {"evaluated", "needs_review"},
    "evaluated": {"needs_review"},
    "needs_review": {"ready", "cancelled"},
    "cancelled": set(),
}


def _set_verification(state: ProjectState, op: SetVerificationStatus, context: CommitContext) -> tuple[ProjectState, str | None]:
    plan = _required(state.verification_plans, op.plan_id, "verification plan")
    if op.status not in VERIFICATION_MOVES[plan.status]:
        raise Refused("transition_not_allowed", f"{plan.status} -> {op.status}")
    if op.status == "reported_executed":
        _said(op.quote, context)  # a generated plan does not prove that anything happened
    return _replace(state, "verification_plans", plan.model_copy(update={"status": op.status})), None


def _declare_ctq(state: ProjectState, op: DeclareCTQ, context: CommitContext) -> tuple[ProjectState, str | None]:
    provenance = _user(op.quote, context)
    if context.guided:
        _check_fact_numbers((op.title, op.unit, op.definition), provenance.quote)
        for item in state.ctqs:
            if (item.title, item.column, item.unit, item.definition) == (op.title, op.column, op.unit, op.definition):
                return state, item.id
    state, new_id = _new_id(state, "ctq")
    return _append(state, "ctqs", CTQ(id=new_id, title=op.title, column=op.column, unit=op.unit,
                                      definition=op.definition, provenance=provenance)), new_id


def _revise_ctq(state: ProjectState, op: ReviseCTQ, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A new title is presentation; a new unit or definition is a material change."""
    item = _required(state.ctqs, op.ctq_id, "CTQ")
    provenance = _user(op.quote, context)
    material = ((op.unit is not None and op.unit != item.unit)
                or (op.definition is not None and op.definition != item.definition))
    update = {"revision": item.revision + 1, "provenance": provenance, "title": op.title or item.title,
              "unit": op.unit if op.unit is not None else item.unit,
              "definition": op.definition if op.definition is not None else item.definition,
              "definition_revision": item.definition_revision + (1 if material else 0)}
    if context.guided:
        _check_fact_numbers((op.title, op.unit, op.definition), provenance.quote)
        if not material and update["title"] == item.title:
            return state, None
    state = _append(state, "ctq_versions", item)
    state = _replace(state, "ctqs", item.model_copy(update=update))
    if material:
        state = _review(state, Change(kind="definition", ref=item.id), "definition changed")
    return state, None


def _declare_requirement(state: ProjectState, op: DeclareRequirement, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Target and specification are different objects, and neither is ever read from the data."""
    provenance = _user(op.quote, context, "decision")
    _in_words([op.lsl, op.usl, op.target], _numeric_requirement_words(provenance.quote, context))
    if op.lsl is None and op.usl is None and op.target is None:
        raise Refused("empty_requirement", "A numeric requirement needs a value. Record a direction alone with "
                                           "record_define_fact, field improvement_direction.")
    if op.kind == "improvement_target" and (op.lsl is not None or op.usl is not None):
        raise Refused("target_is_not_a_specification", "An improvement target has no specification limits.")
    if op.ctq_ref is not None:
        _required(state.ctqs, op.ctq_ref, "CTQ")
    return _store_requirement(state, op, provenance, guided=context.guided)


def _store_requirement(state: ProjectState, op: DeclareRequirement, provenance: Provenance, *, guided: bool,
                       basis: TargetBasis = "level") -> tuple[ProjectState, str]:
    ctq = find(state.ctqs, op.ctq_ref)
    if guided and ctq is None and op.column:
        matches = [item for item in state.ctqs if item.column == op.column]
        ctq = matches[0] if len(matches) == 1 else None
    if ctq and op.column and ctq.column and ctq.column != op.column:
        raise Refused("measure_mismatch", "The column differs from the referenced measure.")
    population = declared(state, "problem", "scope")
    target = guided and op.kind == "improvement_target"
    values = dict(kind=op.kind, column=op.column, ctq_ref=ctq.id if ctq else op.ctq_ref,
                  lsl=op.lsl, usl=op.usl, target=op.target, unit=op.unit, basis=basis,
                  definition_revision=ctq.definition_revision if target and ctq else None,
                  population_ref=population.id if target and population else None)
    for item in current_requirements(state) if guided else ():
        if all(getattr(item, key) == value for key, value in values.items()):
            if not target or item.provenance.quote == provenance.quote:
                return state, item.id
    if target and ctq:
        if basis != "relative_change" and ctq.unit and op.unit and ctq.unit != op.unit:
            raise Refused("target_unit_mismatch", "Use the measure's unit, or specify a relative change.")
        previous = next((item for item in reversed(current_requirements(state))
                         if item.kind == op.kind and item.ctq_ref == ctq.id), None)
        if previous:
            revised = previous.model_copy(update={**values, "provenance": provenance,
                                                  "revision": previous.revision + 1})
            state = _append(state, "requirements", revised)
            return _review(state, Change(kind="specification", ref=previous.id), "target changed"), previous.id
    state, new_id = _new_id(state, "req")
    return _append(state, "requirements", Requirement(id=new_id, provenance=provenance, **values)), new_id


def _record_target(state: ProjectState, op: RecordTarget, context: CommitContext) -> tuple[ProjectState, str]:
    measure = _required(state.ctqs, op.ctq_ref, "CTQ")
    provenance, _ = _attested(op.quote, context, "decision", recent=True)
    if op.unit != measure.unit and op.unit not in provenance.quote:
        raise Refused("unit_not_attested", "Use the declared unit of the measure or the unit in the quoted target.")
    _in_words([op.target], _numeric_requirement_words(provenance.quote, context))
    requirement = DeclareRequirement(op="declare_requirement", kind="improvement_target", target=op.target,
                                     ctq_ref=op.ctq_ref, unit=op.unit, quote=op.quote)
    return _store_requirement(state, requirement, provenance, guided=True, basis=op.basis)


def _revise_requirement(state: ProjectState, op: ReviseRequirement, context: CommitContext) -> tuple[ProjectState, str | None]:
    item = _required(state.requirements, op.requirement_id, "requirement")
    provenance = _user(op.quote, context, "decision")
    _in_words([op.lsl, op.usl, op.target], _numeric_requirement_words(provenance.quote, context))
    if item.kind == "improvement_target" and (op.lsl is not None or op.usl is not None):
        raise Refused("target_is_not_a_specification", "An improvement target has no specification limits.")
    if context.guided and all(value is None or value == getattr(item, key)
                              for key, value in (("lsl", op.lsl), ("usl", op.usl), ("target", op.target))):
        return state, None
    revised = item.model_copy(update={"revision": item.revision + 1, "provenance": provenance,
                                      "lsl": op.lsl if op.lsl is not None else item.lsl,
                                      "usl": op.usl if op.usl is not None else item.usl,
                                      "target": op.target if op.target is not None else item.target})
    state = _append(state, "requirements", revised)
    return _review(state, Change(kind="specification", ref=item.id), "specification changed"), None


def _add_baseline(state: ProjectState, op: AddBaseline, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A baseline starts «to measure»: no field can give it a value that a measure did not produce."""
    _required(state.ctqs, op.ctq_ref, "CTQ")
    state, new_id = _new_id(state, "b")
    return _append(state, "baselines", Baseline(id=new_id, ctq_ref=op.ctq_ref, provenance=_model(context))), new_id


def _on_ctq_column(state: ProjectState, run: AnalysisRun, baseline: Baseline, context: CommitContext) -> None:
    ctq = _required(state.ctqs, baseline.ctq_ref, "CTQ")
    used = [value for value in run.arguments.values() if isinstance(value, str)]
    used += [item for value in run.arguments.values() if isinstance(value, list) for item in value]
    used += list(run.scope_columns)
    if context.snapshot is not None and context.author != "model":  # the link of the application only
        from src.agent.dmaic_flow.guide_events import measured

        used += list(measured(run, context.snapshot))
    if ctq.column is not None and used and ctq.column not in used:  # no column named: a summary of all the columns
        raise Refused("run_not_on_the_ctq", "This result does not describe the measure of the baseline.")


def _attach_baseline_run(state: ProjectState, op: AttachBaselineRun, context: CommitContext) -> tuple[ProjectState, str | None]:
    baseline = _required(state.baselines, op.baseline_id, "baseline")
    run = _succeeded(state, op.run_ref)
    _on_ctq_column(state, run, baseline, context)
    updated = baseline.model_copy(update={"status": "measured", "run_refs": (*baseline.run_refs, run.id)})
    return _replace(state, "baselines", updated), None


def _assess_variability(state: ProjectState, op: AssessVariability, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Common or special causes, read from the signals of a chart on a declared order; never stated from a description."""
    baseline = _required(state.baselines, op.baseline_id, "baseline")
    if op.run_ref is None:
        variability = Variability(status="order_unknown")
    else:
        run = _succeeded(state, op.run_ref)
        if MANIFEST[run.capability_id].role != "signal":
            raise Refused("variability_needs_a_control_chart", "A description does not assess the variability.")
        _on_ctq_column(state, run, baseline, context)
        total = run.native.metrics["violations_total"]
        variability = Variability(status="signal_in_rules" if total else "no_signal_in_rules", run_ref=run.id,
                                  violations_total=total)
    return _replace(state, "baselines", baseline.model_copy(update={"variability": variability})), None


def _record_process_change(state: ProjectState, op: RecordProcessChange, context: CommitContext) -> tuple[ProjectState, str | None]:
    baseline = _required(state.baselines, op.baseline_id, "baseline")
    change = ProcessChange(date=op.date, configuration=op.configuration, provenance=_user(op.quote, context))
    updated = baseline.model_copy(update={"process_changes": (*baseline.process_changes, change)})
    state = _replace(state, "baselines", updated)
    return _review(state, Change(kind="configuration"), "process configuration changed"), None


def _close_request(state: ProjectState, key: str) -> ProjectState:
    """Only a question still open is answered: one withdrawn, made obsolete by new data or cancelled keeps its
    status (user decision of 25 November)."""
    requests = tuple(item.model_copy(update={"status": "answered"})
                     if item.request_key == key and item.status in ("open", "partially_answered") else item
                     for item in state.requests)
    return state.model_copy(update={"requests": requests})


def _asked_by_button(state: ProjectState, kind: str, revision: str | None, counts: str | None = None) -> bool:
    """A question of the application on this kind of structure is open: only its Yes/No buttons answer it."""
    prefix = f"confirm|{kind}|" + (f"{counts}|" if counts is not None else "")
    return any(item.by_button and item.status in ("open", "partially_answered") and item.request_key.startswith(prefix)
               and item.request_key.endswith(f"|{revision}") for item in state.requests)


BUTTON_ANSWER = "The application asked this question: the user answers it with the Yes/No buttons, not with a quote."


def _dataset_columns(op: ConfirmStructure, context: CommitContext) -> tuple[str, ...]:
    """The columns of a declaration as the dataset or its summary tables name them, each once. A name they do not have
    is taken only when the quote writes that column in full with other capitals; which column is meant stays the
    model's reading."""
    known = tuple(dict.fromkeys((*context.columns, *context.table_columns)))
    if not known:
        return op.columns
    named = named_columns(op.quote, dict.fromkeys(known, "other"))
    resolved = []
    for name in op.columns:
        same = [column for column in named if column.casefold() == name.casefold()]
        if name not in known and len(same) != 1:
            raise Refused("column_not_in_dataset", f"{name} is not a column of the dataset or of its summary tables: "
                                                   "name it exactly as written there.")
        resolved.append(name if name in known else same[0])
    return tuple(dict.fromkeys(resolved))


def _no_longer_admitted(before: ProjectState, after: ProjectState, context: CommitContext) -> ProjectState:
    """After a new answer on the time order, written or clicked: a chart on the data loaded now goes to review when the
    answers admitted it before and do not admit it now; a chart another answer still admits stays (user decision of
    26 November). The judgement is the admission's own rule (`order_admitted`), never a second copy of it."""
    facts = {fact.id: fact for fact in after.structure_facts}
    charts = [run for run in after.runs if run.status == "succeeded" and any(
        item.component == "order" and item.ref in facts and facts[item.ref].dataset_revision == after.dataset_revision
        for item in run.depends_on)]
    runs = {run.id for run in charts if order_admitted(before, run, context.data, context.tables)
            and not order_admitted(after, run, context.data, context.tables)}
    if not runs:
        return after
    return _apply_review(after, review_plan(after, Change(kind="structure"), runs), "data structure changed")


def _confirm_structure(state: ProjectState, op: ConfirmStructure, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Only the user's own words confirm a structure: the model cannot set these facts. While the application waits for
    the answer to its own question on this kind of structure and the same columns, a quote answers nothing (a sentence
    of a pasted document would count as the user's words): the buttons do."""
    op = op.model_copy(update={"columns": _dataset_columns(op, context)})
    if _asked_by_button(state, op.kind, state.dataset_revision, ",".join(sorted(op.columns))):  # the same columns only
        raise Refused("answer_with_the_buttons", BUTTON_ANSWER)
    provenance = _user(op.quote, context)
    known = structure_fact(state, op.kind, op.columns, state.dataset_revision, op.question_ref)
    # Repeated after another confirmation of the same kind, it is written again: the latest one can decide.
    latest = next((item for item in reversed(state.structure_facts) if item.kind == op.kind
                   and item.dataset_revision == state.dataset_revision), None)
    if known is not None and known.value == op.value and known is latest:
        return state, known.id
    before = state
    state, new_id = _new_id(state, "st")
    state = _append(state, "structure_facts", StructureFact(
        id=new_id, kind=op.kind, value=op.value, columns=op.columns, dataset_revision=state.dataset_revision,
        question_ref=op.question_ref, provenance=provenance))
    state = _close_request(state, confirmation_key(op.kind, op.columns, state.dataset_revision))
    if op.kind == "time_order":
        state = _no_longer_admitted(before, state, context)
    elif known is not None and known.value != op.value:
        state = _review(state, Change(kind="structure", ref=known.id), "data structure changed")
    return state, new_id


def _said_in(entry: CountEntry, quote: str, earlier: tuple[str, ...]) -> str | None:
    """Both numbers of a group stand in one text the user wrote: the quote of the act, else one of the user's earlier
    messages (counts given over several messages). The message found is kept as the provenance of the group."""
    for index, words in enumerate((quote, *earlier)):
        try:
            _in_words([entry.events, entry.total], words)
        except Refused:
            continue
        return None if index == 0 else words
    raise Refused("number_not_in_user_words",
                  f"{entry.events} out of {entry.total} are not both in one message the user wrote.")


def _groups(entries: tuple[CountEntry, ...], words: str, earlier: tuple[str, ...] = ()) -> tuple[CountGroup, ...]:
    sources = [_said_in(item, words, earlier) for item in entries]
    if not entries or any(item.events < 0 or item.total < 1 or item.events > item.total for item in entries):
        raise Refused("invalid_counts", "Events between 0 and the total, a positive total.")
    return tuple(CountGroup(label=item.label, events=item.events, total=item.total, said_in=source)
                 for item, source in zip(entries, sources))


def _declare_counts(state: ProjectState, op: DeclareCounts, context: CommitContext) -> tuple[ProjectState, str | None]:
    provenance = _user(op.quote, context)
    groups = _groups(op.groups, provenance.quote, context.earlier)
    state, new_id = _new_id(state, "cnt")
    return _append(state, "count_inputs", CountInput(id=new_id, event=op.event, event_kind=op.event_kind, unit=op.unit,
                                                     groups=groups, structure=op.structure,
                                                     provenance=provenance)), new_id


def _revise_counts(state: ProjectState, op: ReviseCounts, context: CommitContext) -> tuple[ProjectState, str | None]:
    item = _required(state.count_inputs, op.count_input_id, "count input")
    if op.structure is not None and _asked_by_button(state, "pairing", None, item.id):
        raise Refused("answer_with_the_buttons", BUTTON_ANSWER)
    provenance = _user(op.quote, context)
    groups = _groups(op.groups, provenance.quote, context.earlier) if op.groups is not None else item.groups
    revised = item.model_copy(update={"revision": item.revision + 1, "groups": groups, "provenance": provenance,
                                      "structure": op.structure or item.structure})
    state = _append(state, "count_inputs", revised)
    state = _close_request(state, confirmation_key("pairing", (item.id,), None))
    if groups != item.groups:
        state = _review(state, Change(kind="counts", ref=item.id), "counts changed")
    return state, None


def _register_external(state: ProjectState, op: RegisterExternalResult, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A result the user received elsewhere: evidence with its own limits, never an execution of this application."""
    provenance = _user(op.quote, context)
    _in_words([item.value for item in op.values if isinstance(item.value, float)], provenance.quote)
    state, new_id = _new_id(state, "ext")
    values = tuple(ExternalValue(name=item.name, value=item.value, unit=item.unit) for item in op.values)
    return _append(state, "external_results", ExternalResult(
        id=new_id, method=op.method, values=values, establishes_equivalence=op.establishes_equivalence,
        provenance=provenance)), new_id


def _ask_user(state: ProjectState, op: AskUser, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A confirmation on the structure is asked once; any other question never twice while it is open."""
    if op.structure_kind is not None:
        key = confirmation_key(op.structure_kind, op.columns, state.dataset_revision)
        if structure_fact(state, op.structure_kind, op.columns, state.dataset_revision) is not None:
            raise Refused("already_known", "The user already confirmed this in the same scope.")
        if any(item.request_key == key and item.status != "obsolete" for item in state.requests):
            raise Refused("already_asked", "A confirmation on the structure is asked only once.")
    else:
        key = "ask|" + "|".join(sorted({op.kind, *op.fields, *op.blocks_questions, *op.blocks_actions}))
        if any(item.request_key == key and item.status in ("open", "partially_answered") for item in state.requests):
            raise Refused("request_already_open", "The same request is already open.")
    state, new_id = _new_id(state, "ask")
    return _append(state, "requests", PendingRequest(
        id=new_id, kind=op.kind, reason=op.reason, fields=op.fields, request_key=key,
        blocks_questions=op.blocks_questions, blocks_actions=op.blocks_actions, valid_values=op.valid_values,
        turn=context.turn)), new_id


def _answer_request(state: ProjectState, op: AnswerRequest, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A partial answer keeps what is valid and leaves open only the rest; a refusal is recorded, not asked again."""
    request = _required(state.requests, op.request_id, "request")
    words = _said(op.quote, context)
    _in_words([value for value in op.values.values() if isinstance(value, (int, float)) and not isinstance(value, bool)],
              words)
    left = tuple(item for item in request.fields if item not in op.answered_fields)
    status = "cancelled" if op.cancelled else "partially_answered" if left else "answered"
    update = {"fields": left, "status": status, "valid_values": {**request.valid_values, **op.values}}
    return _replace(state, "requests", request.model_copy(update=update)), None


def _succeeded(state: ProjectState, run_ref: str) -> AnalysisRun:
    run = _required(state.runs, run_ref, "run")
    if run.status != "succeeded" or run.native is None:
        raise Refused("run_not_succeeded", "Only a succeeded run supports a statement.")
    if _digest(run.native) != run.digest:
        raise Refused("native_value_altered", "The stored result does not match what the tool returned.")
    return run


def _stale_dependency(state: ProjectState, dependency: Dependency) -> bool:
    if dependency.component == "values":
        return dependency.revision != str(state.dataset_revision)
    if dependency.component == "specification":
        item = find(state.requirements, dependency.ref)
        return item is None or str(item.revision) != dependency.revision
    if dependency.component == "definition":
        item = find(state.ctqs, dependency.ref)
        return item is None or str(item.definition_revision) != dependency.revision
    if dependency.component == "counts":
        item = find(state.count_inputs, dependency.ref)
        return item is None or str(item.revision) != dependency.revision
    return False


def _link_result(state: ProjectState, op: LinkResult, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A result stays usable where it still applies: as current only if nothing it rests on changed."""
    run = _succeeded(state, op.run_ref)
    _required(state.questions, op.question_ref, "question")
    if op.state == "current":
        _not_held(state, context)
    if op.state == "current" and any(_stale_dependency(state, item) for item in run.depends_on):
        raise Refused("stale_reference", "This result rests on inputs that changed: it can be historical, not current.")
    use = ResultUse(run_ref=run.id, question_ref=op.question_ref, state=op.state, reason=op.reason)
    kept = tuple(item for item in state.uses if (item.run_ref, item.question_ref) != (run.id, op.question_ref))
    return state.model_copy(update={"uses": (*kept, use)}), None


def _fields_of(run: AnalysisRun, path: str) -> str:
    """The refusal names the fields that exist, so that the next attempt can use one of them."""
    metrics = ", ".join(f"metrics.{name}" for name in list(run.native.metrics)[:30])
    tables = "; ".join(f"tables.{name}.<row>.<{'|'.join(map(str, rows[0]))}>" if rows else f"tables.{name} (empty)"
                       for name, rows in list(run.native.tables.items())[:8])
    return (f"{path} is not in the result of {run.id}. Fields of {run.id}: {metrics or 'no metrics'}"
            + (f"; {tables}" if tables else ""))[:900]


def _read_native(run: AnalysisRun, path: str) -> Any:
    head, _, rest = path.partition(".")
    if head == "metrics" and rest in run.native.metrics:
        value = run.native.metrics[rest]
    elif head == "tables":
        parts = rest.split(".", 2)
        rows = run.native.tables.get(parts[0], []) if len(parts) == 3 else []
        index = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else len(rows)
        if index >= len(rows) or parts[2] not in rows[index]:
            raise Refused("field_not_in_result", _fields_of(run, path))
        value = rows[index][parts[2]]
    else:
        raise Refused("field_not_in_result", _fields_of(run, path))
    if value is None:
        raise Refused("null_value", f"{path} is not available: a null is not reconstructed.")
    return value


def _read_user(state: ProjectState, ref: str, path: str) -> tuple[Any, Dependency | None]:
    for items, component in ((state.requirements, "specification"), (state.count_inputs, "counts"),
                             (state.external_results, None)):
        found = find(items, ref)
        if found is None:
            continue
        value: Any = found.model_dump(mode="json")
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) and part.isdigit() and int(part) < len(value) \
                else value.get(part) if isinstance(value, dict) else None
        if value is None:
            raise Refused("null_value", f"{path} is not available.")
        revision = str(getattr(found, "revision", 1))
        return value, Dependency(component=component, ref=ref, revision=revision) if component else None
    raise Refused("unknown_reference", f"Unknown declared value: {ref}.")


def _is_descriptor(path: str) -> bool:
    head, _, rest = path.partition(".")
    return (head == "metrics" and rest in DESCRIPTOR_METRICS) or (head == "tables" and rest.split(".")[0] in DESCRIPTOR_TABLES)


def _check_use(state: ProjectState, run: AnalysisRun, question_ref: str) -> bool:
    """True when the result stands only as historical: the claim then carries that limit."""
    use = use_of(state, run.id, question_ref)
    if use is None:
        raise Refused("result_not_linked", "This result is not linked to the question.")
    if use.state == "needs_review":
        raise Refused("result_under_review", "This use of the result is under review.")
    return use.state == "historical_only"


def _check_assertion(op: AddClaim, runs: list[AnalysisRun], externals: list[ExternalResult]) -> None:
    decisions = {rejects_null(run.capability_id, run.native.metrics) for run in runs}
    if op.assertion in EQUIVALENCE_ASSERTIONS:
        if not runs and any(item.establishes_equivalence for item in externals):
            return
        code = "not_rejected_is_not_equivalence" if False in decisions else "no_equivalence_method"
        raise Refused(code, "Not rejecting a null hypothesis shows neither equivalence nor absence of effect, and this "
                            "application has no equivalence test.")
    if (op.assertion == "difference_detected" and False in decisions) or (op.assertion == "not_rejected" and True in decisions):
        raise Refused("contradicts_native_decision", "The assertion contradicts the decision of the test.")
    if op.claim_type == "population_inference" and op.assertion == "none" and decisions - {None}:
        raise Refused("assertion_required", "A claim on a test states whether it rejected the null hypothesis.")


def _check_signal(op: AddClaim, runs: list[AnalysisRun], numbers: list[ClaimNumber]) -> None:
    for run in runs:
        fields = {f"metrics.{name}" for name in SIGNAL_FIELDS[run.capability_id]}
        if not any(item.ref == run.id and item.path in fields and item.value > 0 for item in numbers):
            raise Refused("no_signal_in_result", "A signal is a violation of an implemented rule found by the tool.")
        if not op.rules or not set(op.rules) <= IMPLEMENTED_RULES[run.capability_id]:
            raise Refused("rule_not_implemented", "Only the rules the tool really ran can be named.")


def _check_optimization(op: AddClaim, run: AnalysisRun, numbers: list[ClaimNumber]) -> None:
    for item in numbers:
        if item.ref != run.id:
            continue
        observed = item.path in OBSERVED_FIELDS
        predicted = item.path.startswith(PREDICTED_FIELDS)
        if (op.claim_type == "data_description" and not observed) or (op.claim_type == "model_fit" and not predicted):
            raise Refused("observed_and_predicted_are_different", "Best observed and best predicted stay separate.")


def _check_causal(state: ProjectState, op: AddClaim, runs: list[AnalysisRun], externals: list[ExternalResult]) -> None:
    """Presence and compatibility of the supports: the judgement that they suffice stays contextual and reviewable."""
    roles = {MANIFEST[run.capability_id].role for run in runs}
    if not externals and not roles - {"priority", "descriptive", "chart"}:
        raise Refused("causal_from_ranking", "A ranking or a description gives no causal support.")
    if op.hypothesis_ref is None or find(state.hypotheses, op.hypothesis_ref) is None:
        raise Refused("causal_needs_hypothesis", "Causal support refers to a hypothesis.")
    execution = find(state.experiment_executions, op.design_ref)
    plan = find(state.verification_plans, op.design_ref)
    if execution is None and (plan is None or plan.status not in ("reported_executed", "evaluated")):
        raise Refused("causal_needs_effective_design", "Causal support needs a design carried out, not only a result.")
    if execution is not None and not any(item.component == "design" and item.ref == execution.id
                                         for run in runs for item in run.depends_on):
        raise Refused("causal_needs_effective_design", "The result does not come from that execution.")
    if not op.alternatives:
        raise Refused("causal_needs_alternatives", "The alternative explanations have to be assessed.")


def _check_effect(state: ProjectState, op: AddClaim, runs: list[AnalysisRun], externals: list[ExternalResult]) -> None:
    intervention = find(state.interventions, op.intervention_ref)
    if intervention is None or intervention.status not in ("reported_implemented", "verified_in_scope"):
        raise Refused("effect_needs_implementation", "An effect needs an intervention reported as implemented.")
    if not (runs or externals) or not op.alternatives:
        raise Refused("effect_needs_comparison", "An effect needs a comparison and the conditions assessed.")


def _read_numbers(state: ProjectState, op: AddClaim) -> tuple[list[ClaimNumber], list[Dependency]]:
    numbers, extra = [], []
    for item in op.numbers:
        if item.source == "native":
            numbers.append(ClaimNumber(source="native", ref=item.ref, path=item.path,
                                       value=_read_native(_succeeded(state, item.ref), item.path)))
        else:
            value, dependency = _read_user(state, item.ref, item.path)
            numbers.append(ClaimNumber(source="user", ref=item.ref, path=item.path, value=value))
            extra += [dependency] if dependency else []
    return numbers, extra


TABLE_FIELD = re.compile(r"^(?:aggregate_tables_preview|tables)\.([^.\[\]]+)(?:\[(\d+)\]|\.([^.\[\]]+))\.([^.\[\]]+)$")


def _canonical(path: str, run: AnalysisRun | None = None) -> str:
    """The names and forms the model sees in the outcome of a calculation, read as the same field: «key_metrics.<name>»
    is «metrics.<name>»; «aggregate_tables_preview.<table>[i].<column>» and «tables.<table>[i].<column>» are
    «tables.<table>.i.<column>»; a row named by one of its values («tables.coefficients.age.coefficient») is that row,
    only when exactly one row holds the value. Anything else stays as written and is refused as before."""
    if path.startswith("key_metrics."):
        return "metrics." + path[len("key_metrics."):]
    match = TABLE_FIELD.match(path)
    if match is None:
        return path
    table, index, row, column = match.groups()
    if index is None and row.isdigit():
        index = row
    if index is None:
        rows = run.native.tables.get(table, []) if run is not None and run.native is not None else []
        found = [number for number, item in enumerate(rows) if any(str(value) == row for value in item.values())]
        if len(found) != 1:
            return path
        index = str(found[0])
    return f"tables.{table}.{index}.{column}"


def _linked_now(state: ProjectState, run: AnalysisRun, question_ref: str, context: CommitContext) -> ProjectState:
    """A claim that names a result computed in this turn, and a question, links them when nothing contradicts it: the
    result serves no other question (a result asked for a question is linked to it when it is recorded) and nothing it
    rests on changed. Otherwise the claim is refused as before (result not linked)."""
    if use_of(state, run.id, question_ref) is not None or context.turn <= 0 or run.turn != context.turn:
        return state
    if any(use.run_ref == run.id for use in state.uses):
        return state
    if any(_stale_dependency(state, item) for item in run.depends_on):
        return state
    return _append(state, "uses", ResultUse(run_ref=run.id, question_ref=question_ref, state="current",
                                            reason="linked by a claim of the same turn"))


def _add_claim(state: ProjectState, op: AddClaim, context: CommitContext) -> tuple[ProjectState, str | None]:
    op = op.model_copy(update={"numbers": tuple(
        item.model_copy(update={"path": _canonical(item.path, find(state.runs, item.ref) if item.source == "native"
                                                   else None)}) for item in op.numbers)})
    statement = op.statement
    for name in sorted(context.columns, key=len, reverse=True):
        statement = statement.replace(name, " ")  # «KPIs_met >80%» names a column, it is not a number of the claim
    if any(True for _ in written_numbers(statement)):
        raise Refused("number_in_text", "A claim names fields: Python reads the values.")
    _required(state.questions, op.question_ref, "question")
    numbers, extra = _read_numbers(state, op)
    run_refs = tuple(dict.fromkeys([*op.run_refs, *(item.ref for item in numbers if item.source == "native")]))
    runs = [_succeeded(state, ref) for ref in run_refs]
    externals = [_required(state.external_results, ref, "external result") for ref in op.external_refs]
    if not runs and not externals and not numbers:
        raise Refused("no_source", "No calculation is declared without a result, a received result or a user value.")
    for run in runs:
        state = _linked_now(state, run, op.question_ref, context)
    historical = [_check_use(state, run, op.question_ref) for run in runs]
    _not_held(state, context)
    if _guided_model(state, context) and op.hypothesis_ref is not None and op.claim_type in PREDICTION_CLAIMS:
        if any(historical):
            raise Refused("historical_result", "A historical result stays consultable; it verifies no current prediction.")
        _attributed(state, op.hypothesis_ref, run_refs, context)
    special = op.claim_type in ("causal_support_in_scope", "intervention_effect_in_scope", "operational_readiness")
    if not special and any(op.claim_type not in run.conclusion_ceiling for run in runs):
        raise Refused("above_conclusion_ceiling", f"{op.claim_type} is above what these results allow.")
    if op.claim_type not in ("data_description", "diagnostic_description") and any(
            _is_descriptor(item.path) for item in numbers if item.source == "native"):
        raise Refused("descriptor_is_not_a_test", "What a chart draws is a description, not a test or a signal.")
    _check_assertion(op, runs, externals)
    if op.claim_type == "statistical_signal":
        _check_signal(op, runs, numbers)
    if op.claim_type in ("population_inference", "model_fit") and any(
            run.native.metrics.get("inference_available") is False for run in runs):
        raise Refused("no_inference_available", "A saturated model fits by construction: its effects only describe.")
    for run in runs:
        if run.capability_id == "doe_response_optimization":
            _check_optimization(op, run, numbers)
    if op.claim_type == "causal_support_in_scope":
        _check_causal(state, op, runs, externals)
    elif op.claim_type == "intervention_effect_in_scope":
        _check_effect(state, op, runs, externals)
    elif op.claim_type == "operational_readiness":
        plan = find(state.control_plans, op.control_plan_ref)
        if plan is None or plan.status != "reported_operational":
            raise Refused("readiness_needs_operational_plan", "Readiness needs a plan reported as operational.")
    limits = (*op.limits, *(("Historical result: it applies to the earlier inputs.",) if any(historical) else ()))
    dependencies = tuple(dict.fromkeys([*(item for run in runs for item in run.depends_on), *extra]))
    state, new_id = _new_id(state, "c")
    nature = "proposal" if special else "observation"
    return _append(state, "claims", EvidenceClaim(
        id=new_id, claim_type=op.claim_type, assertion=op.assertion, statement=op.statement, numbers=tuple(numbers),
        run_refs=run_refs, external_refs=op.external_refs, question_ref=op.question_ref, hypothesis_ref=op.hypothesis_ref,
        design_ref=op.design_ref, intervention_ref=op.intervention_ref, control_plan_ref=op.control_plan_ref,
        alternatives=op.alternatives, limits=limits, rules=op.rules, depends_on=dependencies,
        provenance=_model(context, nature))), new_id


def _add_intervention(state: ProjectState, op: AddIntervention, context: CommitContext) -> tuple[ProjectState, str | None]:
    state, new_id = _new_id(state, "i")
    return _append(state, "interventions", Intervention(
        id=new_id, ctq_ref=op.ctq_ref, mechanism=op.mechanism, alternatives=op.alternatives, constraints=op.constraints,
        provenance=_model(context))), new_id


def _set_intervention(state: ProjectState, op: SetInterventionStatus, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Plan, reported implementation and verification are separate states: an artefact proves no real action."""
    item = _required(state.interventions, op.intervention_id, "intervention")
    update: dict[str, Any] = {"status": op.status}
    if op.status == "planned" and item.status != "proposed":
        raise Refused("transition_not_allowed", f"{item.status} -> planned")
    if op.status == "reported_implemented":
        if item.status not in ("proposed", "planned"):
            raise Refused("transition_not_allowed", f"{item.status} -> reported_implemented")
        _said(op.quote, context)
    if op.status == "verified_in_scope":
        claims = _active_claims(state, op.claim_refs)
        if item.status != "reported_implemented":
            raise Refused("transition_not_allowed", "Only what was reported as implemented can be verified.")
        if not any(claim.claim_type == "intervention_effect_in_scope" and claim.intervention_ref == item.id
                   for claim in claims):
            raise Refused("verification_needs_effect_claim", "Verification needs an effect claim on this intervention.")
        update["claim_refs"] = op.claim_refs
    if op.status == "rejected":
        if op.reason is None:
            raise Refused("reason_required", "A rejection keeps its reason.")
        update["reason"] = op.reason
    if op.status == "needs_review":
        raise Refused("transition_not_allowed", "Only a review sends an intervention to review.")
    return _replace(state, "interventions", item.model_copy(update=update)), None


def _add_benefit(state: ProjectState, op: AddBenefit, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Realized, estimated and potential stay apart; a value is the user's, never computed from a saving of time."""
    item = _required(state.interventions, op.intervention_id, "intervention")
    if op.kind == "realized" and item.status != "verified_in_scope":
        raise Refused("benefit_not_realized", "A benefit is realized only on a verified intervention.")
    provenance = _model(context, "estimate")
    if op.value is not None:
        provenance = _user(op.quote, context, "estimate")
        _in_words([op.value], provenance.quote)
    benefit = Benefit(kind=op.kind, description=op.description, value=op.value, unit=op.unit, provenance=provenance)
    return _replace(state, "interventions", item.model_copy(update={"benefits": (*item.benefits, benefit)})), None


def _record_execution(state: ProjectState, op: RecordExecution, context: CommitContext) -> tuple[ProjectState, str | None]:
    """What was really carried out, in the user's words: runs, responses, deviations. A plan does not prove it."""
    provenance = _user(op.quote, context, "reported_execution")
    _in_words([op.runs_reported, op.replicates_effective], provenance.quote)
    if op.plan_ref is not None:
        _required(state.experiment_plans, op.plan_ref, "experiment plan")
    state, new_id = _new_id(state, "ex")
    return _append(state, "experiment_executions", ExperimentExecution(
        id=new_id, plan_ref=op.plan_ref, dataset_revision=state.dataset_revision, response_col=op.response_col,
        factor_cols=op.factor_cols, runs_reported=op.runs_reported, replicates_effective=op.replicates_effective,
        deviations=op.deviations, provenance=provenance)), new_id


def _add_control_plan(state: ProjectState, op: AddControlPlan, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Specification and control limits have separate fields, and neither accepts the other."""
    if op.specification_ref is not None:
        requirement = _required(state.requirements, op.specification_ref, "requirement")
        if requirement.kind != "specification":
            raise Refused("not_a_specification", "A target or a reference is not a specification.")
    if op.limits_run_ref is not None and MANIFEST[_succeeded(state, op.limits_run_ref).capability_id].role != "signal":
        raise Refused("not_control_limits", "Control limits come from a control chart.")
    state, new_id = _new_id(state, "cp")
    return _append(state, "control_plans", ControlPlan(
        id=new_id, items=op.items, specification_ref=op.specification_ref, limits_run_ref=op.limits_run_ref,
        provenance=_model(context))), new_id


def _set_control_plan(state: ProjectState, op: SetControlPlanStatus, context: CommitContext) -> tuple[ProjectState, str | None]:
    plan = _required(state.control_plans, op.plan_id, "control plan")
    update: dict[str, Any] = {"status": op.status}
    if op.status == "specified":
        missing = sorted({name for item in plan.items for name in CONTROL_FIELDS if getattr(item, name) is None})
        if missing or not plan.items:
            raise Refused("control_plan_incomplete", "Missing: " + ", ".join(missing or ["items"]))
    elif op.status == "reported_operational":
        if plan.status != "specified":
            raise Refused("transition_not_allowed", f"{plan.status} -> reported_operational")
        update["transfer_quote"] = _said(op.quote, context)
        for item in plan.items:
            if item.channel == "unavailable":
                raise Refused("channel_unavailable", f"{item.indicator}: no channel can run this control.")
            if item.channel == "local_batch" and item.continuous:
                raise Refused("local_batch_is_not_monitoring", "A batch analysis is not continuous monitoring.")
            if item.channel in ("manual_external", "integrated_external") and not item.references:
                raise Refused("external_channel_needs_references", "An external control needs real references.")
    elif op.status == "needs_review":
        raise Refused("transition_not_allowed", "Only a review sends a plan to review.")
    return _replace(state, "control_plans", plan.model_copy(update=update)), None


def _report_change(state: ProjectState, op: ReportChange, context: CommitContext) -> tuple[ProjectState, str | None]:
    _said(op.quote, context)
    return _review(state, Change(kind=op.kind, ref=op.ref), f"{op.kind} change reported by the user"), None


HANDLERS: dict[type, Callable[[ProjectState, Any, CommitContext], tuple[ProjectState, str | None]]] = {
    SetProblem: _set_problem, SetPhase: _set_phase, AddQuestion: _add_question, UpdateQuestion: _update_question,
    AddHypothesis: _add_hypothesis, AssessHypothesis: _assess_hypothesis, AddVerificationPlan: _add_verification_plan,
    SetVerificationStatus: _set_verification, DeclareCTQ: _declare_ctq, ReviseCTQ: _revise_ctq,
    DeclareRequirement: _declare_requirement, ReviseRequirement: _revise_requirement, AddBaseline: _add_baseline,
    AttachBaselineRun: _attach_baseline_run, AssessVariability: _assess_variability,
    RecordProcessChange: _record_process_change, ConfirmStructure: _confirm_structure, DeclareCounts: _declare_counts,
    ReviseCounts: _revise_counts, RegisterExternalResult: _register_external, AskUser: _ask_user,
    AnswerRequest: _answer_request, AddClaim: _add_claim, LinkResult: _link_result, AddIntervention: _add_intervention,
    SetInterventionStatus: _set_intervention, AddBenefit: _add_benefit, RecordExecution: _record_execution,
    AddControlPlan: _add_control_plan, SetControlPlanStatus: _set_control_plan, ReportChange: _report_change,
}


def _closed(state: ProjectState, context: CommitContext, reason: str) -> ProjectState:
    revision = state.revision + 1
    entry = CommitEntry(revision=revision, author=context.author, reason=context.reason or reason, turn=context.turn)
    return state.model_copy(update={"revision": revision, "log": (*state.log, entry)})


OPERATION_NAMES = frozenset(model.model_fields["op"].annotation.__args__[0] for model in HANDLERS)
# Fields that hold the id of another item: a label given in the same patch can stand in their place.
REFERENCE_FIELDS = frozenset({
    "parent_ref", "question_id", "claim_refs", "question_ref", "hypothesis_id", "hypothesis_ref", "plan_id", "ctq_id",
    "ctq_ref", "requirement_id", "baseline_id", "run_ref", "count_input_id", "blocks_questions", "request_id",
    "run_refs", "external_refs", "design_ref", "intervention_ref", "control_plan_ref", "intervention_id", "plan_ref",
    "specification_ref", "limits_run_ref"})


def _named_form(item: Any, names: frozenset[str] = OPERATION_NAMES) -> Any:
    """{"add_question": {...}} is read as {"op": "add_question", ...}: the same operation written another way."""
    if isinstance(item, dict) and "op" not in item and len(item) == 1:
        name, body = next(iter(item.items()))
        if name in names and isinstance(body, dict) and "op" not in body:
            return {"op": name, **body}
    return item


def _ids(state: ProjectState) -> set[str]:
    found: set[str] = set()
    for name in type(state).model_fields:
        value = getattr(state, name)
        if isinstance(value, tuple):
            found |= {item.id for item in value if isinstance(getattr(item, "id", None), str)}
    return found


def _with_labels(operation: Any, known: dict[str, str]) -> Any:
    """The labels of items created earlier in the same patch replaced by their ids, in the reference fields only."""
    data = operation.model_dump()
    for name in REFERENCE_FIELDS & set(data):
        value = data[name]
        if isinstance(value, str):
            data[name] = known.get(value, value)
        elif isinstance(value, (list, tuple)):
            data[name] = [known.get(item, item) if isinstance(item, str) else item for item in value]
    if isinstance(data.get("numbers"), (list, tuple)):
        data["numbers"] = [{**item, "ref": known.get(item.get("ref"), item.get("ref"))} for item in data["numbers"]]
    return type(operation).model_validate(data)


# ------------------------------------------------------------------ guided path (step 1: inert, see GUIDED_DMAIC_PLAN)
# The operations below are refused by `commit` while `GUIDED_OPERATIONS_ENABLED` is false, whoever calls it, and they are
# not in `Operation`, the union the description of `update_project` is generated from.
GUIDED_OPERATIONS_ENABLED = False


class RecordDeclaration(Record):
    op: Literal["record_declaration"]
    kind: DeclarationKind
    subject: Text
    value: Text
    quote: Quote


class RecordTarget(Record):
    op: Literal["record_target"]
    target: float
    basis: TargetBasis
    unit: Text
    ctq_ref: str
    quote: Quote


class RecordDefineFact(Record):
    op: Literal["record_define_fact"]
    field: DefineField
    direction: ImprovementDirection | None = None
    quote: Quote
    ctq_ref: str | None = None


class SelectQuestion(Record):
    op: Literal["select_question"]
    question_ref: str | None = None
    parent_ref: str | None = None
    text: Text
    question_types: tuple[QuestionType, ...] = Field(min_length=1)
    response: str | None = None
    unit_or_event: Text | None = None
    population: Text | None = None
    ctq_ref: str | None = None
    references: tuple[str, ...] = ()
    motivation: Text | None = None
    original_request: Quote | None = None
    quote: Quote | None = None
    groups: tuple[Text, ...] = ()
    direction: Literal["a_greater", "a_less", "different", "positive", "negative"] | None = None


class RegisterSource(Record):
    op: Literal["register_source"]
    ref: Text
    revision: Text
    role: SourceRole
    ctq_ref: str | None = None
    parent_ref: str | None = None
    design_ref: str | None = None
    quote: Quote | None = None


class RememberChoice(Record):
    op: Literal["remember_choice"]
    requirement: Text
    subject: Text
    revisions: tuple[str, ...] = ()
    outcome: MemoryOutcome
    reason: Text | None = None
    quote: Quote | None = None


class GuideControl(Record):
    op: Literal["guide_control"]
    action: Literal["start", "stop", "resume"]
    quote: Quote | None = None


class SetPrimary(Record):
    op: Literal["set_primary"]
    question_ref: str | None = None
    ctq_ref: str | None = None
    quote: Quote | None = None


class SetObstacle(Record):
    op: Literal["set_obstacle"]
    kind: ObstacleKind | None = None
    requirement: Text | None = None
    reason: Text | None = None
    clear: bool = False


class MarkReview(Record):
    op: Literal["mark_review"]
    which: Literal["due", "shown"]
    signature: Text | None = None


def _quoted(quote: str | None, context: CommitContext, recent: bool) -> tuple[str, str, str]:
    """The user's words, the id of the message that holds them and its text: the current message, or one of the
    user's recent messages the conversation still shows when the kind of fact allows it."""
    words = quoted_request(quote, context.message)
    if words is not None:
        return words, context.message_id or message_ref(context.message), context.message
    if not recent:
        raise Refused("quote_not_in_message", "The user's words were not found in the current message.")
    for item in context.recent:
        words = quoted_request(quote, item.text)
        if words is not None:
            return words, item.id, item.text
    raise Refused("quote_not_in_user_messages", "The user's words were not found in the current message or in the "
                                                "user's recent messages.")


def _attested(quote: str | None, context: CommitContext, nature: str = "observation",
              recent: bool = False) -> tuple[Provenance, str]:
    words, ref, text = _quoted(quote, context, recent)
    return Provenance(origin="user_statement", nature=nature, quote=words, turn=context.turn, message_id=ref), text


DECLARATION_NATURE = {"hypothesis": "hypothesis", "decision": "decision"}


def _record_declaration(state: ProjectState, op: RecordDeclaration, context: CommitContext,
                        ctq_ref: str | None = None) -> tuple[ProjectState, str | None]:
    """What the user stated, with the words and the message that hold it. The same statement again changes nothing; a
    different value on the same subject is a new version and the earlier one is kept, marked as superseded."""
    if context.guided and (op.kind, op.subject) == ("problem", "effect"):
        return _set_problem(state, SetProblem(op="set_problem", effect=op.value, quote=op.quote,
                            recipient=state.problem.recipient if state.problem else None), context)
    provenance, _ = _attested(op.quote, context, DECLARATION_NATURE.get(op.kind, "observation"),
                                 recent=op.kind in RECENT_DECLARATIONS)
    _check_fact_numbers((op.value,), provenance.quote)
    current = next((item for item in reversed(state.declarations) if item.kind == op.kind
                    and item.subject == op.subject and item.ctq_ref == ctq_ref and not item.superseded), None)
    bindings = {}
    if (op.kind, op.subject) == ("decision", "exploration"):
        from src.agent.dmaic_flow.guide import primary_question
        question = primary_question(state)
        bindings = {"question_ref": question.id if question else None,
                    "question_version": question.version if question else None, "source_revision": state.dataset_revision}
    if current is not None and current.value == op.value and all(
            getattr(current, name) == value for name, value in bindings.items()):
        return state, current.id
    if current is not None and (op.kind, op.subject) == ("problem", "scope"):
        from src.agent.dmaic_flow.guide import primary_question
        from src.agent.dmaic_flow.state import primary_ctq
        measure = primary_ctq(state)
        question = primary_question(state)
        review = _question_review(state, question.id) if question else ReviewPlan()
        baselines = tuple(b.id for b in state.baselines if measure and b.ctq_ref == measure.id)
        state = _apply_review(state, review.model_copy(update={"baselines": baselines}), "population changed")
    state, new_id = _new_id(state, "d")
    if current is not None:
        state = _replace(state, "declarations", current.model_copy(update={"superseded": True}))
    return _append(state, "declarations", Declaration(
        id=new_id, kind=op.kind, subject=op.subject, value=op.value, version=current.version + 1 if current else 1,
        replaces=current.id if current else None, provenance=provenance, ctq_ref=ctq_ref, **bindings)), new_id


def _record_define_fact(state: ProjectState, op: RecordDefineFact, context: CommitContext) -> tuple[ProjectState, str | None]:
    if op.direction is not None and op.field != "improvement_direction":
        raise Refused("unexpected_direction", "A direction belongs to the improvement objective.")
    if op.ctq_ref:
        _required(state.ctqs, op.ctq_ref, "CTQ")
        if op.field != "improvement_direction":
            raise Refused("unexpected_reference", "Only the improvement direction takes a measure reference.")
    if op.field == "observed_effect":
        return _set_problem(state, SetProblem(op="set_problem", effect=op.quote, quote=op.quote,
                            recipient=state.problem.recipient if state.problem else None), context)
    kind, subject = {"affected_population": ("problem", "scope"), "improvement_direction": ("requirement", "objective"),
                     "context_note": ("problem", "context")}[op.field]
    # A named benchmark remains part of the meaning even when both statements point toward a reference.
    value = op.direction if op.direction in ("increase", "decrease", "maintain") else op.quote
    return _record_declaration(state, RecordDeclaration(op="record_declaration", kind=kind, subject=subject,
                               value=value, quote=op.quote), context, op.ctq_ref)


def _comparison(groups: tuple[str, ...] | list[str], direction: str | None) -> tuple | None:
    """The comparison a question or a plan speaks of, written one way only: (B, A, B greater) is (A, B, A less)."""
    if direction is None:
        return None
    groups = tuple(str(item) for item in groups)
    if direction in ("a_greater", "a_less") and len(groups) == 2 and groups != tuple(sorted(groups)):
        return tuple(sorted(groups)), "a_less" if direction == "a_greater" else "a_greater"
    return groups, direction


DIRECTED = frozenset({"a_greater", "a_less", "positive", "negative"})


def _opposed(first: tuple | None, second: tuple | None) -> bool:
    """Two directed comparisons of the same groups that disagree."""
    return (first is not None and second is not None and first[1] in DIRECTED and second[1] in DIRECTED
            and first != second)


def _meaning(item: Any) -> tuple:
    return (*(getattr(item, name) for name in QUESTION_MEANING), _comparison(item.groups, item.direction))


def _plan_comparison(state: ProjectState, question: Question) -> tuple | None:
    """The comparison the current plans of a question verify, when they state one."""
    found = [_comparison(item.groups, item.direction) for item in state.verification_plans
             if item.question_ref == question.id and item.question_version == question.version
             and item.status not in ("cancelled", "needs_review")]
    found = [item for item in found if item is not None]
    return found[-1] if found else None


def _question_review(state: ProjectState, question_id: str) -> ReviewPlan:
    """A question whose meaning changed: its current uses and its active claims go to review, nothing else."""
    claims = {item.id for item in state.claims if item.question_ref == question_id and item.status == "active"}
    return ReviewPlan(
        uses=tuple((use.run_ref, use.question_ref) for use in state.uses
                   if use.question_ref == question_id and use.state == "current"),
        claims=tuple(sorted(claims)),
        hypotheses=tuple(item.id for item in state.hypotheses
                         if claims & {*item.on_prediction.claim_refs, *item.on_mechanism.claim_refs}),
        questions=tuple(item.id for item in state.questions
                        if item.id == question_id and item.status == "resolved_in_scope"))


def _select_question(state: ProjectState, op: SelectQuestion, context: CommitContext) -> tuple[ProjectState, str | None]:
    """The question of the analysis: same id while its meaning stays, a new version when the response, the population,
    the unit or event, the kinds of comparison or the CTQ change it. The user's objective changes only in their words."""
    if op.ctq_ref is not None:
        _required(state.ctqs, op.ctq_ref, "CTQ")
    unknown = sorted(set(op.references) - _ids(state))
    if unknown:
        raise Refused("unknown_reference", "Unknown references: " + ", ".join(unknown))
    scope = declared(state, "problem", "scope")
    known = find(state.questions, op.question_ref) if op.question_ref is not None else None
    # a comparison not written again is the one already recorded: its direction changes only when it is stated
    groups, direction = ((op.groups, op.direction) if op.groups or op.direction is not None else
                         (known.groups, known.direction) if known is not None else ((), None))
    fields = {"question_types": op.question_types, "response": op.response, "unit_or_event": op.unit_or_event,
              "population_ref": scope.id if scope else None,
              "population": op.population, "ctq_ref": op.ctq_ref, "references": op.references,
              "motivation": op.motivation, "groups": tuple(groups), "direction": direction}
    meaning = (*(fields[name] for name in QUESTION_MEANING), _comparison(groups, direction))
    if op.question_ref is None:
        if op.parent_ref is None and op.original_request is None:
            raise Refused("analytical_question_needs_parent", "An analytical question derives from a request.")
        if op.parent_ref is not None:
            _required(state.questions, op.parent_ref, "question")
        same = next((item for item in state.questions if item.kind == "analytical" and item.parent_ref == op.parent_ref
                     and item.text == op.text and _meaning(item) == meaning), None)
        if same is not None:
            question = same
        else:
            original = _quoted(op.original_request, context, True)[0] if op.original_request is not None else None
            state, new_id = _new_id(state, "q")
            return _append(state, "questions", Question(
                id=new_id, kind="analytical", text=op.text, original_request=original, parent_ref=op.parent_ref,
                provenance=_model(context), **fields)), new_id
    else:
        question = _required(state.questions, op.question_ref, "question")
    same_scope = not scope or scope.version == 1 or question.population_ref == scope.id
    if meaning == _meaning(question) and same_scope:
        return state, question.id
    comparison = meaning[-1]
    if (meaning[:-1] == _meaning(question)[:-1] and same_scope and _comparison(question.groups, question.direction) is None
            and not _opposed(comparison, _plan_comparison(state, question))):
        # the comparison the question already asked, now written: the same meaning, the same version
        return _replace(state, "questions", question.model_copy(update={"groups": tuple(groups),
                                                                          "direction": direction})), question.id
    if not question.question_types:  # first characterisation: what the question already asked, now typed
        return _replace(state, "questions", question.model_copy(update=fields)), question.id
    if question.kind == "practical":
        if op.quote is None or quoted_request(op.quote, context.message) is None:
            raise Refused("objective_change_needs_user_words",
                          "The objective the user stated changes only with the user's words in the current message.")
        provenance = _attested(op.quote, context)[0]
    else:
        provenance = _model(context)
    changed = question.model_copy(update={**fields, "text": op.text, "version": question.version + 1,
                                          "provenance": provenance})
    state = _replace(state.model_copy(update={"question_versions": (*state.question_versions, question)}),
                     "questions", changed)
    return _apply_review(state, _question_review(state, question.id), "question changed"), question.id


def _register_source(state: ProjectState, op: RegisterSource, context: CommitContext) -> tuple[ProjectState, str | None]:
    """A source with its revision and its role. A new revision is a new source: a name or a file never proves that two
    sources are the same. The model writes a role only with the user's words saying what the file is for."""
    if context.author == "model":
        provenance = _attested(op.quote, context)[0]
    else:
        origin = "dataset_metadata" if context.author == "program" else "user_statement"
        provenance = Provenance(origin=origin, nature="observation", turn=context.turn)
    if op.ctq_ref is not None:
        _required(state.ctqs, op.ctq_ref, "CTQ")
    if op.parent_ref is not None:
        _required(state.sources, op.parent_ref, "source")
    if op.design_ref is not None and not any(find(items, op.design_ref) for items in (
            state.experiment_plans, state.experiment_executions, state.verification_plans)):
        raise Refused("unknown_reference", f"Unknown design: {op.design_ref}.")
    identity = (op.ref, op.revision, op.role, op.ctq_ref, op.parent_ref, op.design_ref)
    known = next((item for item in state.sources if (item.ref, item.revision, item.role, item.ctq_ref, item.parent_ref,
                                                      item.design_ref) == identity), None)
    if known is not None:
        return state, known.id
    state, new_id = _new_id(state, "src")
    return _append(state, "sources", DataSource(
        id=new_id, ref=op.ref, revision=op.revision, role=op.role, ctq_ref=op.ctq_ref, parent_ref=op.parent_ref,
        design_ref=op.design_ref, provenance=provenance)), new_id


def _remember_choice(state: ProjectState, op: RememberChoice, context: CommitContext) -> tuple[ProjectState, str | None]:
    """What was asked or proposed, keyed by requirement, object and revisions (never by its wording): the application
    records what it showed; the model records only a refusal, in the user's current words."""
    if context.author == "model":
        if op.outcome != "refused":
            raise Refused("program_only", "Only the application records what it showed or what was answered.")
        _said(op.quote, context)
    key = memory_key(op.requirement, op.subject, op.revisions)
    known = next((item for item in state.asked if item.key == key), None)
    if known is not None and known.outcome == op.outcome and known.turn == context.turn:
        return state, None
    record = AskMemory(key=key, requirement=op.requirement, subject=op.subject, revisions=tuple(op.revisions),
                       outcome=op.outcome, turn=context.turn, reason=op.reason,
                       times=known.times + 1 if known is not None else 1)
    asked = (tuple(record if item.key == key else item for item in state.asked) if known is not None
             else (*state.asked, record))
    return state.model_copy(update={"asked": asked}), None


def _guide_control(state: ProjectState, op: GuideControl, context: CommitContext) -> tuple[ProjectState, str | None]:
    """Start and Resume are the user's commands; a Stop is a command too, or the user's clear words in the current
    message. Start never lifts a Stop: only Resume does. The same command again changes nothing."""
    guide = state.guide
    if op.action in ("start", "resume") and context.author != "user_event":
        raise Refused("user_event_only", "Start and Resume are commands of the user.")
    if op.action == "start":
        if guide.started:
            return state, None
        guide = guide.model_copy(update={"started": True, "started_turn": context.turn})
    elif op.action == "resume":
        if not guide.stopped:
            return state, None
        guide = guide.model_copy(update={"stopped": False, "stop_quote": None})
    else:
        if context.author == "program":
            raise Refused("user_event_only", "A limit of the turn ends the turn, never the project.")
        quote = _said(op.quote, context) if context.author == "model" else None
        if guide.stopped:
            return state, None
        guide = guide.model_copy(update={"stopped": True, "stop_quote": quote})
    return state.model_copy(update={"guide": guide}), None


def _set_primary(state: ProjectState, op: SetPrimary, context: CommitContext) -> tuple[ProjectState, str | None]:
    """The question and the CTQ that lead the path: set once, then changed only explicitly by the user."""
    if op.question_ref is None and op.ctq_ref is None:
        raise Refused("empty_operation", "Name the question, the CTQ or both.")
    update: dict[str, Any] = {}
    for name, items, kind in (("question_ref", state.questions, "question"), ("ctq_ref", state.ctqs, "CTQ")):
        value = getattr(op, name)
        if value is None:
            continue
        _required(items, value, kind)
        current = getattr(state.guide, f"primary_{name}")
        if current == value:
            continue
        if current is not None and context.author != "user_event" and (
                op.quote is None or quoted_request(op.quote, context.message) is None):
            raise Refused("primary_change_needs_user_words", "The primary changes only with the user's words.")
        update[f"primary_{name}"] = value
    if not update:
        return state, None
    return state.model_copy(update={"guide": state.guide.model_copy(update=update)}), None


def _set_obstacle(state: ProjectState, op: SetObstacle, context: CommitContext) -> tuple[ProjectState, str | None]:
    """What holds the path: a methodological obstacle, or a technical one that only the application records (a failure
    of the provider is never the user's choice)."""
    current = state.guide.obstacle
    technical = op.kind == "technical" or (op.clear and current is not None and current.kind == "technical")
    if technical and context.author != "program":
        raise Refused("program_only", "A technical failure is recorded by the application only.")
    if op.clear:
        obstacle = None
    elif op.kind is None or op.requirement is None or op.reason is None:
        raise Refused("incomplete_obstacle", "An obstacle has a kind, a requirement and a reason.")
    else:
        obstacle = Obstacle(kind=op.kind, requirement=op.requirement, reason=op.reason, turn=context.turn)
    if obstacle == current:
        return state, None
    return state.model_copy(update={"guide": state.guide.model_copy(update={"obstacle": obstacle})}), None


def _mark_review(state: ProjectState, op: MarkReview, context: CommitContext) -> tuple[ProjectState, str | None]:
    """The signature of the review due or shown: written by the application, so that the same review is not repeated."""
    if context.author != "program":
        raise Refused("program_only", "The signature of a review is written by the application.")
    name = f"review_{op.which}"
    if getattr(state.guide, name) == op.signature:
        return state, None
    return state.model_copy(update={"guide": state.guide.model_copy(update={name: op.signature})}), None


GUIDED_HANDLERS: dict[type, Callable[[ProjectState, Any, CommitContext], tuple[ProjectState, str | None]]] = {
    RecordTarget: _record_target, RecordDefineFact: _record_define_fact, RecordDeclaration: _record_declaration, SelectQuestion: _select_question, RegisterSource: _register_source,
    RememberChoice: _remember_choice, GuideControl: _guide_control, SetPrimary: _set_primary,
    SetObstacle: _set_obstacle, MarkReview: _mark_review,
}
GUIDED_OPERATION_NAMES = frozenset(model.model_fields["op"].annotation.__args__[0] for model in GUIDED_HANDLERS)
GUIDED_PATCH = TypeAdapter(list[Annotated[Union[(*HANDLERS, *GUIDED_HANDLERS)], Field(discriminator="op")]])
# The guided operations the model may write (in the description of `update_project`); the others are the program's.
MODEL_GUIDED = (RecordTarget, RecordDefineFact, RecordDeclaration, SelectQuestion, RegisterSource, RememberChoice, GuideControl, SetPrimary)
PROGRAM_GUIDED = frozenset(GUIDED_HANDLERS) - frozenset(MODEL_GUIDED)
# What a declaration of kind «wait» holds for this turn only: the subject is fixed, the user's words are the quote.
TURN_VETOES = frozenset({"wait", "explain_only", "consultation"})


def commit(state: ProjectState, operations: list[Any], *, expected_revision: int, context: CommitContext) -> CommitResult:
    """Apply a patch read from `expected_revision`, whole or not at all. An item created in the patch may carry a
    `label` of the model's choice, which the following operations of the same patch can use in place of its id."""
    if expected_revision != state.revision:
        return CommitResult(state=state, applied=False, refusal=Refusal(
            code="stale_revision", detail=f"Read at {expected_revision}, the project is at {state.revision}."))
    guided = GUIDED_OPERATIONS_ENABLED or context.guided
    names = OPERATION_NAMES | GUIDED_OPERATION_NAMES if guided else OPERATION_NAMES
    raw = [_named_form(item.model_dump() if isinstance(item, Record) else item, names) for item in operations]
    raw = [dict(item) if isinstance(item, dict) else item for item in raw]
    labels = [item.pop("label", None) if isinstance(item, dict) else None for item in raw]
    named = [label for label in labels if label is not None]
    if any(not isinstance(label, str) or not label.strip() for label in named) or len(set(named)) < len(named):
        return CommitResult(state=state, applied=False, refusal=Refusal(
            code="invalid_label", detail="A label is a non-empty text, different for each item of the patch."))
    if set(named) & _ids(state):
        return CommitResult(state=state, applied=False, refusal=Refusal(
            code="label_is_an_id", detail="A label cannot be the id of an existing item."))
    try:
        patch = (GUIDED_PATCH if guided else PATCH).validate_python(raw)
    except ValidationError as exc:
        return CommitResult(state=state, applied=False, refusal=Refusal(code="invalid_operation", detail=str(exc)[:300]))
    current, created, index, known = state, [], 0, {}
    try:
        for index, operation in enumerate(patch):
            if known:
                operation = _with_labels(operation, known)
            if context.author == "model" and type(operation) in PROGRAM_GUIDED:
                raise Refused("program_only", "This operation is written by the application only.")
            if (isinstance(operation, RecordDeclaration) and operation.kind == "wait"
                    and operation.value not in TURN_VETOES):
                raise Refused("invalid_value", "A wait holds one of: " + ", ".join(sorted(TURN_VETOES)) + ".")
            handler = HANDLERS.get(type(operation)) or GUIDED_HANDLERS[type(operation)]
            current, new_id = handler(current, operation, context)
            if labels[index] is not None:
                if not new_id:
                    raise Refused("label_without_item", "Only an operation that creates an item can carry a label.")
                known[labels[index]] = new_id
            created += [new_id] if new_id else []
    except Refused as exc:
        return CommitResult(state=state, applied=False, refusal=Refusal(code=exc.code, detail=exc.detail, operation=index))
    if current == state and (context.guided or all(type(item) in GUIDED_HANDLERS for item in patch)):
        return CommitResult(state=state, applied=True, created=tuple(created))  # a repeated event has no effect
    return CommitResult(state=_closed(current, context, ", ".join(item.op for item in patch)), applied=True,
                        created=tuple(created))


# Updates of evidence, controls, plans and their consequences remain one atomic patch. Self-contained
# declarations may stand alone. In-patch labels join their writers and readers.
_FACT_OPERATIONS = frozenset({"record_define_fact", "record_target", "record_declaration", "set_problem",
                              "declare_ctq", "declare_requirement", "add_hypothesis", "guide_control"})


def is_define_operation(item) -> bool:
    item = _named_form(item, OPERATION_NAMES | GUIDED_OPERATION_NAMES)
    return isinstance(item, dict) and isinstance(item.get("op"), str) and item["op"] in _FACT_OPERATIONS


def _transaction_groups(operations: list) -> list[list[int]]:
    components: list[tuple[set, list[int]]] = []
    labels = {item["label"] for item in operations if isinstance(item, dict) and isinstance(item.get("label"), str)}
    for index, item in enumerate(operations):
        op = item.get("op") if isinstance(item, dict) else None
        keys = set()
        if not isinstance(op, str) or op not in _FACT_OPERATIONS:
            keys.add(("dependent",))
        if isinstance(item, dict):
            # Use the same reference fields as label resolution, including claim number references.
            refs = [item.get(key) for key in REFERENCE_FIELDS | {"label"}]
            numbers = item.get("numbers")
            if isinstance(numbers, (list, tuple)):
                refs.extend(number.get("ref") for number in numbers if isinstance(number, dict))
            for entry in refs:
                for ref in entry if isinstance(entry, (list, tuple)) else (entry,):
                    if isinstance(ref, str) and ref in labels:
                        keys.add(("ref", ref))
        indices = [index]
        separate = []
        for other, group in components:
            if keys & other:
                keys |= other
                indices.extend(group)
            else:
                separate.append((other, group))
        components = [*separate, (keys, indices)]
    return sorted(sorted(indices) for _, indices in components)


def write_project_update(state: ProjectState, operations: list, *, expected_revision: int, context: CommitContext):
    """Commit independent declarations separately. Return the original indices and the result of each transaction."""
    names = OPERATION_NAMES | GUIDED_OPERATION_NAMES
    items = [_named_form(item, names) for item in operations]
    if state.revision != expected_revision or not 1 <= len(items) <= 12:
        refusal = (Refusal(code="stale_revision", detail="The project revision has changed.")
                   if state.revision != expected_revision else
                   Refusal(code="invalid_operation", detail="A project update contains one to twelve operations."))
        return [(list(range(len(items))), CommitResult(state=state, applied=False, refusal=refusal))]
    results = []
    for indices in _transaction_groups(items):
        result = commit(state, [items[index] for index in indices], expected_revision=state.revision, context=context)
        results.append((indices, result))
        state = result.state
    return results


def checkpoint_path(state: ProjectState, steps: tuple[StageTransition, ...], focus: str | None,
                    open_context: tuple[str, ...], *, turn: int) -> ProjectState:
    """Publish all edges checked on the same immutable state in one revision."""
    current = state.guide
    same_question = focus == current.open_requirement and open_context == current.open_context
    if not steps and same_question:
        return state
    updates = {"open_requirement": focus, "open_context": open_context}
    if not same_question:
        updates["open_question"] = None
    if steps:
        if any(step.state_revision != state.revision for step in steps):
            raise ValueError("Stale project traversal.")
        previous = (current.transition,) if current.transition else ()
        updates.update(history=current.history + previous + steps[:-1], transition=steps[-1])
    return _closed(state.model_copy(update={"guide": current.model_copy(update=updates)}),
                   CommitContext(author="program", turn=turn), "guide position")


def delivered_question(state: ProjectState, question: str | None, *, turn: int) -> ProjectState:
    if question == state.guide.open_question:
        return state
    updated = state.guide.model_copy(update={"open_question": question})
    return _closed(state.model_copy(update={"guide": updated}), CommitContext(author="program", turn=turn),
                   "delivered question")


def project_copy(payload: dict[str, Any]) -> NativeResult:
    """Exact values, aggregate tables and warnings of a validated result; tables holding rows of data stay out."""
    tables = {name: rows for name, rows in payload["tables_as_records"].items() if name in PROJECT_TABLES}
    omitted = {name: len(rows) for name, rows in payload["tables_as_records"].items() if name not in PROJECT_TABLES}
    return NativeResult(metrics=payload["key_metrics"], tables=tables, warnings=tuple(payload.get("warnings", [])),
                        null_reasons=payload.get("null_reasons", {}),
                        interpretation=payload.get("deterministic_interpretation", ""), omitted_tables=omitted)


def _validated(record: AdmissionRecord, item: dict[str, Any]) -> NativeResult:
    """The contract of the capability is checked again here: a payload that did not come from the tool stops."""
    if item["capability_id"] != record.capability_id or item["arguments"] != record.arguments:
        raise Refused("result_is_not_of_this_admission", "Capability or arguments differ from the admitted ones.")
    capability = get_capability(record.capability_id)
    try:
        validate_tool_result(capability, AgentToolResult.model_validate(item["result"]))
    except ValueError as exc:
        raise Refused("result_contract_violated", str(exc)[:200]) from exc
    return project_copy(item["result"])


def _changed_fields(state: ProjectState, record: AdmissionRecord) -> tuple[str, ...]:
    """Direction, alpha or groups changed after a result on the same data: the earlier attempt stays in the history."""
    tracked = ("alpha", "alternative", "equal_var", "group_a", "group_b", "target", "method")
    def rest(arguments: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in arguments.items() if key not in tracked}
    changed: set[str] = set()
    for run in state.runs:
        if (run.capability_id == record.capability_id and run.input_revision == record.input_revision
                and run.status == "succeeded" and rest(run.arguments) == rest(record.arguments)):
            changed |= {key for key in tracked if run.arguments.get(key) != record.arguments.get(key)}
    return tuple(sorted(changed))


def record_run(state: ProjectState, record: AdmissionRecord, work: dict[str, Any], *, context: CommitContext,
               source: str = "project_mode", source_turn: int | None = None) -> CommitResult:
    """Program event: the outcome of one admitted execution, or of a result of the conversation admitted into the
    project (`source`). A retry of the same admission writes nothing twice."""
    if any(run.admission_id == record.id for run in state.runs):
        return CommitResult(state=state, applied=False)
    try:
        if record.outcome not in ALLOWED:
            raise Refused("not_admitted", "This action was not admitted.")
        if record.state_revision != state.revision:
            raise Refused("stale_revision", "The project changed after the admission.")
        if work.get("status") == WorkflowStatus.NEEDS_USER_INPUT:
            raise Refused("refused_by_shared_gates", "Nothing ran: the shared validation stopped this call.")
        evidence = work.get("evidence", [])
        native = None
        if work.get("status") == WorkflowStatus.OK and len(evidence) == 1:
            native = _validated(record, evidence[0])
    except Refused as exc:
        return CommitResult(state=state, applied=False, refusal=Refusal(code=exc.code, detail=exc.detail))
    errors = tuple(str(item.get("code")) for item in work.get("validation_errors", []) if isinstance(item, dict))
    current, run_id = _new_id(state, "r")
    run = AnalysisRun(
        id=run_id, admission_id=record.id, capability_id=record.capability_id,
        status="succeeded" if native is not None else "failed", arguments=record.arguments,
        scope_columns=record.scope_columns, input_kind=record.input_kind, input_ref=record.input_ref,
        input_revision=record.input_revision, protocol_mode=record.protocol_mode, outcome=record.outcome,
        conclusion_ceiling=record.conclusion_ceiling, limits=record.limits, native=native,
        digest=_digest(native) if native is not None else None, error_codes=errors, depends_on=record.depends_on,
        question_ref=record.question_ref, exploratory=record.exploratory,
        changed_after_result=_changed_fields(state, record), reuse_key=record.reuse_key if native is not None else None,
        policy_version=POLICY_VERSION, manifest_version=MANIFEST_VERSION, turn=context.turn, source=source,
        source_turn=source_turn)
    current = _append(current, "runs", run)
    if native is not None and record.question_ref is not None:
        current = _append(current, "uses", ResultUse(run_ref=run.id, question_ref=record.question_ref))
    if native is not None and record.capability_id == "doe_full_factorial_2level_design":
        factors = tuple(Factor(**item) for item in record.arguments["factors"])
        current, plan_id = _new_id(current, "ep")
        current = _append(current, "experiment_plans", ExperimentPlan(
            id=plan_id, run_ref=run.id, factors=factors, n_runs=native.metrics["n_runs"],
            provenance=Provenance(origin="tool_result", nature="proposal", turn=context.turn)))
    return CommitResult(state=_closed(current, context, f"run {run.id}"), applied=True, created=(run.id,))


def request_confirmation(state: ProjectState, *, request_key: str, reason: str, context: CommitContext) -> CommitResult:
    """Program event: the question on the structure the admission asked for, recorded once with the admission's own
    key, so that the user's confirmation closes it and it is never asked twice."""
    if any(item.request_key == request_key and item.status != "obsolete" for item in state.requests):
        return CommitResult(state=state, applied=False)
    current, request_id = _new_id(state, "ask")
    current = _append(current, "requests", PendingRequest(id=request_id, kind="structure_confirmation", reason=reason,
                                                          request_key=request_key, turn=context.turn, by_button=True))
    return CommitResult(state=_closed(current, context, "structure question"), applied=True, created=(request_id,))


def confirm_by_button(state: ProjectState, *, request_key: str, kind: StructureKind, columns: tuple[str, ...],
                      value: bool, counts: str | None, line: str, context: CommitContext) -> CommitResult:
    """User event: the Yes/No click on a question of the application on the structure. It is recorded as the user's
    declaration (the fixed line of the click as its words) and closes the question; nothing else is written."""
    request = next((item for item in state.requests if item.request_key == request_key and item.by_button
                    and item.status in ("open", "partially_answered")), None)
    if request is None:
        return CommitResult(state=state, applied=False, refusal=Refusal(code="request_not_open",
                                                                         detail="The question is no longer open."))
    provenance = Provenance(origin="user_statement", nature="observation", quote=line, turn=context.turn)
    if counts is not None:
        item = next((entry for entry in reversed(state.count_inputs) if entry.id == counts), None)
        if item is None:
            return CommitResult(state=state, applied=False, refusal=Refusal(code="unknown_reference", detail=counts))
        revised = item.model_copy(update={"revision": item.revision + 1, "provenance": provenance,
                                          "structure": "independent" if value else "paired"})
        current, created = _close_request(_append(state, "count_inputs", revised), request_key), ()
    else:
        known = structure_fact(state, kind, columns, state.dataset_revision)
        current, new_id = _new_id(state, "st")
        current = _append(current, "structure_facts", StructureFact(
            id=new_id, kind=kind, value=value, columns=columns, dataset_revision=state.dataset_revision,
            provenance=provenance))
        current = _close_request(current, request_key)
        if kind == "time_order":
            current = _no_longer_admitted(state, current, context)
        elif known is not None and known.value != value:
            current = _review(current, Change(kind="structure", ref=known.id), "data structure changed")
        created = (new_id,)
    return CommitResult(state=_closed(current, context, "structure confirmed with a button"), applied=True,
                        created=created)


def withdraw_confirmations(state: ProjectState, keys: set[str], *, context: CommitContext) -> CommitResult:
    """Program event: open questions of the application on the structure that are no longer asked; each comes back
    with its buttons when its calculation is asked again."""
    requests = tuple(item.model_copy(update={"status": "obsolete"})
                     if item.request_key in keys and item.by_button and item.status == "open" else item
                     for item in state.requests)
    if requests == state.requests:
        return CommitResult(state=state, applied=False)
    return CommitResult(state=_closed(state.model_copy(update={"requests": requests}), context,
                                      "structure question withdrawn"), applied=True)


def _program_change(state: ProjectState, change: Change, update: dict[str, Any], context: CommitContext,
                    reason: str) -> CommitResult:
    plan = review_plan(state, change)
    current = _apply_review(state.model_copy(update=update), plan, reason)
    return CommitResult(state=_closed(current, context, reason), applied=True, review=plan)


def dataset_changed(state: ProjectState, revision: str | None, *, context: CommitContext) -> CommitResult:
    """Program event between two turns: what read the old data goes to review, the runs stay as they are."""
    if revision == state.dataset_revision:
        return CommitResult(state=state, applied=False)
    requests = tuple(item.model_copy(update={"status": "obsolete"})
                     if item.request_key.endswith(f"|{state.dataset_revision}") and item.status == "open" else item
                     for item in state.requests)
    return _program_change(state, Change(kind="values", ref="dataset"),
                           {"dataset_revision": revision, "requests": requests}, context, "dataset changed")


def table_changed(state: ProjectState, table_ref: str, *, context: CommitContext) -> CommitResult:
    """Program event: scores or weights of a structured table changed; only the rankings built on it are touched."""
    return _program_change(state, Change(kind="weights", ref=table_ref), {}, context, "structured table changed")


def _clicked(line: str, context: CommitContext, nature: str = "observation") -> Provenance:
    return Provenance(origin="user_statement", nature=nature, quote=line, turn=context.turn)


def _chosen(state: ProjectState, subject: str, line: str, context: CommitContext) -> ProjectState:
    from src.agent.dmaic_flow.guide import CHOSEN

    current = next((item for item in reversed(state.declarations) if item.kind == "decision"
                    and item.subject == subject and not item.superseded), None)
    if current is not None and current.value == CHOSEN:
        return state
    state, new_id = _new_id(state, "d")
    if current is not None:
        state = _replace(state, "declarations", current.model_copy(update={"superseded": True}))
    return _append(state, "declarations", Declaration(
        id=new_id, kind="decision", subject=subject, value=CHOSEN, version=current.version + 1 if current else 1,
        replaces=current.id if current else None, provenance=_clicked(line, context, "decision")))


def _source(state: ProjectState, ref: str, revision: str, role: SourceRole, line: str, context: CommitContext,
            design_ref: str | None = None, *, again: bool = False) -> ProjectState:
    if not again and any((item.ref, item.revision, item.role, item.design_ref) == (ref, revision, role, design_ref)
                         for item in state.sources):
        return state
    state, new_id = _new_id(state, "src")
    return _append(state, "sources", DataSource(id=new_id, ref=ref, revision=revision, role=role, design_ref=design_ref,
                                                provenance=_clicked(line, context)))


def _answered(state: ProjectState, requirement: str, subject: str, revisions: tuple[str, ...], outcome: MemoryOutcome,
              context: CommitContext) -> ProjectState:
    key = memory_key(requirement, subject, revisions)
    known = next((item for item in state.asked if item.key == key), None)
    record = AskMemory(key=key, requirement=requirement, subject=subject, revisions=revisions, outcome=outcome,
                       turn=context.turn, times=known.times + 1 if known is not None else 1)
    asked = tuple(record if item.key == key else item for item in state.asked) if known else (*state.asked, record)
    return state.model_copy(update={"asked": asked})


def link_experiment(state: ProjectState, *, ref: str, revision: str, response: str, factors: tuple[str, ...],
                    value: bool, line: str, requirement: str, subject: str, revisions: tuple[str, ...],
                    context: CommitContext) -> CommitResult:
    """User event: the Yes/No click on the data of an experiment (decision 2 of 18 November). «Yes» records the
    execution the user reported, the source of its responses and the choice of the DOE; «No» is remembered for these
    data. The dataset of the analysis never changes: when the experiment's columns are in it, it stays the baseline."""
    from src.agent.dmaic_flow.guide import DOE

    current = _answered(state, requirement, subject, revisions, "answered" if value else "refused", context)
    created: tuple[str, ...] = ()
    if value:
        current = _chosen(current, DOE, line, context)
        current, execution = _new_id(current, "ex")
        current = _append(current, "experiment_executions", ExperimentExecution(
            id=execution, dataset_revision=revision if ref == "dataset" else state.dataset_revision,
            response_col=response, factor_cols=factors, provenance=_clicked(line, context, "reported_execution")))
        if ref == "dataset" and not any(item.ref == "dataset" and item.revision == revision and item.role == "baseline"
                                        for item in current.sources):
            current = _source(current, "dataset", revision, "baseline", line, context)
        current = _source(current, ref, revision, "doe_response", line, context, design_ref=execution)
        created = (execution,)
    return CommitResult(state=_closed(current, context, "experiment data answered with a button"), applied=True,
                        created=created)


def link_fmea(state: ProjectState, *, ref: str, revision: str, value: bool, line: str, requirement: str, subject: str,
              revisions: tuple[str, ...], context: CommitContext) -> CommitResult:
    """User event: the Yes/No click on the FMEA table of the page (decision 3 of 18 November): «Yes» links the copy the
    application stored as the user's FMEA table, never by itself; «No» is remembered for that revision."""
    from src.agent.dmaic_flow.guide import FMEA

    current = _answered(state, requirement, subject, revisions, "answered" if value else "refused", context)
    if value:
        current = _chosen(current, FMEA, line, context)
        latest = next((item for item in reversed(current.sources) if item.role == "fmea_table"), None)
        if latest is None or (latest.ref, latest.revision) != (ref, revision):  # scores seen before are linked again
            current = _source(current, ref, revision, "fmea_table", line, context, again=True)
    return CommitResult(state=_closed(current, context, "FMEA table answered with a button"), applied=True)


def remember_shown(state: ProjectState, *, requirement: str, subject: str, revisions: tuple[str, ...], outcome: MemoryOutcome,
                   context: CommitContext) -> CommitResult:
    """Program event: what the application showed or the user answered, keyed by requirement, object and revisions."""
    current = _answered(state, requirement, subject, revisions, outcome, context)
    return CommitResult(state=_closed(current, context, f"memory {requirement}"), applied=True)
