"""Records of a DMAIC project: immutable plain data, written only by `commit.py`.

Project records live in the application session. Offline tests can round-trip their values without loss.
`None` means «not available», never zero or false. No record holds a row of the dataset.
"""
from __future__ import annotations

from typing import Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, ConfigDict


SCHEMA_VERSION = 1

Phase = Literal["define", "measure", "analyze", "improve", "control"]
Origin = Literal["user_statement", "project_document", "dataset_metadata", "tool_result", "model_interpretation",
                 "policy_default"]
Nature = Literal["observation", "hypothesis", "estimate", "proposal", "decision", "reported_execution"]
Component = Literal["values", "definition", "classification", "specification", "measurement", "configuration",
                    "pairing", "order", "subgroups", "exposure", "grouping", "weights", "counts", "design", "protocol"]
ClaimType = Literal["data_description", "priority", "population_inference", "association", "model_fit",
                    "diagnostic_description", "statistical_signal", "causal_support_in_scope",
                    "intervention_effect_in_scope", "operational_readiness"]
# What a claim asserts about a comparison: the enumeration of the claim types has no entry for equivalence.
Assertion = Literal["none", "difference_detected", "not_rejected", "equivalence", "absence_of_effect", "equality"]
AnalysisStatus = Literal["succeeded", "failed", "cancelled"]
UseState = Literal["current", "needs_review", "historical_only"]
QuestionStatus = Literal["open", "in_progress", "waiting", "resolved_in_scope", "needs_review", "cancelled"]
Disposition = Literal["open", "answered", "answered_with_limit", "waiting_for_information", "waiting_for_fieldwork",
                      "cancelled"]
OutcomeStatus = Literal["not_assessed", "supported_in_scope", "contradicted_in_scope", "inconclusive", "needs_review"]
SupportTarget = Literal["observable_prediction", "causal_mechanism"]
StructureKind = Literal["pairing", "rational_subgroups", "constant_exposure", "time_order"]
EventKind = Literal["defective_unit", "defect", "event"]
CountStructure = Literal["independent", "paired", "unknown"]
TargetBasis = Literal["level", "absolute_change", "relative_change"]
RequirementKind = Literal["specification", "improvement_target", "reference"]
VariabilityStatus = Literal["not_assessed", "order_unknown", "no_signal_in_rules", "signal_in_rules", "needs_review"]
BaselineStatus = Literal["to_measure", "measured", "needs_review"]
VerificationStatus = Literal["draft", "ready", "reported_executed", "evaluated", "needs_review", "cancelled"]
InterventionStatus = Literal["proposed", "planned", "reported_implemented", "verified_in_scope", "rejected",
                             "needs_review"]
ControlPlanStatus = Literal["draft", "specified", "reported_operational", "needs_review", "retired"]
ExecutionChannel = Literal["local_batch", "manual_external", "integrated_external", "unavailable"]
BenefitKind = Literal["realized", "estimated", "potential", "capacity_freed"]
RequestKind = Literal["information", "fieldwork", "structure_confirmation"]
RequestStatus = Literal["open", "partially_answered", "answered", "obsolete", "cancelled"]
RunSource = Literal["project_mode", "conversation_mode"]
ImprovementDirection = Literal["increase", "decrease", "toward_reference", "maintain"]
# Guided path (GUIDED_DMAIC_PLAN, step 1): fields with defaults, written only by the guided operations of `commit.py`.
QuestionType = Literal["description", "time", "groups", "frequency", "reference"]
DeclarationKind = Literal["problem", "measure", "requirement", "hypothesis", "external_study", "data_structure",
                          "unavailability", "wait", "stop", "decision"]
# What a recent visible message of the user can attest; the other kinds hold only in the current message.
RECENT_DECLARATIONS = frozenset({"problem", "measure", "requirement", "hypothesis", "external_study"})
SourceRole = Literal["baseline", "derived_table", "fmea_table", "doe_response"]
MemoryOutcome = Literal["shown", "answered", "refused", "unavailable"]  # what the operation `remember_choice` may write
# Stored only: also withdrawn, written by the application when the buttons of a question shown and never answered
# went with Stop, Leave or Clear; the question may then be asked again in its stage.
StoredOutcome = Literal["shown", "answered", "refused", "unavailable", "withdrawn"]
ObstacleKind = Literal["methodological", "technical"]
# The fields whose change makes a new version of a question; a new wording alone does not.
QUESTION_MEANING = ("question_types", "response", "unit_or_event", "population", "ctq_ref")

# The reasons a phase proposed by the assistant can give, each belonging to one phase (closed list: the model chooses,
# Python writes the sentence; user decision of 30 October).
PHASE_REASONS: dict[str, str] = {
    "problem_not_defined": "define", "measure_not_defined": "define",
    "baseline_missing": "measure", "variability_not_assessed": "measure", "data_reliability": "measure",
    "baseline_ready": "analyze", "hypotheses_under_test": "analyze",
    "solution_to_choose": "improve", "change_to_verify": "improve",
    "result_to_sustain": "control", "control_in_place": "control",
}


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def __setstate__(self, state: dict[str, Any]) -> None:
        """A record pickled before a field was added gets that field's default (sessions saved by the benches)."""
        super().__setstate__(state)
        for name, info in type(self).model_fields.items():
            if name not in self.__dict__:
                self.__dict__[name] = info.get_default(call_default_factory=True)


class Provenance(Record):
    origin: Origin
    nature: Nature
    quote: str | None = None
    turn: int = 0
    message_id: str | None = None  # the message of the user that holds the quote


class Dependency(Record):
    component: Component
    ref: str
    revision: str = "1"


class PhaseRecord(Record):
    phase: Phase
    provenance: Provenance
    reason_id: str | None = None


class ProblemStatement(Record):
    effect: str
    recipient: str | None = None
    provenance: Provenance


class CTQ(Record):
    id: str
    revision: int = 1
    definition_revision: int = 1  # moves only with a material change, never with a new title
    title: str
    column: str | None = None
    unit: str | None = None
    definition: str | None = None
    provenance: Provenance


class Requirement(Record):
    id: str
    revision: int = 1
    kind: RequirementKind
    basis: TargetBasis = "level"
    definition_revision: int | None = None
    population_ref: str | None = None
    column: str | None = None
    ctq_ref: str | None = None
    lsl: float | None = None
    usl: float | None = None
    target: float | None = None
    unit: str | None = None
    provenance: Provenance


class Variability(Record):
    status: VariabilityStatus = "not_assessed"
    run_ref: str | None = None
    violations_total: int | None = None


class ProcessChange(Record):
    date: str
    configuration: str
    provenance: Provenance


class Baseline(Record):
    id: str
    ctq_ref: str
    status: BaselineStatus = "to_measure"
    run_refs: tuple[str, ...] = ()
    variability: Variability = Variability()
    process_changes: tuple[ProcessChange, ...] = ()
    provenance: Provenance


class StructureFact(Record):
    id: str
    kind: StructureKind
    value: bool
    columns: tuple[str, ...] = ()
    dataset_revision: str | None = None
    question_ref: str | None = None
    provenance: Provenance


class CountGroup(Record):
    label: str
    events: int
    total: int
    said_in: str | None = None  # the earlier message of the user that holds both numbers; None: the quote of the act


class CountInput(Record):
    id: str
    revision: int = 1
    event: str
    event_kind: EventKind
    unit: str
    groups: tuple[CountGroup, ...]
    structure: CountStructure = "unknown"
    provenance: Provenance


class ExternalValue(Record):
    name: str
    value: float | str
    unit: str | None = None


class ExternalResult(Record):
    id: str
    method: str
    establishes_equivalence: bool = False
    values: tuple[ExternalValue, ...] = ()
    provenance: Provenance


class Question(Record):
    id: str
    kind: Literal["practical", "analytical"]
    text: str
    original_request: str | None = None
    parent_ref: str | None = None
    intent: str | None = None
    status: QuestionStatus = "open"
    disposition: Disposition = "open"
    evidence_refs: tuple[str, ...] = ()
    provenance: Provenance
    GUIDED_FIELDS: ClassVar[tuple[str, ...]] = ("question_types", "version", "response", "unit_or_event", "population",
                                                "ctq_ref", "references", "motivation", "population_ref", "groups",
                                                "direction")
    question_types: tuple[QuestionType, ...] = ()
    version: int = 1
    response: str | None = None
    unit_or_event: str | None = None
    population: str | None = None
    population_ref: str | None = None
    ctq_ref: str | None = None
    references: tuple[str, ...] = ()
    motivation: str | None = None
    # the comparison the question asks about, as the plan writes it: (a, b) and the direction of a against b
    groups: tuple[str, ...] = ()
    direction: Literal["a_greater", "a_less", "different", "positive", "negative"] | None = None


class TargetOutcome(Record):
    status: OutcomeStatus = "not_assessed"
    claim_refs: tuple[str, ...] = ()


class Hypothesis(Record):
    id: str
    mechanism: str
    prediction: str
    alternatives: tuple[str, ...] = ()
    question_ref: str | None = None
    status: Literal["candidate", "test_planned"] = "candidate"
    on_prediction: TargetOutcome = TargetOutcome()
    on_mechanism: TargetOutcome = TargetOutcome()
    provenance: Provenance


class VerificationPlan(Record):
    id: str
    hypothesis_ref: str | None = None
    question_ref: str | None = None
    design: str
    status: VerificationStatus = "draft"
    provenance: Provenance
    question_version: int = 1
    # the comparison the prediction is about (guided path, step 3); empty in the plans written before
    capabilities: tuple[str, ...] = ()
    response: str | None = None
    factors: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()  # (a, b): the prediction speaks of a against b
    direction: Literal["a_greater", "a_less", "different", "positive", "negative"] | None = None
    source_ref: str = "dataset"


class NativeResult(Record):
    """The project's own copy of a validated result: exact values, aggregate tables, no rows of data."""

    schema_version: int = SCHEMA_VERSION
    metrics: dict[str, Any]
    tables: dict[str, list[dict[str, Any]]]
    warnings: tuple[str, ...] = ()
    null_reasons: dict[str, str] = {}
    interpretation: str = ""
    omitted_tables: dict[str, int] = {}


class AnalysisRun(Record):
    id: str
    admission_id: str
    capability_id: str
    status: AnalysisStatus
    arguments: dict[str, Any]
    scope_columns: tuple[str, ...] = ()
    input_kind: Literal["dataset", "count_input", "structured_table", "parameters", "summary_table"]
    input_ref: str | None = None
    input_revision: str | None = None
    protocol_mode: Literal["BASE", "LIMITATO", "ASSISTITO"]
    outcome: str
    conclusion_ceiling: tuple[ClaimType, ...] = ()
    limits: tuple[str, ...] = ()
    native: NativeResult | None = None
    digest: str | None = None
    error_codes: tuple[str, ...] = ()
    depends_on: tuple[Dependency, ...] = ()
    question_ref: str | None = None
    exploratory: bool = False
    changed_after_result: tuple[str, ...] = ()
    reuse_key: str | None = None
    policy_version: str
    manifest_version: str
    turn: int = 0
    source: RunSource = "project_mode"  # a result of the conversation enters only through the admission
    source_turn: int | None = None


class ResultUse(Record):
    """Whether a result serves one question: separate from the technical outcome of the run, which never changes."""

    run_ref: str
    question_ref: str
    state: UseState = "current"
    reason: str | None = None


class ClaimNumber(Record):
    source: Literal["native", "user"]
    ref: str
    path: str
    value: Any


class EvidenceClaim(Record):
    id: str
    claim_type: ClaimType
    assertion: Assertion = "none"
    statement: str
    numbers: tuple[ClaimNumber, ...] = ()
    run_refs: tuple[str, ...] = ()
    external_refs: tuple[str, ...] = ()
    question_ref: str | None = None
    hypothesis_ref: str | None = None
    design_ref: str | None = None
    intervention_ref: str | None = None
    control_plan_ref: str | None = None
    alternatives: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    depends_on: tuple[Dependency, ...] = ()
    status: Literal["active", "needs_review"] = "active"
    provenance: Provenance


class Benefit(Record):
    kind: BenefitKind
    description: str
    value: float | None = None
    unit: str | None = None
    provenance: Provenance


class Intervention(Record):
    id: str
    ctq_ref: str | None = None
    mechanism: str
    alternatives: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    status: InterventionStatus = "proposed"
    claim_refs: tuple[str, ...] = ()
    benefits: tuple[Benefit, ...] = ()
    reason: str | None = None
    provenance: Provenance


class Factor(Record):
    name: str
    low: Any
    high: Any


class ExperimentPlan(Record):
    """Settings generated by the design tool: never a response, never a test carried out."""

    id: str
    run_ref: str
    factors: tuple[Factor, ...]
    n_runs: int
    provenance: Provenance


class ExperimentExecution(Record):
    id: str
    plan_ref: str | None = None
    dataset_revision: str | None = None
    response_col: str
    factor_cols: tuple[str, ...]
    runs_reported: int | None = None
    replicates_effective: int | None = None
    deviations: tuple[str, ...] = ()
    provenance: Provenance


class ControlItem(Record):
    indicator: str
    source: str | None = None
    sample_frequency: str | None = None
    criterion: str | None = None
    reaction: str | None = None
    owner: str | None = None
    channel: ExecutionChannel = "unavailable"
    continuous: bool = False
    references: tuple[str, ...] = ()


class ControlPlan(Record):
    id: str
    status: ControlPlanStatus = "draft"
    items: tuple[ControlItem, ...] = ()
    specification_ref: str | None = None  # a Requirement, never a control limit
    limits_run_ref: str | None = None  # a control chart run, never a specification
    transfer_quote: str | None = None
    provenance: Provenance


class PendingRequest(Record):
    id: str
    kind: RequestKind
    reason: str
    fields: tuple[str, ...] = ()
    request_key: str
    blocks_questions: tuple[str, ...] = ()
    blocks_actions: tuple[str, ...] = ()
    valid_values: dict[str, Any] = {}
    status: RequestStatus = "open"
    turn: int = 0
    by_button: bool = False  # asked by the application: answered only with the Yes/No buttons


class CommitEntry(Record):
    revision: int
    author: Literal["model", "user_event", "program"]
    reason: str
    turn: int = 0


class Declaration(Record):
    """A fact the user stated, with the words and the message that hold it; a correction is a new version."""

    id: str
    kind: DeclarationKind
    subject: str
    value: str
    ctq_ref: str | None = None
    version: int = 1
    question_ref: str | None = None
    question_version: int | None = None
    source_revision: str | None = None
    replaces: str | None = None
    superseded: bool = False
    provenance: Provenance


class DataSource(Record):
    """A source and the use made of it: an immutable revision with a role. A name or a file proves no identity."""

    id: str
    ref: str  # "dataset" or the ref of a table of the session
    revision: str
    role: SourceRole
    ctq_ref: str | None = None
    parent_ref: str | None = None
    design_ref: str | None = None
    provenance: Provenance


class AskMemory(Record):
    """What was asked or proposed, keyed by requirement, object and revisions, never by its wording."""

    key: str
    requirement: str
    subject: str
    revisions: tuple[str, ...] = ()
    outcome: StoredOutcome
    turn: int = 0
    reason: str | None = None
    times: int = 1


class Obstacle(Record):
    kind: ObstacleKind
    requirement: str
    reason: str
    turn: int = 0


Stage = Literal["D1", "D2", "M1", "M2", "M3", "A1", "A2", "A3"]
DefineField = Literal["observed_effect", "affected_population", "improvement_direction", "context_note"]


class StageTransition(Record):
    origin: str | None = None
    destination: str | None = None
    revisions: tuple[str, ...] = ()
    previous: Stage | None = None
    stage: Stage | None
    reason: str
    references: tuple[str, ...] = ()
    state_revision: int
    turn: int


class GuideState(Record):
    history: tuple[StageTransition, ...] = ()  # earlier edges; transition is the current cursor
    transition: StageTransition | None = None
    open_requirement: str | None = None
    open_context: tuple[str, ...] = ()  # evidence identifying the outstanding question or choice
    open_question: str | None = None  # verbatim delivered text; separate from the analytical Question

    started: bool = False
    started_turn: int | None = None
    stopped: bool = False
    stop_quote: str | None = None
    primary_question_ref: str | None = None
    primary_ctq_ref: str | None = None
    obstacle: Obstacle | None = None
    review_due: str | None = None  # signature of the review due
    review_shown: str | None = None


class ProjectState(Record):
    schema_version: int = SCHEMA_VERSION
    project_id: str
    revision: int = 0
    next_id: int = 1
    dataset_revision: str | None = None
    phase: PhaseRecord | None = None
    problem: ProblemStatement | None = None
    problem_versions: tuple[ProblemStatement, ...] = ()
    ctq_versions: tuple[CTQ, ...] = ()
    ctqs: tuple[CTQ, ...] = ()
    requirements: tuple[Requirement, ...] = ()  # every revision is kept
    baselines: tuple[Baseline, ...] = ()
    structure_facts: tuple[StructureFact, ...] = ()
    count_inputs: tuple[CountInput, ...] = ()  # every revision is kept
    external_results: tuple[ExternalResult, ...] = ()
    questions: tuple[Question, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    verification_plans: tuple[VerificationPlan, ...] = ()
    runs: tuple[AnalysisRun, ...] = ()
    uses: tuple[ResultUse, ...] = ()
    claims: tuple[EvidenceClaim, ...] = ()
    interventions: tuple[Intervention, ...] = ()
    experiment_plans: tuple[ExperimentPlan, ...] = ()
    experiment_executions: tuple[ExperimentExecution, ...] = ()
    control_plans: tuple[ControlPlan, ...] = ()
    requests: tuple[PendingRequest, ...] = ()
    log: tuple[CommitEntry, ...] = ()
    guide: GuideState = GuideState()
    declarations: tuple[Declaration, ...] = ()  # every version is kept
    sources: tuple[DataSource, ...] = ()
    question_versions: tuple[Question, ...] = ()  # earlier versions of the questions
    asked: tuple[AskMemory, ...] = ()


Item = TypeVar("Item")


def find(items: tuple[Item, ...], item_id: str | None) -> Item | None:
    """The record with this id, or its latest revision when the collection keeps every revision."""
    found = [item for item in items if getattr(item, "id", None) == item_id]
    return found[-1] if found else None


def use_of(state: ProjectState, run_ref: str, question_ref: str) -> ResultUse | None:
    return next((use for use in state.uses if use.run_ref == run_ref and use.question_ref == question_ref), None)


def declared(state: ProjectState, kind: str, subject: str) -> Declaration | None:
    return next((item for item in reversed(state.declarations) if item.kind == kind and item.subject == subject
                 and not item.superseded), None)


def primary_ctq(state: ProjectState) -> CTQ | None:
    ref = state.guide.primary_ctq_ref
    return find(state.ctqs, ref) if ref is not None else (state.ctqs[0] if state.ctqs else None)


def improvement_direction(state: ProjectState) -> Declaration | None:
    ctq = primary_ctq(state)
    return next((item for item in reversed(state.declarations) if not item.superseded
                 and (item.kind, item.subject) == ("requirement", "objective")
                 and (item.ctq_ref == (ctq.id if ctq else None) or
                      (item.ctq_ref is None and ctq == next(iter(state.ctqs), None)))), None)


def quantitative_target(state: ProjectState) -> Requirement | None:
    ctq = primary_ctq(state)
    if ctq is None:
        return None
    scope = declared(state, "problem", "scope")
    for item in reversed(current_requirements(state)):
        matches = item.ctq_ref == ctq.id if item.ctq_ref else ctq.column is not None and item.column == ctq.column
        if item.kind != "improvement_target" or item.target is None or not matches:
            continue
        if item.population_ref and (not scope or item.population_ref != scope.id):
            continue
        if scope and scope.version > 1 and item.population_ref is None:
            continue
        if item.definition_revision not in (None, ctq.definition_revision):
            continue
        if item.basis != "relative_change" and item.unit and ctq.unit and item.unit != ctq.unit:
            continue
        return item
    return None


def current_requirements(state: ProjectState) -> tuple[Requirement, ...]:
    latest = {item.id: item for item in state.requirements}
    return tuple(latest.values())


def structure_fact(state: ProjectState, kind: StructureKind, columns: tuple[str, ...] | list[str],
                   dataset_revision: str | None, question_ref: str | None = None) -> StructureFact | None:
    """The user's latest confirmation in the same scope: same data and same columns, or the same question."""
    for fact in reversed(state.structure_facts):
        if fact.kind != kind or fact.dataset_revision != dataset_revision:
            continue
        if set(fact.columns) == set(columns) or (question_ref is not None and fact.question_ref == question_ref):
            return fact
    return None


def confirmation_key(kind: str, columns: tuple[str, ...] | list[str], dataset_revision: str | None) -> str:
    return f"confirm|{kind}|{','.join(sorted(columns))}|{dataset_revision}"


def baseline_ready(baseline: Baseline) -> bool:
    """A baseline leaves Measure only with its variability assessed by a control chart on a declared time order."""
    return (baseline.status == "measured" and not baseline.process_changes
            and baseline.variability.status in ("no_signal_in_rules", "signal_in_rules"))


def memory_key(requirement: str, subject: str, revisions: tuple[str, ...] | list[str] = ()) -> str:
    return "|".join([requirement.strip(), subject.strip(), *sorted(revisions)])


def active_source(state: ProjectState) -> DataSource | None:
    """The one analytical dataset in use: the latest source registered on the dataset loaded now."""
    return next((item for item in reversed(state.sources)
                 if item.ref == "dataset" and item.revision == state.dataset_revision), None)


def new_project(project_id: str) -> ProjectState:
    return ProjectState(project_id=project_id)
