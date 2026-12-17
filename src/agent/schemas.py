from __future__ import annotations

import math
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Provenance(str, Enum):
    """Where a context fact comes from; an inferred candidate is never a user-confirmed execution argument."""

    USER_EXPLICIT = "USER_EXPLICIT"
    RESOLVED_REFERENCE = "RESOLVED_REFERENCE"
    INFERRED_FROM_METADATA = "INFERRED_FROM_METADATA"
    VALIDATED_EVIDENCE = "VALIDATED_EVIDENCE"


class RequestType(str, Enum):
    CAPABILITY_HELP = "capability_help"
    ANALYSIS_REQUEST = "analysis_request"
    APPLICATION_ACTION = "application_action"
    UNSUPPORTED = "unsupported"


class WorkflowStatus(str, Enum):
    OK = "OK"
    NEEDS_USER_INPUT = "NEEDS_USER_INPUT"
    UNSUPPORTED = "UNSUPPORTED"
    BLOCKED = "BLOCKED"
    SYSTEM_ERROR = "SYSTEM_ERROR"


class IssueCode(str, Enum):
    NO_DATASET = "NO_DATASET"
    DATASET_AMBIGUOUS = "DATASET_AMBIGUOUS"
    EMPTY_DATASET = "EMPTY_DATASET"
    NO_COLUMNS = "NO_COLUMNS"
    DUPLICATE_COLUMNS = "DUPLICATE_COLUMNS"
    TOO_FEW_ROWS = "TOO_FEW_ROWS"
    NO_NUMERIC_COLUMNS = "NO_NUMERIC_COLUMNS"
    MISSING_PARAMETER = "MISSING_PARAMETER"
    INVALID_PARAMETER = "INVALID_PARAMETER"
    MISSING_COLUMN = "MISSING_COLUMN"
    WRONG_TYPE = "WRONG_TYPE"
    INSUFFICIENT_VALID_VALUES = "INSUFFICIENT_VALID_VALUES"
    CONSTANT_COLUMN = "CONSTANT_COLUMN"
    NEGATIVE_COUNTS = "NEGATIVE_COUNTS"
    NON_POSITIVE_TOTAL = "NON_POSITIVE_TOTAL"
    AMBIGUOUS_CAPABILITY = "AMBIGUOUS_CAPABILITY"
    UNKNOWN_CAPABILITY = "UNKNOWN_CAPABILITY"
    UNSUPPORTED_REQUEST = "UNSUPPORTED_REQUEST"
    DOC_TOPIC_IN_ANALYSIS = "DOC_TOPIC_IN_ANALYSIS"
    CLASSIFICATION_UNAVAILABLE = "CLASSIFICATION_UNAVAILABLE"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    RESULT_CONTRACT_VIOLATION = "RESULT_CONTRACT_VIOLATION"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    MISSING_VALUES = "MISSING_VALUES"
    EXCLUDED_ROWS = "EXCLUDED_ROWS"
    EXCLUDED_VALUES = "EXCLUDED_VALUES"
    DATA_QUALITY = "DATA_QUALITY"
    TRUNCATED_SAMPLE = "TRUNCATED_SAMPLE"
    GOAL_UNCLEAR = "GOAL_UNCLEAR"
    METHOD_NOT_AVAILABLE = "METHOD_NOT_AVAILABLE"
    INVALID_PLAN = "INVALID_PLAN"
    PLAN_UNAVAILABLE = "PLAN_UNAVAILABLE"
    INFORMATION_NEEDED = "INFORMATION_NEEDED"
    STEP_SKIPPED = "STEP_SKIPPED"
    PARTIAL_PLAN = "PARTIAL_PLAN"
    NO_TABLE = "NO_TABLE"
    TABLE_AMBIGUOUS = "TABLE_AMBIGUOUS"
    INVALID_TABLE = "INVALID_TABLE"
    GROUP_NOT_FOUND = "GROUP_NOT_FOUND"
    ORDER_AMBIGUOUS = "ORDER_AMBIGUOUS"
    NOT_ESTIMABLE = "NOT_ESTIMABLE"
    INVALID_COUNTS = "INVALID_COUNTS"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    REFERENCE_UNRESOLVED = "REFERENCE_UNRESOLVED"
    UNKNOWN_ACTION = "UNKNOWN_ACTION"
    INVALID_ACTION = "INVALID_ACTION"
    ACTION_NOT_EXPLICIT = "ACTION_NOT_EXPLICIT"
    NON_FINITE = "NON_FINITE"
    UNSUITABLE_VARIABLE = "UNSUITABLE_VARIABLE"
    METHOD_CAUTION = "METHOD_CAUTION"
    PLAN_LIMIT = "PLAN_LIMIT"
    CRITERION_NEEDED = "CRITERION_NEEDED"
    # an analysis of the Statistical Assessment that reads columns or a population other than those of the question
    # asked (plan A, B, D, G, block 2, second review, V2): an error of the request, never a limit of the data
    NOT_PERTINENT = "NOT_PERTINENT"
    ROLE_NEEDED = "ROLE_NEEDED"


class Issue(BaseModel):
    code: IssueCode
    field: str | None = None
    step_id: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


def issue_status(code: IssueCode) -> WorkflowStatus:
    if code in {IssueCode.UNKNOWN_CAPABILITY, IssueCode.UNSUPPORTED_REQUEST, IssueCode.METHOD_NOT_AVAILABLE,
                IssueCode.UNKNOWN_ACTION}:
        return WorkflowStatus.UNSUPPORTED
    if code in {IssueCode.DOC_TOPIC_IN_ANALYSIS, IssueCode.INVALID_PLAN, IssueCode.ACTION_NOT_EXPLICIT}:
        return WorkflowStatus.BLOCKED
    if code in {IssueCode.CLASSIFICATION_UNAVAILABLE, IssueCode.PLAN_UNAVAILABLE, IssueCode.EXECUTION_ERROR,
                IssueCode.RESULT_CONTRACT_VIOLATION, IssueCode.INTERNAL_ERROR}:
        return WorkflowStatus.SYSTEM_ERROR
    if code in {IssueCode.MISSING_VALUES, IssueCode.EXCLUDED_ROWS, IssueCode.EXCLUDED_VALUES,
                IssueCode.DATA_QUALITY, IssueCode.TRUNCATED_SAMPLE, IssueCode.STEP_SKIPPED,
                IssueCode.PARTIAL_PLAN, IssueCode.METHOD_CAUTION}:
        return WorkflowStatus.OK
    return WorkflowStatus.NEEDS_USER_INPUT


class Relevance(str, Enum):
    IN_SCOPE = "IN_SCOPE"
    IN_SCOPE_BUT_UNCLEAR = "IN_SCOPE_BUT_UNCLEAR"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class Ordering(str, Enum):
    UNKNOWN = "unknown"
    CONFIRMED = "confirmed"
    ABSENT = "absent"
    ROW_ORDER = "row_order"


class DataStructure(str, Enum):
    """Structure of the observations as declared by the user (never inferred from the data)."""

    UNKNOWN = "unknown"
    INDIVIDUAL = "individual_measurements"
    SUBGROUPS = "rational_subgroups"
    DEFECTIVES = "defective_proportions"
    DEFECT_COUNTS = "defect_counts"


class ResponseMode(str, Enum):
    """What kind of answer the user asks for; Python uses it to filter the operations of the plan."""

    VISUAL = "visual"
    DESCRIPTIVE = "descriptive"
    INFERENTIAL = "inferential"
    MODELING = "modeling"
    UNSPECIFIED = "unspecified"


class EngagementMode(str, Enum):
    """What the user expects from the turn (independent of `ResponseMode`): orientation, analysis or a named execution."""

    GUIDE = "GUIDE"
    ANALYZE = "ANALYZE"
    EXECUTE = "EXECUTE"


class TurnRelation(str, Enum):
    """How the message relates to the work in progress (a proposal: Python verifies it against the pending request)."""

    NEW = "NEW"
    CONTINUE = "CONTINUE"
    APPROVE = "APPROVE"
    REFINE = "REFINE"
    CANCEL = "CANCEL"


class DmaicPhase(str, Enum):
    DEFINE = "Define"
    MEASURE = "Measure"
    ANALYZE = "Analyze"
    IMPROVE = "Improve"
    CONTROL = "Control"


class ContextReference(str, Enum):
    """How the current message refers to the structured session focus (a proposal; Python resolves it)."""

    NONE = "none"
    EXECUTE_DISCUSSED = "execute_discussed"
    RERUN_PREVIOUS = "rerun_previous"
    VARY_PREVIOUS = "vary_previous"
    ASK_ABOUT_PREVIOUS = "ask_about_previous"


class ArtifactSelector(BaseModel):
    """Typed reference to a session result; Python resolves it on the artifact store (the model never picks an id)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["latest", "latest_of_capability", "latest_of_category", "id", "all"]
    capability_id: str | None = Field(default=None, max_length=60)
    category: str | None = Field(default=None, max_length=40)
    artifact_id: str | None = Field(default=None, max_length=40)


class StepResolution(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    NEEDS_INFORMATION = "NEEDS_INFORMATION"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class PlanSupport(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    NONE = "none"
    PENDING = "pending"


def _clip_text(limit: int):
    """Accessory text is shortened instead of rejecting the whole structured output."""

    def clip(value):
        return value[:limit] if isinstance(value, str) else value

    return clip


def _clip_list(limit: int, item_limit: int = 200):
    def clip(value):
        if not isinstance(value, list):
            return value
        return [item[:item_limit] if isinstance(item, str) else item for item in value[:limit]]

    return clip


class RequestInterpretation(BaseModel):
    """Structured, untrusted semantic reading of the request; it never selects a tool.

    Field roles (remediation D1): safety/conditioning fields stay fail-closed (request_type, relevance, target_variables,
    explicit_operations, explicit_method_other, ordering, order_column, data_structure, proposed_arguments, action_id,
    action_arguments, dataset_ref, continues_pending, capability_candidates); engagement_mode, dmaic_phase and
    primary_outcome are proposals normalised or dropped by Python (see `engagement.py`), they authorise nothing; analytical_questions are proposed
    question ids, kept only if they exist in the approved knowledge (see `framing.py`) and never select an operation; accessory fields are normalised
    deterministically (analysis_goal and ambiguities are descriptive text, help_topic_ids/knowledge_ids/capability_id
    only select help sources and are discarded in an analysis request)."""

    model_config = ConfigDict(extra="forbid")

    request_type: RequestType
    relevance: Relevance = Relevance.IN_SCOPE
    analysis_goal: str | None = Field(default=None, max_length=300)
    target_variables: list[str] = Field(default_factory=list, max_length=5)
    explicit_operations: list[str] = Field(default_factory=list, max_length=5)
    explicit_method_other: str | None = Field(default=None, max_length=80)
    direct_operations: list[str] = Field(default_factory=list, max_length=5)
    response_mode: ResponseMode = ResponseMode.UNSPECIFIED
    ordering: Ordering = Ordering.UNKNOWN
    order_column: str | None = Field(default=None, max_length=120)
    data_structure: DataStructure = DataStructure.UNKNOWN
    ambiguities: list[str] = Field(default_factory=list, max_length=3)
    proposed_arguments: dict[str, Any] = Field(default_factory=dict)
    action_id: str | None = Field(default=None, max_length=60)
    action_arguments: dict[str, Any] = Field(default_factory=dict)
    artifact_selector: ArtifactSelector | None = None
    context_reference: ContextReference = ContextReference.NONE
    dataset_ref: str | None = None
    continues_pending: bool = False
    turn_relation: TurnRelation = TurnRelation.NEW
    capability_id: str | None = None
    capability_candidates: list[str] = Field(default_factory=list, max_length=3)
    help_topic_ids: list[str] = Field(default_factory=list, max_length=3)
    knowledge_ids: list[str] = Field(default_factory=list, max_length=3)
    engagement_mode: EngagementMode | None = None
    dmaic_phase: DmaicPhase | None = None
    primary_outcome: str | None = Field(default=None, max_length=120)
    analytical_questions: list[str] = Field(default_factory=list, max_length=9)

    _clip_goal = field_validator("analysis_goal", mode="before")(_clip_text(300))
    _clip_outcome = field_validator("primary_outcome", mode="before")(_clip_text(120))
    _clip_method = field_validator("explicit_method_other", mode="before")(_clip_text(80))
    _clip_ambiguities = field_validator("ambiguities", mode="before")(_clip_list(3))
    _clip_topics = field_validator("help_topic_ids", "knowledge_ids", mode="before")(_clip_list(3, 60))
    _clip_questions = field_validator("analytical_questions", mode="before")(_clip_list(9, 60))

    @model_validator(mode="after")
    def bounded_candidates(self):
        ids = set(self.capability_candidates)
        if self.capability_id:
            ids.add(self.capability_id)
        if len(ids) > 3:
            raise ValueError("At most three candidate capabilities.")
        return self


class ProblemFrame(BaseModel):
    """Python-validated representation of the analytical problem (block 2). It lists questions, never capabilities,
    and authorises nothing: planning and every execution gate still run afterwards."""

    goal_summary: str | None = Field(default=None, max_length=300)
    dmaic_phase: DmaicPhase | None = None
    primary_outcome: str | None = Field(default=None, max_length=120)
    primary_outcome_source: str | None = None
    performance_criterion_status: Literal["unknown", "stated"] = "unknown"
    question_ids: list[str] = Field(default_factory=list, max_length=9)
    open_decisions: list[str] = Field(default_factory=list, max_length=8)
    candidate_variable_roles: dict[str, list[str]] = Field(default_factory=dict)
    broad: bool = False
    answered_question_ids: list[str] = Field(default_factory=list, max_length=9)
    advance: bool = False
    causal_claim_allowed: bool = False
    question_instances: list[dict[str, Any]] = Field(default_factory=list, max_length=9)
    criterion_subject: str | None = Field(default=None, max_length=200)

    @field_validator("causal_claim_allowed")
    @classmethod
    def never_causal(cls, value):
        if value:
            raise ValueError("An observational analysis does not authorize claims of causality.")
        return value


class PlanStepProposal(BaseModel):
    """Abstract, untrusted analytical step proposed by the planner."""

    model_config = ConfigDict(extra="forbid")

    step_id: str = Field(pattern=r"^[a-z0-9_]{1,24}$")
    operation: str = Field(max_length=60)
    purpose: str = Field(default="", max_length=200)
    variables: dict[str, Any] = Field(default_factory=dict)
    essential: bool = True
    condition: str | None = Field(default=None, max_length=60)
    depends_on: list[str] = Field(default_factory=list, max_length=4)
    expected_limits: str | None = Field(default=None, max_length=200)

    _clip_purpose = field_validator("purpose", "expected_limits", mode="before")(_clip_text(200))
    _clip_condition = field_validator("condition", mode="before")(_clip_text(60))


class AnalysisPlanProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal_id: str = Field(max_length=60)
    steps: list[PlanStepProposal] = Field(min_length=1, max_length=8)


class PlanStep(BaseModel):
    """Plan step after deterministic validation and resolution."""

    step_id: str
    operation: str
    purpose: str = ""
    essential: bool = True
    condition: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    expected_limits: str | None = None
    capability_id: str | None = None
    resolution: StepResolution = StepResolution.UNSUPPORTED
    reason: str | None = None
    condition_state: str | None = None
    variables: dict[str, Any] = Field(default_factory=dict)
    scope_columns: list[str] = Field(default_factory=list)
    summary: dict[str, Any] | None = None  # the summary table the step runs on (src/agent/summary_table.py)


class ResolvedPlan(BaseModel):
    plan_id: str
    version: int = 1
    goal_id: str
    support: PlanSupport = PlanSupport.PENDING
    steps: list[PlanStep] = Field(default_factory=list)

    def active_steps(self) -> list[PlanStep]:
        return [step for step in self.steps if step.resolution == StepResolution.SUPPORTED]

    def step(self, step_id: str) -> PlanStep | None:
        return next((step for step in self.steps if step.step_id == step_id), None)


MAX_ARGUMENT_KEYS = 16
MAX_ARGUMENT_TEXT = 200
MAX_ARGUMENT_LIST = 30
MAX_FACTOR_SPECS = 8
FACTOR_SPEC_KEYS = {"name", "low", "high"}


def _bounded_scalar(value) -> bool:
    if value is None or type(value) in {int, float, bool}:
        return True
    return type(value) is str and len(value) <= MAX_ARGUMENT_TEXT


def _factor_spec(item) -> bool:
    return (isinstance(item, dict) and set(item) == FACTOR_SPEC_KEYS
            and all(_bounded_scalar(value) and value is not None for value in item.values()))


def _bounded_arguments(arguments):
    """Memory intake accepts only bounded scalars, short name lists and typed DOE factor specifications."""
    if len(arguments) > MAX_ARGUMENT_KEYS:
        raise ValueError("The context contains too many parameters.")
    for value in arguments.values():
        columns = (isinstance(value, list) and len(value) <= MAX_ARGUMENT_LIST
                   and all(type(item) is str and len(item) <= MAX_ARGUMENT_TEXT for item in value))
        factors = (isinstance(value, list) and 0 < len(value) <= MAX_FACTOR_SPECS
                   and all(_factor_spec(item) for item in value))
        if not (_bounded_scalar(value) or columns or factors):
            raise ValueError("The context admits only bounded scalar parameters, column names or factor specifications.")
    return arguments


class PendingStep(BaseModel):
    """Bounded, untrusted snapshot of one abstract plan step."""

    model_config = ConfigDict(extra="ignore", strict=True, revalidate_instances="always")

    step_id: str = Field(pattern=r"^[a-z0-9_]{1,24}$")
    operation: str = Field(max_length=60)
    purpose: str = Field(default="", max_length=200)
    essential: bool = True
    condition: str | None = None
    depends_on: list[str] = Field(default_factory=list, max_length=4)
    arguments: dict[str, Any] = Field(default_factory=dict)
    variables: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments", "variables")
    @classmethod
    def bounded_argument_values(cls, arguments):
        return _bounded_arguments(arguments)


class PendingRequest(BaseModel):
    """Session-local untrusted proposal; never an execution approval or evidence."""

    model_config = ConfigDict(extra="ignore", strict=True, revalidate_instances="always")

    schema_version: int = 4
    capability_id: str | None = None
    capability_candidates: list[str] = Field(default_factory=list, max_length=3)
    proposed_arguments: dict[str, Any] = Field(default_factory=dict)
    collected_arguments: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    awaiting: Literal["capability", "goal", "dataset", "dataset_fix", "parameters", "table", "confirmation", "approval"]
    dataset_ref: str | None = None
    dataset_fingerprint: str | None = None
    turns_waiting: int = Field(default=0, ge=0)
    goal_id: str | None = None
    analysis_goal: str | None = Field(default=None, max_length=300)
    target_variables: list[str] = Field(default_factory=list, max_length=5)
    explicit_operations: list[str] = Field(default_factory=list, max_length=5)
    direct_operations: list[str] = Field(default_factory=list, max_length=5)
    response_mode: str = "unspecified"
    ordering: str = "unknown"
    order_column: str | None = Field(default=None, max_length=120)
    data_structure: str = "unknown"
    project_id: str | None = Field(default=None, max_length=40)
    offer_id: str | None = Field(default=None, max_length=40)
    clarification_id: str | None = Field(default=None, max_length=40)
    task_revision: int = Field(default=1, ge=1)
    engagement_mode: str | None = Field(default=None, max_length=20)
    expected_fields: list[str] = Field(default_factory=list, max_length=12)
    plan_id: str | None = None
    plan_steps: list[PendingStep] = Field(default_factory=list, max_length=5)
    awaiting_step_id: str | None = None
    question_ids: list[str] = Field(default_factory=list, max_length=9)
    table_revisions: dict[str, str] = Field(default_factory=dict, max_length=5)

    @field_validator("table_revisions")
    @classmethod
    def bounded_table_revisions(cls, revisions):
        for reference, revision in revisions.items():
            if not reference or len(reference) > 200 or not revision or len(revision) > 128:
                raise ValueError("Table reference or revision out of bounds.")
        return revisions

    @field_validator("proposed_arguments", "collected_arguments")
    @classmethod
    def bounded_argument_values(cls, arguments):
        return _bounded_arguments(arguments)


class ValidationResult(BaseModel):
    errors: list[Issue] = Field(default_factory=list)
    warnings: list[Issue] = Field(default_factory=list)
    information: list[str] = Field(default_factory=list)
    approved_arguments: dict[str, Any] = Field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return not self.errors


class AgentToolResult(BaseModel):
    """LLM-facing result. `artifacts` holds native local objects and is never dumped or sent to a model."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    capability_id: str
    status: Literal["success"] = "success"
    key_metrics: dict[str, Any] = Field(default_factory=dict)
    tables_as_records: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    null_reasons: dict[str, str] = Field(default_factory=dict)
    deterministic_interpretation: str
    artifacts: dict[str, Any] = Field(default_factory=dict, exclude=True)


# ---------------------------------------------------------------- reliability contracts: criteria, questions, route,
# requirements and the provider-facing semantic proposal. Derived fields (coverage, availability, route availability,
# requirement states) are computed by Python and never accepted from a model output.
ROLE_NAMES = ("response", "group", "predictors", "before", "after", "factors", "order", "event")
CONSTRAINT_KEYS = ("alpha", "alternative", "ordering", "order_column", "data_structure", "row_filter_condition")
SPECIAL_FACT_NAMES = ("primary_outcome", "dmaic_phase", "ordering", "order_column", "data_structure",
                      "criterion_kind", "criterion_direction", "criterion_unit")
MAX_QUESTION_INSTANCES = 9
MAX_ROLE_BINDINGS = 12


class Estimand(str, Enum):
    DATA_QUALITY = "DATA_QUALITY"
    NUMERIC_DISTRIBUTION = "NUMERIC_DISTRIBUTION"
    NORMALITY_ASSESSMENT = "NORMALITY_ASSESSMENT"
    CATEGORY_FREQUENCIES = "CATEGORY_FREQUENCIES"
    GROUP_MEAN_DIFFERENCE = "GROUP_MEAN_DIFFERENCE"
    GROUP_DISTRIBUTION_DIFFERENCE = "GROUP_DISTRIBUTION_DIFFERENCE"
    NUMERIC_ASSOCIATION = "NUMERIC_ASSOCIATION"
    MODEL_RELATIONSHIP = "MODEL_RELATIONSHIP"
    MEAN_VS_TARGET = "MEAN_VS_TARGET"
    SPECIFICATION_PERFORMANCE = "SPECIFICATION_PERFORMANCE"
    EVENT_PROPORTION = "EVENT_PROPORTION"
    THRESHOLD_EVENT = "THRESHOLD_EVENT"
    TEMPORAL_STABILITY = "TEMPORAL_STABILITY"
    PRIORITY_RANKING = "PRIORITY_RANKING"
    ACTION_READINESS = "ACTION_READINESS"
    UNSPECIFIED = "UNSPECIFIED"


class CriterionKind(str, Enum):
    MEAN_TARGET = "MEAN_TARGET"
    SPECIFICATION_LIMITS = "SPECIFICATION_LIMITS"
    PROPORTION_TARGET = "PROPORTION_TARGET"
    THRESHOLD_EVENT = "THRESHOLD_EVENT"
    BENCHMARK = "BENCHMARK"


class CriterionDirection(str, Enum):
    BELOW = "BELOW"
    AT_OR_BELOW = "AT_OR_BELOW"
    ABOVE = "ABOVE"
    AT_OR_ABOVE = "AT_OR_ABOVE"
    TWO_SIDED = "TWO_SIDED"
    UNKNOWN = "UNKNOWN"


def _finite_number(value: Any) -> bool:
    return type(value) in {int, float} and math.isfinite(value)


class PerformanceCriterion(BaseModel):
    """A performance criterion tied to its subject, scope and meaning: a criterion on one variable never judges another."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    criterion_id: str = Field(max_length=40)
    subject: str = Field(max_length=200)
    kind: CriterionKind
    value: float | None = None
    upper_value: float | None = None
    direction: CriterionDirection = CriterionDirection.UNKNOWN
    unit: str | None = Field(default=None, max_length=40)
    source: Provenance = Provenance.USER_EXPLICIT
    scope_ref: str = Field(default="params", max_length=200)

    @field_validator("value", "upper_value", mode="before")
    @classmethod
    def finite_numbers(cls, value):
        if value is None:
            return None
        if not _finite_number(value):
            raise ValueError("The criterion value must be a finite number (not a boolean).")
        return float(value)

    @model_validator(mode="after")
    def coherent(self):
        if self.kind == CriterionKind.SPECIFICATION_LIMITS:
            if self.value is None and self.upper_value is None:
                raise ValueError("At least LSL or USL is required.")
            if self.value is not None and self.upper_value is not None and not self.value < self.upper_value:
                raise ValueError("LSL must be less than USL.")
            return self
        if self.value is None or self.upper_value is not None:
            raise ValueError("The criterion requires a single value.")
        if self.kind == CriterionKind.PROPORTION_TARGET and not 0 <= self.value <= 1:
            raise ValueError("A target proportion is between 0 and 1.")
        return self


def criterion_identity(subject: str, kind: CriterionKind, value: float | None, upper_value: float | None,
                       direction: CriterionDirection, unit: str | None, scope_ref: str) -> str:
    """Deterministic, Python-generated id of a criterion (same meaning, same id)."""
    import hashlib
    import json

    raw = json.dumps([subject, kind.value, value, upper_value, direction.value, unit, scope_ref], sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def make_criterion(subject: str, kind: CriterionKind, value: float | None = None, upper_value: float | None = None, *,
                   direction: CriterionDirection = CriterionDirection.UNKNOWN, unit: str | None = None,
                   source: Provenance = Provenance.USER_EXPLICIT, scope_ref: str = "params") -> PerformanceCriterion:
    return PerformanceCriterion(
        criterion_id=criterion_identity(subject, kind, None if value is None else float(value),
                                        None if upper_value is None else float(upper_value), direction, unit, scope_ref),
        subject=subject, kind=kind, value=value, upper_value=upper_value, direction=direction, unit=unit,
        source=source, scope_ref=scope_ref)


def _role_value_ok(name: str, value: Any) -> bool:
    if type(value) is str:
        return 0 < len(value) <= 200
    if isinstance(value, list):
        if name == "factors" and value and all(isinstance(item, dict) for item in value):
            return len(value) <= MAX_FACTOR_SPECS and all(_factor_spec(item) for item in value)
        return 0 < len(value) <= MAX_ARGUMENT_LIST and all(type(item) is str and 0 < len(item) <= 200 for item in value)
    return False


class AnalyticalQuestionInstance(BaseModel):
    """One analytical question of the project (kind + estimand + scope + roles + criteria). `coverage` and
    `evidence_availability` are computed from validated evidence by Python."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    question_id: str = Field(max_length=40)
    kind: str = Field(max_length=60)
    estimand: Estimand = Estimand.UNSPECIFIED
    input_scope: Literal["dataset", "table", "params", "unresolved"] = "unresolved"
    input_ref: str | None = Field(default=None, max_length=200)
    input_revision: str | None = Field(default=None, max_length=128)
    roles: dict[str, Any] = Field(default_factory=dict)
    criterion_ids: list[str] = Field(default_factory=list, max_length=3)
    constraints: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list, max_length=12)
    coverage: Literal["ANSWERED", "PARTIALLY_ANSWERED", "NOT_ASSESSED", "BLOCKED", "NOT_APPLICABLE"] = "NOT_ASSESSED"
    evidence_availability: Literal["AVAILABLE", "EVICTED", "STALE", "NONE"] = "NONE"

    @field_validator("roles")
    @classmethod
    def approved_roles(cls, roles):
        if len(roles) > MAX_ROLE_BINDINGS or any(name not in ROLE_NAMES or not _role_value_ok(name, value)
                                                 for name, value in roles.items()):
            raise ValueError("Roles not allowed or out of bounds.")
        return roles

    @field_validator("constraints")
    @classmethod
    def approved_constraints(cls, constraints):
        for key, value in constraints.items():
            if key not in CONSTRAINT_KEYS:
                raise ValueError("Constraint not allowed.")
            if key == "alpha" and not (_finite_number(value) and 0 < value < 1):
                raise ValueError("Invalid alpha.")
            if key == "ordering" and value not in {item.value for item in Ordering}:
                raise ValueError("Invalid ordering.")
            if key == "data_structure" and value not in {item.value for item in DataStructure}:
                raise ValueError("Invalid data_structure.")
            if key in {"alternative", "order_column", "row_filter_condition"} and not (
                    type(value) is str and len(value) <= 200):
                raise ValueError("Invalid text constraint.")
        return constraints

    @field_validator("evidence_refs")
    @classmethod
    def bounded_refs(cls, refs):
        if any(type(item) is not str or len(item) > 1000 for item in refs):
            raise ValueError("Invalid evidence reference.")
        return refs

    def semantic_key(self, criteria: dict[str, PerformanceCriterion] | None = None) -> str:
        """Deterministic identity: kind, estimand, input scope/ref/revision, roles by key (value order preserved),
        the effective criteria and the relevant constraints. Same kind with another meaning is another question."""
        import hashlib
        import json

        effective = sorted(json.dumps(criteria[item].model_dump(mode="json", exclude={"criterion_id", "source"}),
                                      sort_keys=True) if criteria and item in criteria else item
                           for item in self.criterion_ids)
        raw = json.dumps([self.kind, self.estimand.value, self.input_scope, self.input_ref, self.input_revision,
                          sorted(self.roles.items()), effective, sorted(self.constraints.items())],
                         sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class RequirementKind(str, Enum):
    GOAL = "GOAL"
    COLUMN = "COLUMN"
    ROLE = "ROLE"
    PARAMETER = "PARAMETER"
    DATASET = "DATASET"
    TABLE = "TABLE"
    ORDERING = "ORDERING"
    STRUCTURE = "STRUCTURE"
    CONFIRMATION = "CONFIRMATION"
    UNSUPPORTED_EXECUTION = "UNSUPPORTED_EXECUTION"


class RequirementState(str, Enum):
    MISSING = "MISSING"
    INVALID = "INVALID"
    AMBIGUOUS = "AMBIGUOUS"
    SATISFIED = "SATISFIED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNAVAILABLE = "UNAVAILABLE"


class RequirementCode(str, Enum):
    GOAL_MISSING = "goal_missing"
    ROLE_MISSING = "role_missing"
    ROLE_AMBIGUOUS = "role_ambiguous"
    CRITERION_MISSING = "criterion_missing"
    ORDERING_MISSING = "ordering_missing"
    STRUCTURE_MISSING = "structure_missing"
    INPUT_MISSING = "input_missing"
    INPUT_CHANGED = "input_changed"
    METHOD_UNAVAILABLE = "method_unavailable"
    CONFIRMATION_REQUIRED = "confirmation_required"
    REFERENCE_UNAVAILABLE = "reference_unavailable"


class Requirement(BaseModel):
    """What a question still needs (or no longer needs), derived from the contracts and the final reconciliation."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    requirement_id: str = Field(max_length=40)
    question_id: str = Field(max_length=40)
    step_ids: list[str] = Field(default_factory=list, max_length=5)
    kind: RequirementKind
    field: str = Field(max_length=120)
    state: RequirementState
    candidate_values: list[str] = Field(default_factory=list, max_length=12)
    reason_code: str = Field(max_length=60)

    @field_validator("candidate_values", mode="before")
    @classmethod
    def clip_candidates(cls, value):
        return [str(item)[:200] for item in value[:12]] if isinstance(value, list) else value

    @field_validator("reason_code")
    @classmethod
    def known_reason(cls, value):
        if value not in {item.value for item in RequirementCode} | {item.value for item in IssueCode}:
            raise ValueError("Requirement code not allowed.")
        return value


class Clarification(BaseModel):
    """The single active clarification: expected field/role, original engagement and already collected values."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    clarification_id: str = Field(max_length=40)
    requirement_ids: list[str] = Field(default_factory=list, max_length=12)
    primary_question_id: str | None = Field(default=None, max_length=40)
    expected_field: str | None = Field(default=None, max_length=120)
    expected_role: str | None = Field(default=None, max_length=40)
    input_revision: str | None = Field(default=None, max_length=128)
    correction_candidate: str | None = Field(default=None, max_length=200)
    scope_question_id: str | None = Field(default=None, max_length=40)
    engagement_mode: str | None = Field(default=None, max_length=20)
    collected: dict[str, Any] = Field(default_factory=dict)

    @field_validator("collected")
    @classmethod
    def bounded_collected(cls, value):
        return _bounded_arguments(value)


REASON_CODES = ("define_measure_and_success", "establish_baseline", "check_data_adequacy", "characterize_distribution",
                "compare_selected_groups", "explore_selected_association", "require_performance_criterion",
                "assess_temporal_variation", "validate_intervention_hypothesis", "monitor_sustained_performance",
                "prioritize_investigation", "explain_execution_gap")
ROUTE_AVAILABILITY = ("REGISTERED", "PARTIAL", "NOT_EXECUTABLE", "CONCEPTUAL")
ROUTE_RELATIONS = ("DECLARED_CURRENT", "SUGGESTED_CURRENT", "FUTURE", "CONTEXT")


class PhaseProposal(BaseModel):
    """One DMAIC phase proposed by the model: no state of completion, availability or conclusions."""

    model_config = ConfigDict(extra="forbid")

    phase: DmaicPhase
    reason_codes: list[str] = Field(min_length=1, max_length=3)
    question_kinds: list[str] = Field(default_factory=list, max_length=3)
    operation_ids: list[str] = Field(default_factory=list, max_length=3)


class MethodologicalRouteProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggested_current_phase: DmaicPhase | None = None
    phases: list[PhaseProposal] = Field(min_length=1, max_length=5)


class RoutePhase(BaseModel):
    """A validated phase of the route: `availability` and `relation_to_current_phase` are computed, never proposed."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    phase: DmaicPhase
    reason_codes: list[str] = Field(min_length=1, max_length=3)
    question_kinds: list[str] = Field(default_factory=list, max_length=3)
    operation_ids: list[str] = Field(default_factory=list, max_length=3)
    requirements: list[str] = Field(default_factory=list, max_length=4)
    availability: Literal["REGISTERED", "PARTIAL", "NOT_EXECUTABLE", "CONCEPTUAL"] = "CONCEPTUAL"
    relation_to_current_phase: Literal["DECLARED_CURRENT", "SUGGESTED_CURRENT", "FUTURE", "CONTEXT"] = "FUTURE"


class MethodologicalRoute(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    phases: list[RoutePhase] = Field(min_length=1, max_length=5)
    suggested_current_phase: DmaicPhase | None = None
    fallback: bool = False

    @model_validator(mode="after")
    def one_phase_each_in_order(self):
        order = [item.value for item in DmaicPhase]
        positions = [order.index(item.phase.value) for item in self.phases]
        if positions != sorted(set(positions)):
            raise ValueError("The DMAIC phases must be unique and in order.")
        return self


class ProblemRelation(str, Enum):
    CONTINUE_PROJECT = "CONTINUE_PROJECT"
    NEW_PROBLEM = "NEW_PROBLEM"
    UNSPECIFIED = "UNSPECIFIED"


class FactOrigin(str, Enum):
    CURRENT_MESSAGE = "CURRENT_MESSAGE"
    RESOLVED_REFERENCE = "RESOLVED_REFERENCE"
    CANDIDATE = "CANDIDATE"


class SemanticFact(BaseModel):
    """A value the interpreter reports. The origin is a claim: Python verifies provenance against the message."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(max_length=120)
    value: Any
    origin: FactOrigin = FactOrigin.CURRENT_MESSAGE
    role: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def approved_name_value_role(self):
        from src.agent.capability_registry import CAPABILITY_REGISTRY

        canonical = {spec.name for capability in CAPABILITY_REGISTRY.values() for spec in capability.parameters}
        if self.name not in canonical and self.name not in SPECIAL_FACT_NAMES:
            raise ValueError("Fact name not allowed.")
        _bounded_arguments({self.name: self.value})
        if self.role is not None and self.role not in ROLE_NAMES:
            raise ValueError("Role not allowed.")
        return self


class MethodUse(str, Enum):
    REQUESTED = "REQUESTED"
    DISCUSSED = "DISCUSSED"
    DECLINED = "DECLINED"
    CONDITIONAL = "CONDITIONAL"


class RequestForm(str, Enum):
    NAMED = "NAMED"
    DIRECT = "DIRECT"


class MethodMention(BaseModel):
    """A method the message mentions; only REQUESTED feeds explicit/direct operations (an explanation request does not)."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str | None = Field(default=None, max_length=60)
    other_method: str | None = Field(default=None, max_length=80)
    use: MethodUse = MethodUse.REQUESTED
    request_form: RequestForm = RequestForm.NAMED

    @model_validator(mode="after")
    def exactly_one(self):
        if (self.operation_id is None) == (self.other_method is None):
            raise ValueError("Indicate exactly one of operation_id and other_method.")
        return self


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["GUIDE_TOPIC", "KNOWLEDGE_CONCEPT", "CAPABILITY"]
    id: str = Field(max_length=60)


class HelpSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[SourceRef] = Field(default_factory=list, max_length=3)


class ActionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str = Field(max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    artifact_selector: ArtifactSelector | None = None


class SemanticTurnProposal(BaseModel):
    """Provider-facing, compact and untrusted reading of one message. It contains no approval, completion, evidence
    or status field; `normalize_semantic_turn` maps it onto the internal `RequestInterpretation`."""

    model_config = ConfigDict(extra="forbid")

    request_type: RequestType
    relevance: Relevance = Relevance.IN_SCOPE
    engagement_mode: EngagementMode | None = None
    turn_relation: TurnRelation = TurnRelation.NEW
    problem_relation: ProblemRelation = ProblemRelation.UNSPECIFIED
    response_mode: ResponseMode = ResponseMode.UNSPECIFIED
    goal_summary: str | None = Field(default=None, max_length=300)
    target_variables: list[str] = Field(default_factory=list, max_length=5)
    facts: list[SemanticFact] = Field(default_factory=list, max_length=24)
    methods: list[MethodMention] = Field(default_factory=list, max_length=8)
    analytical_questions: list[str] = Field(default_factory=list, max_length=9)
    context_reference: ContextReference = ContextReference.NONE
    dataset_ref: str | None = None
    help_selection: HelpSelection | None = None
    action: ActionProposal | None = None
    ambiguities: list[str] = Field(default_factory=list, max_length=3)

    _clip_goal = field_validator("goal_summary", mode="before")(_clip_text(300))
    _clip_ambiguities = field_validator("ambiguities", mode="before")(_clip_list(3))
    _clip_questions = field_validator("analytical_questions", mode="before")(_clip_list(9, 60))
