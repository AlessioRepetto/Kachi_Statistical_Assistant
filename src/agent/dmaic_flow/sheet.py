"""The project sheet of the guided path: a few fields the model fills in place of a catalogue of operations.

The fields are those of PROPOSTA_SCHEDA_E_STATI_20261124/PIANO_DI_LAVORO/01_RIFERIMENTO_SCHEDA.md. This module defines
them, builds the schema offered at the stage reached and translates each field into the operations that already exist;
`commit` stays the only writer and checks words, numbers and references. Nothing here reads the turn or the model.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field as Constraint
from pydantic import TypeAdapter, ValidationError

from src.agent.conversation_actions import quoted_request
from src.agent.dmaic_flow import guide
from src.agent.dmaic_flow.commit import Quote, Text
from src.agent.dmaic_flow.state import (
    EventKind, ImprovementDirection, Phase, ProjectState, QuestionType, Record, Stage, StructureKind, TargetBasis,
    primary_ctq,
)

TOOL = "fill_project_sheet"
CONTROLS = ("this_message_only", "stop_project")
MIN_QUOTE = 4
MAX_REASON = 160
NO_MINIMUM = frozenset({"target", "specification", "reference_value", "declared_counts"})
DESCRIPTION = (
    "Records in the project what the user's message establishes. Fill only the fields the message supports; leave the "
    "others out or set them to null. quote: the user's exact words from the current message that state that field (at least a few "
    "characters, copied, not paraphrased). The application answers with one receipt per field: recorded, "
    "already_recorded or refused with the reason. Report to the user only what a receipt says is recorded. You never "
    "record results, outcomes of a verification or things carried out: the application writes them from the "
    "calculations and from the user's buttons. To correct a field, send it again with the user's new words.")
# Properties the schema cannot impose (user decision of 24 November, an addition to the Reference): said in words.
LIMIT_NEEDED = "At least one of lsl and usl is needed."
RULE_NEEDED = "Give definition, or unknown true when the user cannot say the rule."
FIRST_QUESTION_WORDS = "Needed for the first question: the user's words that ask it."
COLLECTION = "collection"
EARLY_CAUSE, EARLY_SOLUTION = "early_cause", "early_solution"
Direction = Literal["a_greater", "a_less", "different", "positive", "negative"]
Choice = Literal["chosen", "declined"]


class Refused(Exception):
    """A field not translated: a code and one English sentence for the model."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(code)
        self.code, self.reason = code, reason[:MAX_REASON]


# ------------------------------------------------------------------------------------------------ the fields
class ThisMessageOnly(Record):
    value: Literal["wait", "explain_only", "consultation"]
    quote: Quote


class Quoted(Record):
    quote: Quote


class DeclaredPhase(Record):
    phase: Phase
    quote: Quote


class Measure(Record):
    title: Text
    column: Text | None = None
    unit: Text | None = None
    quote: Quote


class MeasureRule(Record):
    definition: Text | None = Constraint(default=None, description=RULE_NEEDED)
    unknown: bool | None = Constraint(default=None, description=RULE_NEEDED)
    quote: Quote


class DirectionField(Record):
    direction: ImprovementDirection
    quote: Quote


class Target(Record):
    value: float
    unit: Text
    basis: TargetBasis
    quote: Quote


class Specification(Record):
    lsl: float | None = Constraint(default=None, description=LIMIT_NEEDED)
    usl: float | None = Constraint(default=None, description=LIMIT_NEEDED)
    unit: Text | None = None
    quote: Quote


class ReferenceValue(Record):
    value: float
    unit: Text | None = None
    quote: Quote


class Reliability(Record):
    value: Literal["adequate", "inadequate", "external_study", "not_verified"]
    quote: Quote


class DataCollection(Record):
    coverage: Literal["all_cases", "sample", "unknown"]
    selection: Text | None = None
    quote: Quote


class DataStructure(Record):
    kind: StructureKind
    value: bool
    columns: list[Text] = []
    quote: Quote


class CountGroup(Record):
    label: Text
    events: int
    total: int


class DeclaredCounts(Record):
    event: Text
    event_kind: EventKind
    unit: Text
    groups: list[CountGroup] = Constraint(min_length=1)
    quote: Quote


class ProcessChange(Record):
    date: Text
    configuration: Text
    quote: Quote


class QuestionField(Record):
    text: Text
    types: list[QuestionType] = Constraint(min_length=1)
    response: Text | None = None
    groups: list[Text] = []
    population: Text | None = None
    unit_or_event: Text | None = None
    quote: Quote | None = Constraint(default=None, description=FIRST_QUESTION_WORDS)


class ExplorationImpossible(Record):
    reason: Text
    quote: Quote


class HypothesisItem(Record):
    mechanism: Text
    prediction: Text
    alternatives: list[Text] = Constraint(min_length=1)
    quote: Quote | None = None


class Plan(Record):
    methods: list[Text] = Constraint(min_length=1)
    factors: list[Text]
    groups: list[Text] = []
    direction: Direction | None = None
    source: Text | None = None
    hypothesis: Text | None = None


class ChoiceField(Record):
    value: Choice
    quote: Quote


class Field(Record):
    """One row of the table of the fields (Reference §2)."""

    name: str
    since: Stage
    model: type[Record]
    many: bool = False
    quote: Literal["required", "optional", "none"] = "required"


FIELDS: tuple[Field, ...] = (
    Field(name="this_message_only", since="D1", model=ThisMessageOnly),
    Field(name="stop_project", since="D1", model=Quoted),
    Field(name="declared_phase", since="D1", model=DeclaredPhase),
    Field(name="effect", since="D1", model=Quoted),
    Field(name="population", since="D1", model=Quoted),
    Field(name="measure", since="D1", model=Measure),
    Field(name="measure_rule", since="D1", model=MeasureRule),
    Field(name="direction", since="D1", model=DirectionField),
    Field(name="target", since="D1", model=Target),
    Field(name="specification", since="D1", model=Specification),
    Field(name="reference_value", since="D1", model=ReferenceValue),
    Field(name="reliability", since="D1", model=Reliability),
    Field(name="data_collection", since="D1", model=DataCollection),
    Field(name="data_structure", since="D1", model=DataStructure),
    Field(name="declared_counts", since="D1", model=DeclaredCounts),
    Field(name="process_change", since="D1", model=ProcessChange),
    Field(name="question", since="D1", model=QuestionField, quote="optional"),
    Field(name="early_cause", since="D1", model=Quoted),
    Field(name="early_solution", since="D1", model=Quoted),
    Field(name="note", since="D1", model=Quoted),
    Field(name="unavailable", since="D1", model=Quoted),
    Field(name="exploration_impossible", since="A1", model=ExplorationImpossible),
    Field(name="hypotheses", since="A1", model=HypothesisItem, many=True, quote="optional"),
    Field(name="plan", since="A1", model=Plan, quote="none"),
    Field(name="fmea_choice", since="A2", model=ChoiceField),
    Field(name="doe_choice", since="A3", model=ChoiceField),
    Field(name="doe_data_absent", since="A3", model=Quoted),
)
BY_NAME = {item.name: item for item in FIELDS}
_FIRST = ("this_message_only", "stop_project", "declared_phase", EARLY_CAUSE, EARLY_SOLUTION, "effect", "population")
# Reference §3: the order of the table, with the early cause and solution just before the effect.
ORDER: tuple[str, ...] = (*_FIRST, *(item.name for item in FIELDS if item.name not in _FIRST))


# ------------------------------------------------------------------------------------------------ the schema
def exposed(position: guide.Position) -> tuple[str, ...]:
    """The fields of the stage reached and of the earlier ones; all of them at an exit of Analyze."""
    if position.outcome is not None or position.stage is None:
        return ORDER
    reached = guide.STAGES.index(position.stage)
    return tuple(name for name in ORDER if guide.STAGES.index(BY_NAME[name].since) <= reached)


def _inline(node: Any, defs: dict | None = None, *, names: bool = False) -> Any:
    """The schema with every `$ref` replaced by its definition, without `$defs` and the generated titles."""
    if isinstance(node, list):
        return [_inline(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if defs is None:
        defs = node.get("$defs", {})
    if names:  # the keys of `properties` are the names of the properties, never keywords
        return {key: _inline(value, defs) for key, value in node.items()}
    if "$ref" in node:
        return _inline(defs[node["$ref"].rsplit("/", 1)[-1]], defs)
    return {key: _inline(value, defs, names=key == "properties") for key, value in node.items()
            if key != "$defs" and not (key == "title" and isinstance(value, str))}


def tool(position: guide.Position) -> dict[str, Any]:
    allowed = exposed(position)
    properties = {}
    for item in FIELDS:
        if item.name not in allowed:
            continue
        schema = _inline(item.model.model_json_schema())
        field = {"type": "array", "minItems": 1, "items": schema} if item.many else schema
        properties[item.name] = {"anyOf": [field, {"type": "null"}]}
    return {"type": "function", "function": {"name": TOOL, "description": DESCRIPTION, "parameters": {
        "type": "object", "properties": properties, "additionalProperties": False}}}


# ------------------------------------------------------------------------------------------------ validation
def _adapter(item: Field) -> TypeAdapter:
    return TypeAdapter(Annotated[list[item.model], Constraint(min_length=1)] if item.many else item.model)


ADAPTERS = {item.name: _adapter(item) for item in FIELDS}


def _without_absent(model: type[Record], raw: Any) -> Any:
    """An optional property sent as null, or as an empty text, counts as not sent (user decision of 24 November: a
    model often fills every property of a tool); the required ones are checked as they are."""
    if not isinstance(raw, dict):
        return raw
    optional = {key for key, info in model.model_fields.items() if not info.is_required()}
    return {key: value for key, value in raw.items()
            if not (key in optional and (value is None or (isinstance(value, str) and not value.strip())))}


def validate(name: str, raw: Any) -> Any:
    """The value of one field, or `Refused` with the first error as «field.property: message»."""
    item = BY_NAME.get(name)
    if item is None:
        raise Refused("unknown_field", f"{name} is not a field of the sheet.")
    if item.many and isinstance(raw, list):
        raw = [_without_absent(item.model, entry) for entry in raw]
    elif not item.many:
        raw = _without_absent(item.model, raw)
    try:
        value = ADAPTERS[name].validate_python(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join([name, *(str(part) for part in first["loc"] if not isinstance(part, int))])
        raise Refused("invalid_field", f"{where}: {first['msg']}") from None
    for entry in value if item.many else [value]:
        quote = getattr(entry, "quote", None)
        if item.quote == "required" and name not in NO_MINIMUM and len("".join((quote or "").split())) < MIN_QUOTE:
            raise Refused("quote_too_short", f"{name}.quote: copy the user's words that state it.")
    return value


def blank(name: str, raw: Any) -> bool:
    """A field whose required quote is an empty text: the model had nothing to quote (sentinel of 24 November)."""
    item = BY_NAME.get(name)
    return (item is not None and item.quote == "required" and not item.many and isinstance(raw, dict)
            and isinstance(raw.get("quote"), str) and not raw["quote"].strip())


# ------------------------------------------------------------------------------------------------ translation
def _norm(text: str | None) -> str:
    return " ".join((text or "").strip().strip("\"'«»“”‘’").lower().split())


def _declaration(kind: str, subject: str, value: str, quote: str | None) -> dict[str, Any]:
    return {"op": "record_declaration", "kind": kind, "subject": subject, "value": value, "quote": quote}


def _hypothesis_for_plan(state: ProjectState, ref: str | None):
    if ref is not None:
        return next((item for item in guide.relevant_hypotheses(state) if item.id == ref), None)
    waiting = [item for item in guide.relevant_hypotheses(state)
               if guide.awaits_outcome(state, item) and guide.plan_of(state, item) is None]
    return waiting[-1] if waiting else None


def translate(name: str, value: Any, state: ProjectState, position: guide.Position, *,
              message: str = "") -> list[dict[str, Any]]:
    """The existing operations of one field (Reference §4). The refusals decided here come before the commit; every
    other check (words in the message, numbers in the words, references) is the commit's."""
    ctq, question = primary_ctq(state), guide.primary_question(state)

    def measure_first() -> None:
        if ctq is None:
            raise Refused("measure_first", f"Record the measure before its {name.replace('_', ' ')}.")

    def question_first() -> None:
        if question is None:
            raise Refused("question_first", "Record the question for Analyze first.")

    if name == "this_message_only":
        return [_declaration("wait", "turn", value.value, value.quote)]
    if name == "stop_project":
        return [{"op": "guide_control", "action": "stop", "quote": value.quote}]
    if name == "declared_phase":
        return [{"op": "set_phase", "phase": value.phase, "quote": value.quote}]
    if name == "effect":
        taken = {_norm(item.provenance.quote) for item in state.declarations if item.kind == "hypothesis"
                 and item.subject in (EARLY_CAUSE, EARLY_SOLUTION) and not item.superseded}
        if _norm(value.quote) in taken:
            raise Refused("effect_is_a_cause_or_solution",
                          "These words state a cause or a remedy: record the observable effect instead.")
        return [{"op": "record_define_fact", "field": "observed_effect", "quote": value.quote}]
    if name == "population":
        return [{"op": "record_define_fact", "field": "affected_population", "quote": value.quote}]
    if name == "measure":
        if ctq is None:
            return [{"op": "declare_ctq", "title": value.title, "column": value.column, "unit": value.unit,
                     "quote": value.quote}]
        if value.column is None or value.column == ctq.column:
            return [{"op": "revise_ctq", "ctq_id": ctq.id, "title": value.title, "unit": value.unit,
                     "quote": value.quote}]
        return [{"op": "declare_ctq", "title": value.title, "column": value.column, "unit": value.unit,
                 "quote": value.quote, "label": "m"},
                {"op": "set_primary", "ctq_ref": "m", "quote": value.quote}]
    if name == "measure_rule":
        measure_first()
        if value.definition is not None:
            return [{"op": "revise_ctq", "ctq_id": ctq.id, "definition": value.definition, "quote": value.quote}]
        if not value.unknown:
            raise Refused("rule_or_unknown", "Give the definition of the measure, or unknown when the user cannot "
                                             "say the rule.")
        return [_declaration("measure", "rule", "unknown", value.quote)]
    if name == "direction":
        return [{"op": "record_define_fact", "field": "improvement_direction", "direction": value.direction,
                 "quote": value.quote, "ctq_ref": ctq.id if ctq else None}]
    if name == "target":
        measure_first()
        return [{"op": "record_target", "target": value.value, "basis": value.basis, "unit": value.unit,
                 "ctq_ref": ctq.id, "quote": value.quote}]
    if name == "specification":
        measure_first()
        if value.lsl is None and value.usl is None:
            raise Refused("limit_missing", LIMIT_NEEDED)
        return [{"op": "declare_requirement", "kind": "specification", "ctq_ref": ctq.id, "column": ctq.column,
                 "lsl": value.lsl, "usl": value.usl, "unit": value.unit, "quote": value.quote}]
    if name == "reference_value":
        measure_first()
        return [{"op": "declare_requirement", "kind": "reference", "ctq_ref": ctq.id, "column": ctq.column,
                 "target": value.value, "unit": value.unit, "quote": value.quote}]
    if name == "reliability":
        return [_declaration("measure", guide.RELIABILITY, value.value, value.quote)]
    if name == "data_collection":
        coverage = value.coverage + (": " + value.selection if value.selection else "")
        return [_declaration("data_structure", COLLECTION, coverage, value.quote)]
    if name == "data_structure":
        return [{"op": "confirm_structure", "kind": value.kind, "value": value.value, "columns": list(value.columns),
                 "quote": value.quote}]
    if name == "declared_counts":
        return [{"op": "declare_counts", "event": value.event, "event_kind": value.event_kind, "unit": value.unit,
                 "groups": [item.model_dump() for item in value.groups], "quote": value.quote}]
    if name == "process_change":
        baseline = next((item for item in reversed(state.baselines) if ctq and item.ctq_ref == ctq.id), None)
        if baseline is None:
            raise Refused("baseline_first", "There is no baseline of the measure to change yet.")
        return [{"op": "record_process_change", "baseline_id": baseline.id, "date": value.date,
                 "configuration": value.configuration, "quote": value.quote}]
    if name == "question":
        if question is None and not value.quote:
            raise Refused("question_needs_user_words", FIRST_QUESTION_WORDS)
        operation = {"op": "select_question", "text": value.text, "question_types": list(value.types),
                     "response": value.response or (ctq.column if ctq else None), "population": value.population,
                     "unit_or_event": value.unit_or_event, "ctq_ref": ctq.id if ctq else None}
        if value.groups:
            operation["groups"] = list(value.groups)
        if question is not None:
            operation["question_ref"] = question.id
        else:
            operation["original_request"] = value.quote
        return [operation]
    if name in (EARLY_CAUSE, EARLY_SOLUTION):
        return [_declaration("hypothesis", name, value.quote, value.quote)]
    if name == "note":
        return [{"op": "record_define_fact", "field": "context_note", "quote": value.quote}]
    if name == "unavailable":
        if quoted_request(value.quote, message) is None:
            raise Refused("quote_not_in_message", "The user's words were not found in the current message.")
        if position.focus is None:
            raise Refused("nothing_open", "No requirement is open now.")
        return []
    if name == "exploration_impossible":
        return [_declaration("decision", guide.EXPLORATION, value.reason, value.quote)]
    if name == "hypotheses":
        question_first()
        if any(not item.alternatives for item in value):
            raise Refused("alternative_missing", "Each hypothesis needs at least one alternative explanation.")
        return [{"op": "add_hypothesis", "mechanism": item.mechanism, "prediction": item.prediction,
                 "alternatives": list(item.alternatives), "question_ref": question.id, "quote": item.quote}
                for item in value]
    if name == "plan":
        question_first()
        if question.response is None:
            raise Refused("response_missing", "The question has no response yet: complete the question first.")
        hypothesis = _hypothesis_for_plan(state, value.hypothesis)
        if hypothesis is None:
            raise Refused("hypothesis_missing", "No hypothesis of the question waits for this plan.")
        return [{"op": "add_verification_plan",
                 "design": ", ".join(value.methods) + " of " + question.response + " by " + ", ".join(value.factors),
                 "hypothesis_ref": hypothesis.id, "question_ref": question.id, "capabilities": list(value.methods),
                 "response": question.response, "factors": list(value.factors),
                 "groups": list(value.groups or question.groups), "direction": value.direction,
                 "source_ref": value.source or "dataset"}]
    if name == "fmea_choice":
        return [_declaration("decision", guide.FMEA, value.value, value.quote)]
    if name == "doe_choice":
        return [_declaration("decision", guide.DOE, value.value, value.quote)]
    if name == "doe_data_absent":
        return [_declaration("unavailability", guide.DOE_DATA, "absent", value.quote)]
    raise Refused("unknown_field", f"{name} is not a field of the sheet.")


# ------------------------------------------------------------------------------------------------ what the guide asks
CONDITION_FIELDS: dict[str, list[str]] = {
    "D1.effect": ["effect"], "D1.scope": ["population"], "D2.ctq": ["measure"],
    "D2.objective": ["direction", "target"], "M1.definition": ["measure", "measure_rule"], "M1.unit": ["measure"],
    "M1.reliability": ["reliability"], "M2.source": ["measure"], "M2.column": ["measure"], "M2.data_check": [],
    "M2.collection": ["measure_rule", "reliability", "data_collection"], "M3.target": ["target"],
    "M3.question": ["question", "data_structure", "reference_value"],
    "M3.question_conditions": ["question", "data_structure", "reference_value"],
    "A1.exploration": ["exploration_impossible"], "A2.hypothesis": ["hypotheses", "plan"],
    "A2.plan": ["hypotheses", "plan"], "A2.priority": ["fmea_choice"],
    "A3.verification": ["doe_choice", "doe_data_absent"],
}


def fill_with(position: guide.Position) -> dict[str, list[str]]:
    """The fields that meet each open requirement (Reference §5); `unavailable` for the requirement in focus."""
    allowed = exposed(position)
    found = {item.id: list(CONDITION_FIELDS[item.id]) for item in position.conditions
             if item.status not in guide.PASSING and item.id in CONDITION_FIELDS}
    if position.focus is not None:
        found[position.focus] = [*found.get(position.focus, []), "unavailable"]
    return {key: [name for name in names if name in allowed] for key, names in found.items()}
