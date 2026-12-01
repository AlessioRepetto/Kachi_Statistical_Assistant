"""Structured state of the conversational investigation (plan phase 6a).

It keeps problem, decision, outcome variable, criteria, hypotheses, completed checks and open questions beyond the
window of recent messages. Statements carry their provenance: a quote found in the user's current message makes them
USER_DECLARED, otherwise they are MODEL_PROPOSED. Checks (`CheckRef`) are created only by Python after a validated
result; a hypothesis becomes supported or not supported only with current validated evidence. Verified results of the
manual pages (`m1`, `m2`… assigned by Python) can be linked to a hypothesis but never change its status.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agent.capability_registry import get_capability
from src.agent.data_context import _normalized
from src.agent.evidence import input_scope_revision


UPDATE_INVESTIGATION = "update_investigation"
USER_DECLARED = "USER_DECLARED"
MODEL_PROPOSED = "MODEL_PROPOSED"
OPERATIONS = ("set_problem", "set_decision", "set_outcome_variable", "add_criterion", "add_hypothesis",
              "set_hypothesis_status", "add_open_question", "close_open_question")
PHASES = ("define", "measure", "analyze", "improve", "control")
PHASE_NAMES = {"define": "Define", "measure": "Measure", "analyze": "Analyze", "improve": "Improve",
               "control": "Control"}
STATUSES = ("open", "supported", "not_supported", "inconclusive")
OPERATION_KEYS = frozenset({"op", "text", "quote", "hypothesis_id", "question_id", "status", "evidence_refs", "column",
                            "phase"})
MAX_TEXT = 300
MAX_CRITERIA = 5
MAX_HYPOTHESES = 8
MAX_CHECKS = 25
MAX_OPEN_QUESTIONS = 10
MAX_OPERATIONS = 10
MAX_EVIDENCE_REFS = 10
MAX_PROMPT_CHARS = 4000
MAX_SUMMARY = 300
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

Provenance = Literal["USER_DECLARED", "MODEL_PROPOSED"]


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT)
    provenance: Provenance
    turn: int = Field(ge=0)


class OpenQuestion(Fact):
    id: str = Field(pattern=r"^q\d{1,4}$")


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^h\d{1,4}$")
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    provenance: Provenance
    status: Literal["open", "supported", "not_supported", "inconclusive"] = "open"
    evidence_keys: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)
    status_basis: Literal["none", "validated_evidence"] = "none"
    manual_keys: list[str] = Field(default_factory=list, max_length=MAX_EVIDENCE_REFS)  # links only, never a basis
    updated_turn: int = Field(default=0, ge=0)


class CheckRef(BaseModel):
    """A validated result of this session, recorded by Python only (never proposed by the model)."""

    model_config = ConfigDict(extra="forbid")

    ref: str = Field(pattern=r"^v\d{1,4}$")
    evidence_key: str
    capability_id: str = Field(max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = Field(default="", max_length=MAX_SUMMARY)
    turn: int = Field(ge=0)


class InvestigationState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem: Fact | None = None
    decision: Fact | None = None
    outcome_variable: Fact | None = None
    phase: Fact | None = None
    criteria: list[Fact] = Field(default_factory=list, max_length=MAX_CRITERIA)
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=MAX_HYPOTHESES)
    checks: list[CheckRef] = Field(default_factory=list, max_length=MAX_CHECKS)
    open_questions: list[OpenQuestion] = Field(default_factory=list, max_length=MAX_OPEN_QUESTIONS)
    next_hypothesis: int = 1
    next_check: int = 1
    next_question: int = 1
    manual_refs: dict[str, str] = Field(default_factory=dict)  # verified manual-page result key -> m1, m2…
    next_manual: int = 1

    def is_empty(self) -> bool:
        return not (self.problem or self.decision or self.outcome_variable or self.phase or self.criteria
                    or self.hypotheses or self.checks or self.open_questions)

    def refs_by_key(self) -> dict[str, str]:
        return {check.evidence_key: check.ref for check in self.checks}

    def hypothesis_links(self, turn: int) -> tuple[set[str], set[str]]:
        """Keys (validated evidence and manual results) linked to any hypothesis, and those linked to a hypothesis
        still open or inconclusive, or whose status changed in this turn or the previous one."""
        linked, focus = set(), set()
        for item in self.hypotheses:
            keys = {*item.evidence_keys, *item.manual_keys}
            linked |= keys
            if item.status in {"open", "inconclusive"} or item.updated_turn >= turn - 1:
                focus |= keys
        return linked, focus


def current_entry(store, key: str, revision: str | None, tables) -> dict | None:
    """The stored evidence entry when it is still valid for the current inputs, otherwise None."""
    entry = store.entry(key)
    if entry is None:
        return None
    capability = get_capability(entry["capability_id"])
    if capability is None:
        return None
    source = entry["scope"][6:] if capability.dataset_required and entry["scope"].startswith("table:") else None
    scope, current = input_scope_revision(capability, entry["arguments"], revision, tables, source)
    return entry if scope == entry["scope"] and current == entry["revision"] else None


def _short_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name, value in list(arguments.items())[:8]:
        if isinstance(value, str):
            value = value[:80]
        elif isinstance(value, list):
            value = [item[:80] if isinstance(item, str) else item for item in value[:6]]
        elif not isinstance(value, (int, float, bool)) and value is not None:
            value = json.dumps(value, ensure_ascii=False, default=str)[:80]
        result[str(name)[:40]] = value
    return result


def first_sentence(text: str | None) -> str:
    sentence = SENTENCE_END.split((text or "").strip())[0]
    return sentence if len(sentence) <= MAX_SUMMARY else sentence[:MAX_SUMMARY - 1].rsplit(" ", 1)[0] + "…"


def add_check(state: InvestigationState, evidence_key: str, capability_id: str, arguments: dict[str, Any],
              interpretation: str | None, turn: int) -> None:
    """Record one validated result as a completed check; the oldest checks leave first."""
    if any(check.evidence_key == evidence_key for check in state.checks):
        return
    state.checks = [*state.checks, CheckRef(ref=f"v{state.next_check}", evidence_key=evidence_key,
                                            capability_id=capability_id, arguments=_short_arguments(arguments),
                                            summary=first_sentence(interpretation), turn=turn)][-MAX_CHECKS:]
    state.next_check += 1


def manual_ref(state: InvestigationState, key: str) -> str:
    """Stable short reference of a verified manual-page result, assigned by Python."""
    if key not in state.manual_refs:
        state.manual_refs = {**state.manual_refs, key: f"m{state.next_manual}"}
        state.next_manual += 1
    return state.manual_refs[key]


def refresh(state: InvestigationState, is_current: Callable[[str], bool], columns: list[str],
            manual_keys: list[str] | tuple = ()) -> None:
    """Drop checks that are no longer current; a hypothesis left without its evidence becomes open again.
    Links to manual-page results stay only while the result is still verified (`manual_keys`).
    Declared facts stay, the outcome variable only while its column exists."""
    state.checks = [check for check in state.checks if is_current(check.evidence_key)]
    manual = set(manual_keys)
    state.manual_refs = {key: ref for key, ref in state.manual_refs.items() if key in manual}
    for hypothesis in state.hypotheses:
        kept = [key for key in hypothesis.evidence_keys if is_current(key)]
        if hypothesis.status_basis == "validated_evidence" and not kept:
            hypothesis.status, hypothesis.status_basis = "open", "none"
        hypothesis.evidence_keys = kept
        hypothesis.manual_keys = [key for key in hypothesis.manual_keys if key in manual]
    if state.outcome_variable is not None and state.outcome_variable.text not in set(columns):
        state.outcome_variable = None


def _provenance(quote: Any, message: str) -> str:
    return USER_DECLARED if isinstance(quote, str) and _normalized(quote) and _normalized(quote) in message \
        else MODEL_PROPOSED


def _text(item: dict) -> str | None:
    text = item.get("text")
    return text.strip() if isinstance(text, str) and text.strip() and len(text.strip()) <= MAX_TEXT else None


def _same(text: str, other: str) -> bool:
    return _normalized(text) == _normalized(other)


def _apply(state: InvestigationState, item: Any, message: str, columns: set[str], turn: int,
           is_current: Callable[[str], bool]) -> tuple[dict | None, str | None]:
    """Apply one operation in place; return (accepted outcome, None) or (None, reason)."""
    if not isinstance(item, dict) or set(item) - OPERATION_KEYS or item.get("op") not in OPERATIONS:
        return None, "invalid operation"
    op = item["op"]
    if item.get("quote") is not None and (not isinstance(item["quote"], str) or len(item["quote"]) > MAX_TEXT):
        return None, "invalid quote"
    provenance = _provenance(item.get("quote"), message)
    if op == "set_phase":
        phase = item.get("phase")
        if phase not in PHASES:
            return None, "phase not allowed"
        current = state.phase
        if current is not None and current.provenance == USER_DECLARED and provenance == MODEL_PROPOSED:
            if current.text != phase:
                return None, "already declared by the user"
            # the same phase proposed again keeps the user's declaration
            return {"op": op, "phase": phase, "provenance": USER_DECLARED}, None
        state.phase = Fact(text=phase, provenance=provenance, turn=turn)
        return {"op": op, "phase": phase, "provenance": provenance}, None
    if op in {"set_problem", "set_decision"}:
        text = _text(item)
        if text is None:
            return None, "text missing or too long"
        field = "problem" if op == "set_problem" else "decision"
        current = getattr(state, field)
        if current is not None and current.provenance == USER_DECLARED and provenance == MODEL_PROPOSED:
            return None, "already declared by the user"
        setattr(state, field, Fact(text=text, provenance=provenance, turn=turn))
        return {"op": op, "provenance": provenance}, None
    if op == "set_outcome_variable":
        column = item.get("column")
        if not isinstance(column, str) or column not in columns:
            return None, "nonexistent column"
        current = state.outcome_variable
        if current is not None and current.provenance == USER_DECLARED and provenance == MODEL_PROPOSED:
            return None, "already declared by the user"
        state.outcome_variable = Fact(text=column, provenance=provenance, turn=turn)
        return {"op": op, "column": column, "provenance": provenance}, None
    if op in {"add_criterion", "add_open_question", "add_hypothesis"}:
        text = _text(item)
        if text is None:
            return None, "text missing or too long"
        items, limit = {"add_criterion": (state.criteria, MAX_CRITERIA),
                        "add_open_question": (state.open_questions, MAX_OPEN_QUESTIONS),
                        "add_hypothesis": (state.hypotheses, MAX_HYPOTHESES)}[op]
        if any(_same(text, existing.text) for existing in items):
            return None, "already present"
        if len(items) >= limit:
            return None, "limit reached"
        if op == "add_criterion":
            state.criteria = [*state.criteria, Fact(text=text, provenance=provenance, turn=turn)]
            return {"op": op, "provenance": provenance}, None
        if op == "add_open_question":
            question = OpenQuestion(id=f"q{state.next_question}", text=text, provenance=provenance, turn=turn)
            state.open_questions, state.next_question = [*state.open_questions, question], state.next_question + 1
            return {"op": op, "question_id": question.id, "provenance": provenance}, None
        hypothesis = Hypothesis(id=f"h{state.next_hypothesis}", text=text, provenance=provenance)
        state.hypotheses, state.next_hypothesis = [*state.hypotheses, hypothesis], state.next_hypothesis + 1
        return {"op": op, "hypothesis_id": hypothesis.id, "provenance": provenance}, None
    if op == "close_open_question":
        if not any(question.id == item.get("question_id") for question in state.open_questions):
            return None, "nonexistent question"
        state.open_questions = [question for question in state.open_questions if question.id != item["question_id"]]
        return {"op": op, "question_id": item["question_id"]}, None
    hypothesis = next((entry for entry in state.hypotheses if entry.id == item.get("hypothesis_id")), None)
    if hypothesis is None:
        return None, "nonexistent hypothesis"
    status, refs = item.get("status"), item.get("evidence_refs") or []
    if status not in STATUSES:
        return None, "status not allowed"
    if (not isinstance(refs, list) or len(refs) > MAX_EVIDENCE_REFS
            or any(not isinstance(ref, str) for ref in refs)):
        return None, "invalid references"
    by_ref = {check.ref: check.evidence_key for check in state.checks}
    by_manual = {ref: key for key, ref in state.manual_refs.items()}
    manual = list(dict.fromkeys(by_manual[ref] for ref in refs if ref in by_manual))
    keys = list(dict.fromkeys(by_ref.get(ref) for ref in refs if ref not in by_manual))
    if any(key is None or not is_current(key) for key in keys):
        return None, "evidence nonexistent or no longer valid"
    if status in {"supported", "not_supported"} and not keys:
        # A manual-page result is not revalidated: only a validated execution of the assistant settles a hypothesis.
        return None, ("a manual-page result is not enough: a current validated result is needed"
                      if manual else "a current validated result is needed")
    hypothesis.status = status
    hypothesis.evidence_keys = [] if status == "open" else keys
    hypothesis.status_basis = "validated_evidence" if hypothesis.evidence_keys else "none"
    hypothesis.manual_keys = manual
    hypothesis.updated_turn = turn
    return {"op": op, "hypothesis_id": hypothesis.id, "status": status,
            **({"manual_refs": [state.manual_refs[key] for key in manual]} if manual else {})}, None


def update_investigation(state: InvestigationState, arguments: Any, prompt: str, columns: list[str], turn: int,
                         is_current: Callable[[str], bool]) -> tuple[list[dict], list[dict]]:
    """Validate and apply the investigation updates proposed by the model.

    The proposal is untrusted. Each operation is checked on its own and
    applied only if valid; invalid ones are refused with a reason for the
    trace and never shown to the user. A quote found in the user's current
    message makes a statement USER_DECLARED, otherwise MODEL_PROPOSED; a
    model proposal never replaces a statement declared by the user. The
    outcome variable must be an existing column. A hypothesis becomes
    supported or not supported only with references to checks whose
    evidence is still current. Nothing is executed.
    """
    if (not isinstance(arguments, dict) or set(arguments) != {"operations"}
            or not isinstance(arguments["operations"], list)):
        return [], [{"op": None, "reason": "invalid call"}]
    message, known = _normalized(prompt), set(columns)
    accepted, rejected = [], []
    for index, item in enumerate(arguments["operations"]):
        outcome, reason = ((None, "too many operations in one call") if index >= MAX_OPERATIONS
                           else _apply(state, item, message, known, turn, is_current))
        if outcome is None:
            rejected.append({"op": item.get("op") if isinstance(item, dict) and isinstance(item.get("op"), str)
                             and item["op"] in OPERATIONS else None, "reason": reason})
        else:
            accepted.append(outcome)
    return accepted, rejected


INVESTIGATION_GUIDANCE = """Updates the state of the current investigation, which remains available beyond the recent messages.
Operations (op): set_problem, set_decision (the decision the user has to make), set_outcome_variable (column:
existing column),
add_criterion (success or judgment criterion), add_hypothesis, set_hypothesis_status
(hypothesis_id, status open/supported/not_supported/inconclusive, evidence_refs), add_open_question,
close_open_question (question_id). For what the user declares put their words, copied verbatim from the
current message, in quote; without an exact quote the item remains a proposal of the assistant. supported and
not_supported require evidence_refs of the current checks (ref v1, v2… in investigation.checks or in
current_evidence): the checks are recorded by the application after each validated result, not by you. In evidence_refs
you can also cite the results of the manual pages (ref m1, m2… in manual_results) to link them to the hypothesis: they
are not revalidated and alone are not enough for supported or not_supported. It runs no analysis and does not replace the parameters
of the tools. Invalid operations are discarded; the outcome is returned by the application."""


def update_investigation_tool() -> dict[str, Any]:
    """Native schema of the non-analytical `update_investigation` tool.

    The tool lets the model keep the investigation state: problem, decision,
    outcome variable, criteria, hypotheses with their status and open
    questions. It performs no calculation and authorises nothing: Python
    validates every operation, assigns identifiers and provenance, and accepts
    a supported or not supported status only with current validated evidence;
    verified manual-page results can be linked but never settle a status.
    Returns only the function schema; nothing runs here.
    """
    text = {"type": "string", "maxLength": MAX_TEXT}
    operation = {"type": "object", "properties": {
        "op": {"enum": list(OPERATIONS)},
        "text": {**text, "description": "The content in brief (problem, decision, criterion, hypothesis or question)."},
        "quote": {**text, "description": "The user's words, copied verbatim from the current message, that state this "
                                         "very item; leave it out when they did not state it."},
        "column": {"type": "string", "maxLength": 200, "description": "Only for set_outcome_variable."},
        "hypothesis_id": {"type": "string", "maxLength": 10, "description": "Only for set_hypothesis_status."},
        "status": {"enum": list(STATUSES), "description": "Only for set_hypothesis_status."},
        "evidence_refs": {"type": "array", "items": {"type": "string", "maxLength": 10},
                          "maxItems": MAX_EVIDENCE_REFS,
                          "description": "Refs of the current checks (v…) or of the manual-page results (m…)."},
        "question_id": {"type": "string", "maxLength": 10, "description": "Only for close_open_question."}},
        "required": ["op"], "additionalProperties": False}
    return {"type": "function", "function": {"name": UPDATE_INVESTIGATION, "description": INVESTIGATION_GUIDANCE,
            "parameters": {"type": "object", "properties": {
                "operations": {"type": "array", "items": operation, "minItems": 1, "maxItems": MAX_OPERATIONS}},
                "required": ["operations"], "additionalProperties": False}}}


# ---------------------------------------------------------------- views

def _fact(fact: Fact | None, limit: int) -> dict | None:
    return None if fact is None else {"text": fact.text[:limit], "provenance": fact.provenance, "turn": fact.turn}


def _view(state: InvestigationState, *, text_limit: int, checks: int | None, summary: int | None,
          arguments: bool) -> dict[str, Any]:
    refs = state.refs_by_key()
    shown = state.checks if checks is None else state.checks[max(len(state.checks) - checks, 0):]
    view = {
        "phase": _fact(state.phase, text_limit),
        "problem": _fact(state.problem, text_limit), "decision": _fact(state.decision, text_limit),
        "outcome_variable": _fact(state.outcome_variable, text_limit),
        "criteria": [_fact(item, text_limit) for item in state.criteria],
        "hypotheses": [{"id": item.id, "text": item.text[:text_limit], "provenance": item.provenance,
                        "status": item.status, "status_basis": item.status_basis,
                        "evidence_refs": [refs[key] for key in item.evidence_keys if key in refs],
                        **({"manual_refs": [state.manual_refs[key] for key in item.manual_keys
                                            if key in state.manual_refs]} if item.manual_keys else {})}
                       for item in state.hypotheses],
        "checks": [{"ref": item.ref, "capability_id": item.capability_id, "turn": item.turn,
                    **({"arguments": item.arguments} if arguments else {}),
                    **({"summary": item.summary[:summary]} if summary else {})} for item in shown],
        "open_questions": [{"id": item.id, **_fact(item, text_limit)} for item in state.open_questions],
    }
    return {key: value for key, value in view.items() if value}


REDUCTIONS = (
    {"text_limit": MAX_TEXT, "checks": None, "summary": MAX_SUMMARY, "arguments": False},
    {"text_limit": MAX_TEXT, "checks": 10, "summary": 120, "arguments": False},
    {"text_limit": 150, "checks": 5, "summary": 80, "arguments": False},
    {"text_limit": 80, "checks": 5, "summary": None, "arguments": False},
    {"text_limit": 60, "checks": 0, "summary": None, "arguments": False},
)


def _size(view: dict) -> int:
    return len(json.dumps(view, ensure_ascii=False))


def prompt_view(state: InvestigationState | None, max_chars: int = MAX_PROMPT_CHARS) -> dict[str, Any] | None:
    """Bounded view for the model, with provenance labels; deterministic reduction above `max_chars`
    (check arguments, then older checks and summaries, then shorter texts)."""
    if state is None or state.is_empty():
        return None
    view = _view(state, text_limit=MAX_TEXT, checks=None, summary=MAX_SUMMARY, arguments=True)
    if _size(view) <= max_chars:
        return view
    for reduction in REDUCTIONS:
        view = {**_view(state, **reduction), "truncated": True}
        if _size(view) <= max_chars:
            break
    return view


PROVENANCE_LABELS = {USER_DECLARED: "source: user", MODEL_PROPOSED: "source: assistant, to be confirmed"}
STATUS_LABELS = {"open": "to be verified", "supported": "supported by the validated results",
                 "not_supported": "not supported by the validated results", "inconclusive": "inconclusive"}
MAX_PANEL_CHECKS = 8
def phase_snapshot(state: InvestigationState) -> tuple[str, str] | None:
    return (state.phase.text, state.phase.provenance) if state.phase is not None else None


def proposed_phase(before: tuple[str, str] | None, state: InvestigationState) -> str | None:
    """The name of the phase the assistant proposed in this turn, for the fixed line that tells the user; None when the
    phase is unchanged since `before`, declared by the user or absent."""
    after = phase_snapshot(state)
    if after is None or after[1] != MODEL_PROPOSED or after == before:
        return None
    return PHASE_NAMES[after[0]]


def readable_lines(state: InvestigationState | None) -> list[str]:
    """English lines for the “Current investigation” panel: no identifiers, enum values or evidence references."""
    if state is None or state.is_empty():
        return []
    lines = []
    if state.phase is not None:
        lines.append(f"DMAIC phase: {PHASE_NAMES[state.phase.text]} ({PROVENANCE_LABELS[state.phase.provenance]}).")
    for label, fact in (("Problem", state.problem), ("Decision to be made", state.decision),
                        ("Variable of interest", state.outcome_variable)):
        if fact is not None:
            lines.append(f"{label}: {fact.text} ({PROVENANCE_LABELS[fact.provenance]}).")
    lines += [f"Criterion: {item.text} ({PROVENANCE_LABELS[item.provenance]})." for item in state.criteria]
    for item in state.hypotheses:
        basis = ", based on the checks performed" if item.status_basis == "validated_evidence" else ""
        count = len(item.manual_keys)
        manual = (f"; linked to {count} manual-page {'result' if count == 1 else 'results'}"
                  if count else "")
        lines.append(f"Hypothesis: {item.text} — {STATUS_LABELS[item.status]}{basis}{manual} "
                     f"({PROVENANCE_LABELS[item.provenance]}).")
    if state.checks:
        shown = state.checks[-MAX_PANEL_CHECKS:]
        names = [(get_capability(check.capability_id).name if get_capability(check.capability_id) else "Analysis")
                 + (f": {check.summary}" if check.summary else "") for check in shown]
        more = len(state.checks) - len(shown)
        lines.append("Checks performed" + (f" (the last {len(shown)} of {len(state.checks)})" if more else "") + ":")
        lines += [f"  - {name}" for name in names]
    lines += [f"Open question: {item.text} ({PROVENANCE_LABELS[item.provenance]})." for item in state.open_questions]
    return lines
