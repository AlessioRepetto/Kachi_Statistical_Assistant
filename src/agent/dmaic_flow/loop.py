"""One turn of the project mode: an explicit LangGraph loop with a budget, a stop on no progress and the shared gates.

receive → relevance filter → (step → act)* → close → answer. Each step is one call of the model, which reads the last
outcome and chooses the next action or answers; every action passes the admission and the shared validation and
execution, one calculation at a time, with the data fixed for the whole turn. The loop ends when the model answers,
when the choices, calculations or model calls of the turn are used up (the calls of the closing checks are reserved),
or when the same action is refused again for the same reason with no new facts. Nothing here writes the project
state: `commit` does, and records a run only as an event of the program.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from src.agent import summary_table
from src.agent.app_texts import localized
from src.agent.capability_registry import get_capability
from src.agent.column_fit import column_types
from src.agent.consistency import capability_facts, fact_for_model, merged
from src.agent.counted_label import MAX_BUTTONS as MAX_LABEL_BUTTONS
from src.agent.counted_label import levels as label_levels
from src.agent.conversation import (
    BLOCKED, FINISH, LABEL_FIELDS, LANGUAGE_LINE, MANUAL_VIEW_KEYS, READING_CAPABILITIES, READING_CONSEQUENCES,
    READING_REMINDER, _calls, _clean_prose, _current_evidence, _describe, _invoke, _manual_for_model, _record_checks, _result_for_model,
    _result_lines, _result_warnings, _session, _text, _with_grounding, _with_provenance, calculation_key,
    known_over_declared, language_of_turn, with_known_language,
)
from src.agent.conversation_actions import CHAT_ACTIONS, action_tools, cancelled_notice, quoted_request, report_turn
from src.agent.conversation_recovery import MODEL_FAILED, PRETRANSLATED, guide_fallback
from src.agent.conversation_tools import CONSULT, calls_to_plan, declared_language, select_tools
from src.agent.data_context import RECORD_FACTS, keep_notes, record_facts, record_facts_tool
from src.agent.dmaic_flow import guide, guide_events, guide_texts, prompts, sheet, stage_graph
from src.agent.dmaic_flow.admission import (
    ALLOWED, QUESTIONS, Proposal, admit, admit_existing, declared_counts, execute_admitted,
)
from src.agent.dmaic_flow.answer import checked, equivalence_possible, read_project_answer, reading_needed
from src.agent.dmaic_flow.commit import (
    CommitContext, LinkResult, RecentMessage, commit, confirm_by_button, dataset_changed, link_experiment, link_fmea,
    delivered_question, message_ref, record_run, remember_shown, request_confirmation, table_changed,
    withdraw_confirmations,
    is_define_operation, write_project_update,
)
from src.agent.dmaic_flow.manifest import MANIFEST
from src.agent.dmaic_flow.notes import phase_line, project_notes
from src.agent.dmaic_flow.panel import define_fact_lines, define_facts, phase_objectives, project_view
from src.agent.dmaic_flow.state import AnalysisRun, ProjectState, find, memory_key, new_project
from src.agent.investigation import current_entry, manual_ref, prompt_view, refresh
from src.agent.manual_results import scan_report
from src.agent.method_gaps import unavailable_methods
from src.agent.note_texts import english
from src.agent.proposal_check import PREPARE, prepared_calls, read_proposal, wants_proposal
from src.agent.numeric_anchors import unanchored_parameters
from src.agent.hypothesis_direction import direction_statement, unconfirmed_directions
from src.agent.schemas import IssueCode, WorkflowStatus
from src.agent.scope_guard import check_scope
from src.agent.session_support import register_table
from src.agent.structured_inputs import TableEntry, table_revision
from src.agent.validation import dataset_fingerprint

# Budget of one turn (user decision of 30 October, initial values: revised only after the measure, by the user).
MAX_CALCULATIONS = 6
MAX_CHOICES = 6
MAX_CALLS = 12
# Calls kept for the end of the turn: control reading, one rewrite and its reading.
CLOSING_CHECKS = 3
# Two nodes per step plus the fixed ones: the explicit limit is never the brake, the budget is.
RECURSION_LIMIT = 2 * MAX_CHOICES + 10
MAX_REFUSED = 100
MAX_PREPARED = 5  # calls of the second call after an answer without calculations, as for a proposal of the conversation
PROJECT_KEY = "dmaic_project"
# On the guided path the model writes with the project sheet; the tests written with update_project switch this on.
ACCEPT_UPDATE_PROJECT_ON_GUIDED_PATH = False
UPDATE_NOT_ON_GUIDED_PATH = "This tool is not available on the guided path: use fill_project_sheet."
SHEET_NOTE = "Only recorded fields are in the project. Correct the refused ones once, or go on."
MODE_KEY = "agent_mode"
HELD_DIRECTION = "The one-sided test waiting for this answer would check that {statement}."
LABEL_NOTE = ("The application asks the user which value of the column to count, with one button per value under your "
              "answer (labelled “Count …”, in English): do not choose the value yourself and do not try this "
              "calculation again with another value.")
PAGE_FMEA_KEY = "fmea_template"  # the table filled in on the FMEA page (page 12): a copy until the user links it
PAGE_FMEA_REF = "page_12"
PAGE_DOE_KEY = "doe_page_file"  # the file uploaded on the DOE page (page 13), kept there: {"frame", "name"}
PAGE_DOE_REF = "page_13"
PAGE_DOE_REVISION = "page_13_revision"  # in the meta of the copy: the revision of the page's file it was made from
PAGE_DOE_COPY = "doe_page_copy"
PROPOSAL_MEMORY = "proposal"  # a proposal cancelled with its button, remembered by calculation and data revisions
GUIDE_NOTE = ("The application asks the user, who answers with the buttons labelled “Yes” and “No” (in English) under "
              "your answer; do not ask it again and do not record the answer yourself.")


def proposal_subject(name: str, args: dict) -> str:
    """The object a cancelled proposal is remembered by: the calculation and its arguments, never the wording."""
    return json.dumps(calculation_key(name, args), sort_keys=True, ensure_ascii=False, default=str)


def question_identity(item: dict) -> str:
    """What a Yes/No button answers: the request (`request_key`), the kind of choice, its object, the revisions it was
    asked on and the calculations it holds. Two designs with the same factors keep different identities (their tables
    and revisions differ)."""
    guide_item = item.get("guide") or {}
    raw = {"request_key": item["request_key"], "kind": guide_item.get("kind") or item["kind"],
           "question": item.get("question"), "subject": guide_item.get("subject"), "ref": guide_item.get("ref"),
           "revisions": sorted(guide_item.get("revisions") or []), "columns": item.get("columns"),
           "counts": item.get("counts"), "yes_value": item.get("yes_value"),
           "held": [proposal_subject(call["name"], call["args"]) for call in item.get("calls") or []]}
    return hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def proposal_reads(item: dict) -> set[str] | None:
    """The inputs a proposal waiting for its button reads, from the structured roles: the dataset, the parameters of
    the capability whose kind is a table reference, the table of an experiment named in the project's fields and the
    source the admission found. Never a value that only happens to equal a reference (a column named like a table).
    None when the capability is not known: the proposal is then treated as reading everything."""
    capability = get_capability(item.get("name"))
    if capability is None:
        return None
    args, fields = item.get("args") or {}, item.get("fields") or {}
    found = {"dataset"}
    found.update(args[spec.name] for spec in capability.parameters
                 if spec.kind == "table_ref" and isinstance(args.get(spec.name), str))
    for value in (fields.get("_doe_table"), item.get("source")):
        if isinstance(value, str) and value:
            found.add(value)
    return found


def page_fmea(page) -> TableEntry | None:
    """The FMEA table of page 12 as the guide reads it: identity and revision, never linked here. The blank form the
    page creates on its first opening is not a table filled in: at least one failure mode must be written."""
    frame = page.get(PAGE_FMEA_KEY) if hasattr(page, "get") else None
    if frame is None or not hasattr(frame, "empty") or frame.empty:
        return None
    modes = frame["failure_mode"] if "failure_mode" in frame.columns else None
    if modes is None or not modes.fillna("").astype(str).str.strip().ne("").any():
        return None
    return TableEntry(ref=PAGE_FMEA_REF, kind="fmea", label="FMEA (page 12)", frame=frame, meta={},
                      revision=table_revision(frame, {}))


def page_doe(page) -> TableEntry | None:
    """The DOE file kept by page 13 (risk R4): identity and revision; a copy enters the assistant's tables only on Yes.
    The revision covers the file's name with its data: the question names the file, so the same data under another
    name is another question, and a Yes copies only the file it named."""
    kept = page.get(PAGE_DOE_KEY) if hasattr(page, "get") else None
    frame = kept.get("frame") if isinstance(kept, dict) else None
    if frame is None or not hasattr(frame, "empty") or frame.empty:
        return None
    name = kept.get("name") or "file"
    return TableEntry(ref=PAGE_DOE_REF, kind="doe", label=f"DOE (page 13, {name})", frame=frame,
                      meta={}, revision=table_revision(frame, {"file_name": name}))


def page_doe_copied(tables, entry: TableEntry) -> TableEntry | None:
    """The copy of that file among the assistant's DOE tables, at the same revision of the page."""
    return next((item for item in tables.of_kind("doe") if (item.meta or {}).get(PAGE_DOE_REVISION) == entry.revision),
                None)


DOE_BRANCH_SHUT = frozenset({"not_chosen", "declined", "data_declared_absent", "data_linked"})


def page_question_due(kind: str, position) -> bool:
    """The question on a page's file belongs to the stage of its branch (decisions 2 and 3 of 18 November): the table
    of the FMEA page at the hypotheses (A2), the file of the DOE page in the verification (A3) with the DOE branch
    open; never during a Stop."""
    if position.stopped:
        return False
    if kind == "fmea_page":
        return position.stage == "A2"
    branch = next((item for item in position.branches if item.name == "doe"), None)
    return position.stage == "A3" and branch is not None and branch.status not in DOE_BRANCH_SHUT


def inputs_of(page) -> dict[str, str]:
    """What the user has loaded, by reference and revision: the dataset, the assistant's tables, the table of the FMEA
    page and the file of the DOE page."""
    found = {"dataset": dataset_fingerprint(page.get("data"), page.get("file_name") or "dataset")}
    tables = page.get("agent_tables")
    if tables is not None:
        found.update(tables.revisions())
    for entry in (page_fmea(page), page_doe(page)):
        if entry is not None:
            found[entry.ref] = entry.revision
    return found


def correct_page_fmea(project: "ProjectSession", snap, turn: int) -> bool:
    """The first event of the application that can write after the scores of the FMEA page were corrected (a message,
    a click, a command): the rankings built on the copy linked before go to review, once per revision of the page,
    before any of them is used. Linking the new scores is a separate choice (Yes/No at A2)."""
    found = guide.page_fmea_correction(project.state, snap)
    if found is None:
        return False
    ref, revisions = found
    context = CommitContext(author="program", turn=turn)
    project.state = table_changed(project.state, ref, context=context).state
    project.state = remember_shown(project.state, requirement=guide.FMEA_PAGE_CORRECTED, subject=ref,
                                   revisions=revisions, outcome="answered", context=context).state
    return True


def projected_state(page, project: "ProjectSession"):
    """What a page read shows after a correction of the FMEA page not yet recorded: the rankings already to review,
    computed on a copy of the state (nothing is written)."""
    data, name = page.get("data"), page.get("file_name") or "dataset"
    snap = guide.snapshot(data, name, page.get("agent_tables"), page_fmea=page_fmea(page))
    found = guide.page_fmea_correction(project.state, snap)
    if found is None:
        return project.state
    return table_changed(project.state, found[0], context=CommitContext(author="program")).state


def guided_position(page, project: "ProjectSession", veto: str | None = None, *, evaluate=False):
    """The position of the project on the data of the page, as the loop computes it at every step."""
    data, name = page.get("data"), page.get("file_name") or "dataset"
    snap = guide.snapshot(data, name, page.get("agent_tables"), page_fmea=page_fmea(page), veto=veto)
    position = guide.position(project.state, snap)
    if not evaluate or position.stopped or veto:
        position = stage_graph.recorded_position(project.state, position)
    return position, snap


@dataclass
class ProjectSession:
    """The project of the session and what only the project mode needs. One project at a time."""

    state: ProjectState
    pending: list[dict[str, Any]] = field(default_factory=list)  # proposals waiting for their button
    pending_kind: str | None = None  # "proposal", "direction" or "label"
    label_choice: dict[str, Any] | None = None  # «which value to count?»: the parameter and the values of the column
    pending_language: str | None = None
    unanchored: list[tuple[str, str, str]] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)  # fingerprints of the refused attempts
    notes: dict[str, dict[str, str]] = field(default_factory=dict)  # fixed notes translated, per language
    run_keys: dict[str, str] = field(default_factory=dict)  # evidence key of the session -> run of the project
    entered: bool = True  # the next turn is the first one after Start DMAIC project
    # questions of the application on the structure waiting for their Yes/No buttons, each with the calls it holds
    confirmations: list[dict[str, Any]] = field(default_factory=list)
    # one-sided tests held by a question of the application whose direction the last answer stated in words: only the
    # user's next written message can confirm it (4 November), never a click
    directions_shown: list[dict[str, Any]] = field(default_factory=list)
    turn: int = 0  # the project's own count of turns: Clear starts a new conversation, the project goes on
    shown_phase: str | None = None  # the phase of the computed stage last told to the user
    seen_inputs: dict[str, str] | None = None  # what the user had loaded when the last turn drew its buttons
    delivered: str | None = None  # identity of the question the last answer presented with its Yes/No buttons
    # the questions of the application on the structure as last delivered, by key: a refused written answer draws them again
    asked: dict[str, dict[str, Any]] = field(default_factory=dict)

    def shown_arguments(self) -> list[dict]:
        flagged = set(self.unanchored)
        return [{key: value for key, value in item["args"].items() if (item["name"], key, repr(value)) not in flagged}
                for item in self.pending]


def new_session(project_id: str) -> ProjectSession:
    return ProjectSession(state=new_project(project_id))


class CountedModel:
    """The model of one turn: every call counts, and none goes beyond the cap of the turn."""

    def __init__(self, inner: Any, limit: int) -> None:
        self._inner, self.limit, self.calls = inner, limit, 0

    def _take(self) -> None:
        if self.calls >= self.limit:
            raise RuntimeError("The model calls of this turn are used up.")
        self.calls += 1

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def bind_tools(self, tools, **kwargs):
        bound, owner = self._inner.bind_tools(tools, **kwargs), self

        class Bound:
            def invoke(self, messages, *args, **more):
                owner._take()
                return bound.invoke(messages, *args, **more)

        return Bound()

    def with_structured_output(self, schema, **kwargs):
        method = self._inner.with_structured_output
        accepts = any(item.name == "method" or item.kind == inspect.Parameter.VAR_KEYWORD
                      for item in inspect.signature(method).parameters.values())
        runnable, owner = method(schema, **(kwargs if accepts else {})), self

        class Structured:
            def invoke(self, messages, *args, **more):
                owner._take()
                return runnable.invoke(messages, *args, **more)

        return Structured()

    def invoke(self, messages, *args, **kwargs):
        self._take()
        return self._inner.invoke(messages, *args, **kwargs)


class Route(TypedDict, total=False):
    route: str


def _fingerprint(proposal: Proposal, record, revision: str | None) -> str:
    """Question, inputs, action and the condition that blocks it: a new hour or an administrative revision of the
    state does not change it."""
    reason = record.reasons[0] if record.reasons else None
    raw = [proposal.question_ref, revision, proposal.capability_id, proposal.arguments, proposal.count_input_ref,
           reason.code if reason else None, reason.field if reason else None]
    return hashlib.sha256(json.dumps(raw, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _payload(run: AnalysisRun) -> dict[str, Any]:
    native = run.native
    return {"capability_id": run.capability_id, "key_metrics": native.metrics, "tables_as_records": native.tables,
            "deterministic_interpretation": native.interpretation, "warnings": list(native.warnings)}


QUESTION_OPERATIONS = frozenset({"select_question"})


def _operation_name(item) -> str | None:
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("op"), str):
        return item["op"]
    return next((key for key, value in item.items() if isinstance(value, dict)), None)


def _control(item) -> bool:
    """A control of the turn written by the model: a Stop, or a wait, an explanation only or a consultation."""
    if not isinstance(item, dict):
        return False
    op = item if "op" in item else next(({"op": key, **value} for key, value in item.items()
                                         if isinstance(value, dict)), {})
    return ((op.get("op") == "guide_control" and op.get("action") == "stop")
            or (op.get("op") == "record_declaration" and op.get("kind") == "wait"))


def _refused(code: str, reason: str) -> dict[str, str]:
    return {"status": "refused", "code": code, "reason": reason}


def _question(record) -> str:
    if record.ask_counts is not None:
        return f"{record.ask_question} (declared counts {record.ask_counts})"
    if record.ask_question not in QUESTIONS.values():  # a period column: its date column is in the sentence
        return record.ask_question
    return record.ask_question + (" (" + ", ".join(record.ask_columns) + ")" if record.ask_columns else "")


class Turn:
    """Everything one turn reads and produces; the nodes of the graph are its methods."""

    def __init__(self, page, prompt: str, model, ports, forced: list[dict] | None, resume: dict | None = None) -> None:
        self.page, self.prompt, self.ports, self.forced, self.resume = page, prompt, ports, forced, resume
        self.session = _session(page)
        self.project: ProjectSession = page[PROJECT_KEY]
        self.data, self.name = page.get("data"), page.get("file_name") or "dataset"
        self.evidence, self.tables, self.artifacts = page["agent_evidence"], page["agent_tables"], page["agent_artifacts"]
        summary_table.drop_stale(self.tables, self.data, self.name)  # a summary table follows its dataset
        self.model = CountedModel(model, MAX_CALLS)
        self.trace: list[dict] = []
        self.steps: list[Any] = []
        self.visible: list[str] = []
        self.consulted = False
        self.calculations = self.choices = self.invalid = self.update_refusals = 0
        self.updates_closed = False
        self.stop: str | None = None
        self.final = ""
        self.response: AIMessage | None = None
        self.executed: list[dict] = []
        self.warnings: list[dict] = []
        self.evidence_keys: dict[str, str] = {}
        self.artifact_ids: dict[str, str] = {}
        self.new_runs: list[str] = []
        self.questions: list[str] = []
        self.proposed: list[dict] = []
        self.unanchored: list[tuple[str, str, str]] = []
        self.kind: str | None = None
        self.told: set[str] = set()
        self.action_work: dict | None = None
        self.guard: dict = {"blocked": False, "source": "user_choice", "error_type": None}
        self.language: str | None = None
        self.turn_language: str | None = None  # the language of this message known before writing
        self.failed = False
        self.readings_sent = False
        self.new_facts: list[dict] = []
        self.sources: list[Any] = []
        self.received: dict[str, Any] = {"prose": "", "profile": None, "sources": [], "results": ""}
        self.confirmations: list[dict[str, Any]] = list(resume["rest"]) if resume is not None else []
        self.previous = list(self.project.confirmations)  # the questions waiting when the turn began
        # still open: a digression leaves the choice open (K03); the question answered by this click is not
        self.open_keys = {item["request_key"] for item in self.previous} - (
            {resume["request_key"]} if resume is not None else set())
        self.directions: list[dict[str, Any]] = []  # held one-sided tests whose direction this answer states
        self.label_waits: list[dict[str, Any]] = []  # calls held only by the value to count: buttons with its values
        self.veto: str | None = None  # a wait, an explanation only or a consultation, for this message only
        self.doe_closed = False
        self.doe_requested = False  # this turn asked the data of an experiment: the DOE branch is open
        self.fact_refusal = False
        self.not_recorded: list[str] = []  # operations refused and not recorded later in the turn
        self.early: dict[str, tuple[list, list, list]] = {}  # the controls of a group, applied before the rest
        self.early_sheet: dict[str, dict[str, dict]] = {}  # the same for the sheet: receipts of its control fields
        self.page_notes: list[str] = []  # outcomes of the copy of a page's file, shown under the answer
        self.deferred: list[dict[str, Any]] = []  # work of a later stage asked in this turn: kept as a lead, not run
        self.reused_runs: list[str] = []
        self.base: list[Any] = []
        self.context: dict[str, Any] = {}
        self.position, self.snap = guided_position(page, self.project)
        if resume is not None:  # the proposals waiting for their buttons stay, after the question that came first
            self.proposed, self.kind = list(self.project.pending), self.project.pending_kind
            self.unanchored = list(self.project.unanchored)

    # ------------------------------------------------------------------ budget
    def tag(self) -> str | None:
        return self.language or self.session.language

    def closing_reserve(self) -> int:
        tag = self.tag()
        if tag is not None and english(tag):
            return CLOSING_CHECKS
        notes = 0 if tag is not None and tag in self.project.notes and tag in self.session.note_texts else 1
        return CLOSING_CHECKS + notes + 1  # the fixed notes and the application's texts in the user's language

    def can_step(self) -> bool:
        if self.choices >= MAX_CHOICES:
            self.stop = self.stop or "choices"
            return False
        if self.model.calls + 2 + self.closing_reserve() > MAX_CALLS:  # this step and the answer after it
            self.stop = self.stop or "calls"
            return False
        return True

    # ------------------------------------------------------------------ nodes
    def receive(self, _state: Route) -> Route:
        session, project = self.session, self.project
        self.revision = dataset_fingerprint(self.data, self.name)
        session.reconcile(self.revision, self.tables)
        session.turn += 1
        self.columns = [str(col) for col in self.data.columns] if self.data is not None else []
        session.variable_notes = keep_notes(session.variable_notes, columns=self.columns)
        self.cancelled_action, session.pending_action = session.pending_action, None
        session.correction = None
        session.result_choice = None
        if self.revision != project.state.dataset_revision:
            result = dataset_changed(project.state, self.revision,
                                     context=CommitContext(author="program", turn=session.turn))
            project.state = result.state
            project.pending, project.pending_kind, project.unanchored = [], None, []
            project.directions_shown = []
            self.trace.append({"node": "project", "outcome": "dataset_changed",
                               "review": len(result.review.claims) if result.review else 0})
        self.phase_before = project.state.phase
        self._source_events()
        self._reposition("turn")
        report_items = self.page.get("report_items")
        manual, self.unusable = scan_report(report_items, self.revision, self.data)
        refresh(session.investigation, lambda key: current_entry(self.evidence, key, self.revision, self.tables)
                is not None, self.columns, [item["key"] for item in manual])
        for item in manual:
            manual_ref(session.investigation, item["key"])
        self.manual_view = _manual_for_model(session, manual, self.prompt, self.columns)
        self.current = _current_evidence(session, self.evidence, self.revision, self.tables, self.prompt, self.columns)
        self.candidates = []
        for key in session.evidence_keys:
            entry = current_entry(self.evidence, key, self.revision, self.tables)
            if entry is not None and key not in project.run_keys:
                self.candidates.append({"ref": f"e{len(self.candidates) + 1}", "key": key, "entry": entry})
        reader = getattr(self.ports, "report_items", None) if self.ports is not None else None
        self.report_count = len(report_items) if report_items is not None else (len(reader()) if reader else None)
        self.waiting = list(project.pending)
        self.visible = select_tools(self.prompt, [item["name"] for item in project.pending],
                                    kept=[item["capability_id"] for item in reversed(self.current)],
                                    context="\n".join(item["content"] for item in session.messages[-4:]),
                                    column_types=column_types(self.data))
        self._base_messages()
        return {"route": "forced" if self.forced is not None else "resume" if self.resume is not None else "guard"}

    # ------------------------------------------------------------------ the guided path
    def _commit(self, operations: list, author: str = "program", message: str = "", snapshot=None) -> bool:
        """A write of the program or of a user event, through the commit like every other one."""
        state = self.project.state
        result = commit(state, operations, expected_revision=state.revision,
                        context=CommitContext(author=author, turn=self.session.turn, message=message, guided=True,
                                              snapshot=snapshot))
        if result.applied:
            self.project.state = result.state
        return result.applied

    def _reposition(self, reason: str) -> None:
        """After every accepted update, refusal, result reused, adopted or run and change of revision: the stage and
        what may be done are computed again before the next action, and the context the model receives with them."""
        self.position, self.snap = guided_position(self.page, self.project, self.veto, evaluate=True)
        before = self.project.state
        self.project.state = stage_graph.advance(before, self.position, turn=self.session.turn)
        if self.project.state.guide.transition != before.guide.transition:
            edges = (*self.project.state.guide.history, self.project.state.guide.transition)
            for edge in edges[len(before.guide.history) + int(before.guide.transition is not None):]:
                self.trace.append({"node": "guide_transition", **edge.model_dump()})
        self.trace.append({"node": "guide_position", "reason": reason, "stage": self.position.stage,
                           "focus": self.position.focus, "next": self.position.next_step,
                           "roles": list(self.position.analysis_roles), "revision": self.project.state.revision})
        if self.base:
            self._refresh_context()

    def _review_due(self) -> bool:
        return guide.review_due(self.project.state, self.position)

    def _source_events(self) -> None:
        """What changed in the sources since the project read them: a linked FMEA table whose scores changed sends its
        rankings to review (risk R2). The table of the FMEA page and the file of the DOE page are asked about at the
        end of the turn, in the stage of their branch (`_page_questions`)."""
        state = self.project.state
        if correct_page_fmea(self.project, self.snap, self.session.turn):
            self.trace.append({"node": "guide_source", "event": "fmea_page_corrected"})
            self._reposition("source")
        state = self.project.state
        for event in guide_events.source_events(state, self.snap):
            if event.kind == "fmea_table_changed":
                result = table_changed(self.project.state, event.ref,
                                       context=CommitContext(author="program", turn=self.session.turn))
                self.project.state = result.state
                stored = guide.table(self.snap, event.ref)
                if stored is not None:
                    self._commit([{"op": "register_source", "ref": event.ref, "revision": stored.revision,
                                   "role": "fmea_table"}])
                self.trace.append({"node": "guide_source", "event": event.kind, "ref": event.ref})

    def _page_questions(self) -> None:
        """The questions on the pages' files, at the end of the turn in the stage of their branch (risks R1, R4): never
        during a Stop or a turn the user held (wait, explanation only, consultation). The DOE branch is open when the
        user chose it or when this turn asked the data of an experiment in the verification."""
        if self._held() is not None:
            return
        if page_question_due("doe_page", self.position) or (self.doe_requested and self.position.stage == "A3"):
            self._ask_doe_page()
        if page_question_due("fmea_page", self.position):
            self._ask_fmea_page()

    def _ask_doe_page(self) -> None:
        """The file kept on the DOE page, new or changed: proposed once per revision with Yes/No, never copied by
        itself; Yes makes it one of the assistant's DOE tables, apart from the analysis dataset."""
        entry = page_doe(self.page)
        if entry is None or page_doe_copied(self.tables, entry) is not None:
            return
        revisions = (f"{PAGE_DOE_REF}:{entry.revision}",)
        if not self._may_ask_page(PAGE_DOE_COPY, PAGE_DOE_REF, revisions):
            return
        earlier = any((item.meta or {}).get(PAGE_DOE_REVISION) for item in self.tables.of_kind("doe"))
        name = (self.page.get(PAGE_DOE_KEY) or {}).get("name") or "file"
        question = guide_texts.DOE_PAGE.format(name=name, state=guide_texts.DOE_PAGE_STATES["changed" if earlier
                                                                                            else "new"])
        self._guide_question({"kind": "doe_page", "requirement": PAGE_DOE_COPY, "subject": PAGE_DOE_REF,
                              "revisions": list(revisions), "revision": entry.revision}, question, None, first=True)

    def _may_ask_page(self, requirement: str, subject: str, revisions: tuple[str, ...]) -> bool:
        """Once per revision, or again while it is the open choice the user has not answered yet (a digression leaves
        the choice open, K03); a withdrawn question may come back once."""
        return (guide.may_ask(self.project.state, requirement, subject, revisions, essential=False)
                or memory_key(requirement, subject, revisions) in self.open_keys)

    def _ask_fmea_page(self) -> None:
        entry = page_fmea(self.page)
        branch = next((item.status for item in self.position.branches if item.name == "fmea"), None)
        if entry is None or branch != "page_table_to_link":  # a declined branch is not asked again (K12)
            return
        revisions = guide.fmea_page_revisions(self.project.state, PAGE_FMEA_REF, entry.revision)
        if not self._may_ask_page("fmea_page_link", PAGE_FMEA_REF, revisions):
            return
        changed = any(item.role == "fmea_table" for item in self.project.state.sources)
        question = guide_texts.FMEA_PAGE.format(state=guide_texts.FMEA_PAGE_STATES["changed" if changed else "new"])
        self._guide_question({"kind": "fmea_page", "requirement": "fmea_page_link", "subject": PAGE_FMEA_REF,
                              "revisions": list(revisions), "revision": entry.revision}, question, None, first=True)

    def _guide_question(self, guide_item: dict, question: str, waiting: dict | None, *, first: bool = False) -> None:
        """A closed question of the guide with its Yes/No buttons; the calls that wait for it resume after the click.
        `first`: a question on a page's file comes before the others (the file is made available, then used)."""
        key = memory_key(guide_item["requirement"], guide_item["subject"], guide_item["revisions"])
        if question not in self.questions:
            self.questions.insert(0 if first else len(self.questions), question)
        for item in self.confirmations:
            if item["request_key"] == key:
                if waiting is not None and waiting not in item["calls"]:
                    item["calls"].append(waiting)
                return
        self.confirmations.insert(0 if first else len(self.confirmations),
                                  {"request_key": key, "kind": "guide", "columns": [], "counts": None,
                                   "yes_value": True, "question": question, "calls": [waiting] if waiting else [],
                                   "language": None, "guide": guide_item})

    def _doe_question(self, record, proposal: Proposal, waiting: dict) -> str | None:
        """The data of an experiment are always asked (decision 2 of 18 November): columns of the dataset that could
        hold them, or the user's DOE table, are proposed with Yes/No; data declared absent close the branch."""
        absent = guide.asked(self.project.state, guide.DOE_DATA, guide.DOE, guide.data_revisions(self.snap))
        if record.doe_code == "doe_data_declared_absent" or (absent is not None and absent.outcome == "unavailable"):
            self.doe_closed = True
            return guide_texts.DOE_CLOSED
        arguments = proposal.arguments
        response, factors = arguments.get("response_col"), arguments.get("factor_cols") or []
        if not isinstance(response, str) or not isinstance(factors, list) or not factors:
            return None
        table_ref = proposal.doe_table
        if table_ref is not None:
            info = guide.table(self.snap, table_ref)
            if info is None or response not in info.columns or not set(factors) <= set(info.columns):
                return None
            revisions, revision, ref = (f"{table_ref}:{info.revision}",), info.revision, table_ref
            found = guide.asked(self.project.state, guide.DOE_CANDIDATES, ",".join(sorted([*factors, response])),
                                revisions)
            if found is not None and found.outcome == "refused":  # No holds for this table at this revision
                return guide_texts.DOE_TABLE_REFUSED.format(ref=table_ref)
            question = guide_texts.DOE_TABLE.format(ref=table_ref, factors=", ".join(factors), response=response)
        else:
            if response not in self.columns or not set(factors) <= set(self.columns):
                return None
            if guide.candidates_refused(self.project.state, self.snap, [*factors, response]):
                return None
            revisions, revision, ref = (f"dataset:{self.snap.dataset_revision}",), self.snap.dataset_revision, "dataset"
            question = guide_texts.DOE_CANDIDATES.format(factors=", ".join(factors), response=response)
        subject = ",".join(sorted([*factors, response]))
        self.doe_requested = True
        self._guide_question({"kind": "doe", "requirement": guide.DOE_CANDIDATES, "subject": subject,
                              "revisions": list(revisions), "ref": ref, "revision": revision, "response": response,
                              "factors": list(factors)}, question, waiting)
        return GUIDE_NOTE

    def _guide_answer(self, item: dict) -> bool:
        """The Yes/No click on a question of the guide: a user event, written whole through the commit."""
        guide_item, value = item["guide"], item["value"]
        context = CommitContext(author="user_event", turn=self.session.turn, guided=True)
        revisions = tuple(guide_item["revisions"])
        if guide_item["kind"] == "doe_page":
            return self._doe_page_answer(guide_item, value, revisions)
        if guide_item["kind"] == "doe":
            result = link_experiment(self.project.state, ref=guide_item["ref"], revision=guide_item["revision"],
                                     response=guide_item["response"], factors=tuple(guide_item["factors"]),
                                     value=value, line=self.prompt, requirement=guide_item["requirement"],
                                     subject=guide_item["subject"], revisions=revisions, context=context)
        else:
            entry, ref = page_fmea(self.page), None
            if value:
                if entry is None or entry.revision != guide_item["revision"]:
                    self.trace.append({"node": "guide_answer", "kind": "fmea_page", "outcome": "page_changed"})
                    return False
                context_revisions = guide.fmea_page_revisions(self.project.state, PAGE_FMEA_REF, entry.revision)
                linked = next((source.ref for source in reversed(self.project.state.sources)
                               if source.role == "fmea_table" and self.tables.get(source.ref) is not None), None)
                if linked is not None:  # the copy linked before is replaced: its rankings go to review
                    self.tables.add("fmea", entry.frame, None, label="FMEA (page 12)", ref=linked)
                    stored = self.tables.get(linked)
                else:
                    stored, problems = register_table(self.tables, "fmea", entry.frame, None, "FMEA (page 12)")
                    if stored is None:
                        self.trace.append({"node": "guide_answer", "kind": "fmea_page", "outcome": "invalid",
                                           "problems": problems})
                        return False
                ref = stored.ref
                corrected = guide.asked(self.project.state, guide.FMEA_PAGE_CORRECTED, ref,
                                        context_revisions) is not None
                if linked is not None and not corrected:  # once per context of the correction
                    self.project.state = table_changed(self.project.state, ref, context=context.model_copy(
                        update={"author": "program"})).state
            result = link_fmea(self.project.state, ref=ref or PAGE_FMEA_REF,
                               revision=self.tables.get(ref).revision if ref else guide_item["revision"], value=value,
                               line=self.prompt, requirement=guide_item["requirement"], subject=guide_item["subject"],
                               revisions=revisions, context=context)
        self.project.state = result.state
        self.trace.append({"node": "guide_answer", "kind": guide_item["kind"], "value": value,
                           "outcome": "recorded" if result.applied else "refused"})
        return result.applied

    def _doe_page_answer(self, guide_item: dict, value: bool, revisions: tuple[str, ...]) -> bool:
        """Yes copies the file of the DOE page among the DOE tables (its format checked, an earlier copy of the page
        replaced), No is remembered for that revision; neither links the project to an experiment."""
        entry, outcome = page_doe(self.page), "refused"
        if value:
            if entry is None or entry.revision != guide_item["revision"]:
                self.trace.append({"node": "guide_answer", "kind": "doe_page", "outcome": "page_changed"})
                return False
            meta = {PAGE_DOE_REVISION: entry.revision}
            earlier = next((item.ref for item in self.tables.of_kind("doe")
                            if (item.meta or {}).get(PAGE_DOE_REVISION)), None)
            stored, problems = register_table(self.tables, "doe", entry.frame, meta, entry.label, ref=earlier)
            if stored is None:
                self.trace.append({"node": "guide_answer", "kind": "doe_page", "outcome": "invalid",
                                   "problems": problems})
                self.page_notes.append("The file of the DOE page was not copied: " + " ".join(problems))
                return False
            outcome = "answered"
        self.project.state = remember_shown(self.project.state, requirement=guide_item["requirement"],
                                            subject=guide_item["subject"], revisions=revisions, outcome=outcome,
                                            context=CommitContext(author="user_event", turn=self.session.turn)).state
        self.trace.append({"node": "guide_answer", "kind": "doe_page", "value": value, "outcome": outcome})
        return True

    def _held(self) -> dict | None:
        """The most restrictive control of the turn, before any execution or proposal: Stop, then the veto."""
        if self.project.state.guide.stopped:
            return {"admitted": False, "reason": "project_stopped", "note": guide_texts.STOP_HELD}
        if self.veto is not None:
            return {"admitted": False, "reason": "held_by_the_turn", "note": guide_texts.VETO_HELD[self.veto]}
        return None

    def _pertinent(self, record) -> bool:
        """The analysis measures the primary CTQ (or the question's response) or the comparison of the plan."""
        state = self.project.state
        ctq, question = guide.primary_ctq(state), guide.primary_question(state)
        wanted = {item for item in ((ctq.column if ctq is not None else None),
                                    (question.response if question is not None else None)) if item}
        if not wanted:
            return True
        names: list[str] = [*record.scope_columns]
        for argument in guide_events.RESPONSE_ARGUMENTS.get(record.capability_id, ()):
            value = record.arguments.get(argument)
            names += [str(item) for item in value] if isinstance(value, list) else [str(value)] if value else []
        return (record.capability_id in guide_events.WHOLE_DATASET and not record.scope_columns) or bool(
            wanted & set(names))

    def _authority(self, record, fields: dict, clicked: bool, words: str) -> str | None:
        """The verifiable reason of an execution (03 §2.4): the button of exactly the proposal shown, the user's words
        asking for it, or an analysis the stage expects for its question. The model's own choice is not enough. On the
        guided path the task of the stage was checked before (`_fit`): what passed it serves the stage."""
        if clicked:
            return "button"
        for name in ("_request_words", "_user_words"):
            if quoted_request(fields.get(name), words) is not None:
                return "request"
        if self.project.state.guide.started:
            return "stage"
        role = MANIFEST[record.capability_id].role
        if role in self.position.analysis_roles and self._pertinent(record) and self.project.state.guide.started:
            return "stage"
        return None

    def _fit(self, name: str, raw: dict, fields: dict, *, via: str, words: str, record=None):
        """The task of the stage reached, checked before a proposal, a question of confirmation, a click, an execution,
        a reuse or an adoption (03 section 6), on the guided path only; traced with the stage, the question, its version,
        the plan and the revisions of that moment."""
        if not self.project.state.guide.started:
            return None
        requested = any(quoted_request(fields.get(key), words) is not None for key in ("_request_words", "_user_words"))
        if record is None:
            summary = raw.get(summary_table.FIELD)
            doe = fields.get("_doe_table")
            scope = raw.get("columns") if name in guide_events.WHOLE_DATASET else None
            fit = guide_events.task_fit(
                self.project.state, self.position, self.snap, name, raw,
                scope_columns=tuple(scope) if isinstance(scope, list) else (),
                input_kind="structured_table" if doe else "dataset", input_ref=doe,
                question_ref=fields.get("_question_ref"), requested=requested,
                columns_known=summary_table.absent(summary))
        else:
            fit = guide_events.task_fit(
                self.project.state, self.position, self.snap, name, record.arguments,
                scope_columns=record.scope_columns, input_kind=record.input_kind or "dataset",
                input_ref=record.input_ref, question_ref=record.question_ref, requested=requested)
        self.trace.append({"node": "guide_task", "capability": name, "via": via, "check": "admitted" if record else
                           "requested", "accepted": fit.accepted, "code": fit.code, "stage": self.position.stage,
                           "focus": self.position.focus, "task": fit.task, "question": fit.question_ref,
                           "question_version": fit.question_version, "plan": fit.plan_ref,
                           "revision": self.project.state.revision, "data": self.snap.dataset_revision})
        return fit

    def _outside(self, name: str, raw: dict, fit, fields: dict | None = None, words: str = "") -> dict:
        """Work that does not serve the stage: neither proposed nor run. Asked in the user's words, it is kept as the
        user's lead among the project's questions (the application records it); the same refusal twice in a turn
        ends it, as any refusal with no new facts."""
        fingerprint = hashlib.sha256(json.dumps(["task", name, raw, fit.code, fit.stage], sort_keys=True,
                                                default=str).encode("utf-8")).hexdigest()
        said = next((found for key in ("_request_words", "_user_words")
                     if (found := quoted_request((fields or {}).get(key), words)) is not None), None)
        lead = self._keep_lead(said, words) if said is not None else None
        outcome = {"admitted": False, "reason": "outside_current_task", "code": fit.code, "detail": fit.detail,
                   "stage": fit.stage, "focus": self.position.focus, "later": fit.later,
                   "note": guide_texts.out_of_task(self.position, fit, lead)}
        if fingerprint in self.told:
            self.stop = "no_progress"
            self.trace.append({"node": "project_admission", "outcome": "no_progress", "code": fit.code})
            return {**outcome, "note": "Refused again for the same reason with no new facts: the turn stops here."}
        self.told.add(fingerprint)
        item = {"name": name, "args": raw, "later": fit.later, "lead": lead}
        if item not in self.deferred:
            self.deferred.append(item)
        self.trace.append({"node": "guide_authority", "capability": name, "reason": "outside_task",
                           "stage": self.position.stage, "question": fit.question_ref, "code": fit.code})
        return outcome

    def _keep_lead(self, said: str, message: str) -> str | None:
        """The user's request for later work, kept with the existing types: a practical question in the user's words.
        The same request is kept once, whether the model or the application recorded it."""
        state = self.project.state
        found = next((item for item in state.questions if item.kind == "practical" and item.original_request == said
                      and item.status != "cancelled"), None)
        if found is not None:
            return found.id
        result = commit(state, [{"op": "add_question", "kind": "practical", "text": said, "original_request": said,
                                 "intent": "lead"}], expected_revision=state.revision,
                        context=CommitContext(author="program", turn=self.session.turn, message=message, guided=True))
        if not result.applied:
            return None
        self.project.state = result.state
        self.trace.append({"node": "guide_lead", "question": result.created[0], "words": said})
        self._resync(lambda: self._reposition("lead"))
        return result.created[0]

    def _cancelled_before(self, name: str, args: dict) -> bool:
        found = guide.asked(self.project.state, PROPOSAL_MEMORY, proposal_subject(name, args),
                            guide.data_revisions(self.snap))
        return found is not None and found.outcome == "refused"

    def _link(self, run_id: str | None, how: str) -> None:
        """A result new, reused or adopted is linked as the stage allows: to the baseline of the primary CTQ while the
        path is in Define or Measure, to the plan of the hypothesis under verification in A3. Written atomically
        through the commit; a refusal links nothing."""
        run = find(self.project.state.runs, run_id) if run_id else None
        if run is None or run.status != "succeeded":
            return
        pos, proposal, snapshot = self.position, None, None
        if pos.phase in ("define", "measure") and MANIFEST[run.capability_id].role in guide_events.BASELINE_ROLES:
            proposal = guide_events.link_baseline(self.project.state, run.id, self.snap)
            snapshot = self.snap
        elif pos.stage == "A3" and pos.focus == "A3.verification":
            condition = next(item for item in pos.conditions if item.id == "A3.verification")
            spec = guide_texts.plan_spec(self.project.state, condition.sources[1])
            if spec is not None and run.capability_id in spec.capabilities:
                proposal = guide_events.link_verification(self.project.state, run.id, spec, self.snap)
        if proposal is None:
            return
        applied = bool(proposal.accepted and proposal.operations
                       and self._commit(list(proposal.operations), snapshot=snapshot))
        self.trace.append({"node": "guide_link", "how": how, "run": run.id, "code": proposal.code,
                           "use": proposal.use, "applied": applied})

    def _recent(self) -> tuple[RecentMessage, ...]:
        said = [item["content"] for item in reversed(self.session.messages) if item["role"] == "user"]
        return tuple(RecentMessage(id=message_ref(text), text=text) for text in said[:4])

    def _after_update(self, operations: list) -> None:
        """A wait or an explanation only holds for this message; data of an experiment declared absent close the
        branch until new data arrive (decision 2 of 18 November)."""
        for item in operations:
            if not isinstance(item, dict):
                continue
            op = item if "op" in item else next(({"op": key, **value} for key, value in item.items()
                                                 if isinstance(value, dict)), {})
            if op.get("op") != "record_declaration":
                continue
            if op.get("kind") == "wait" and op.get("value") in guide_texts.VETO_HELD:
                self.veto = op["value"]
            if op.get("kind") == "unavailability" and op.get("subject") in (guide.DOE_DATA, guide.DOE):
                result = remember_shown(self.project.state, requirement=guide.DOE_DATA, subject=guide.DOE,
                                        revisions=guide.data_revisions(self.snap), outcome="unavailable",
                                        context=CommitContext(author="program", turn=self.session.turn))
                self.project.state = result.state
                self.doe_closed = True

    def _project_results(self) -> list[dict]:
        tables = self.tables.revisions()
        runs = [run for run in self.project.state.runs if run.status == "succeeded" and run.native is not None
                and (run.input_kind != "dataset" or run.input_revision == self.revision)
                and (run.input_kind != "summary_table" or tables.get(run.input_ref) == run.input_revision)]
        return [{"run": run.id, "arguments": run.arguments, "result": _result_for_model(_payload(run))}
                for run in runs[-8:]]

    def _base_messages(self) -> None:
        session, project = self.session, self.project
        context: dict[str, Any] = {
            "mode": "dmaic_project",
            "dataset": {**session.data_profile(self.data, self.revision), "name": self.name},
            "tables": self.tables.metadata_payload(),
            "project": project_view(project.state, guided=True),
            "guide": guide_texts.guide_view(project.state, self.position, veto=self.veto,
                                            review_due=self._review_due(), doe_closed=self.doe_closed),
            "project_results": self._project_results(),
            "pending_proposals_untrusted": [{"name": item["name"], "args": item["args"]} for item in project.pending],
            "references": prompts.project_references(),
        }
        if self.candidates:
            context["conversation_results"] = [
                {"ref": item["ref"], "capability_id": item["entry"]["capability_id"],
                 "arguments": item["entry"]["arguments"], "result": _result_for_model(item["entry"]["payload"])}
                for item in self.candidates[-5:]]
        if self.manual_view:
            context["manual_results"] = [{key: item[key] for key in MANUAL_VIEW_KEYS} for item in self.manual_view]
        if self.unusable:
            context["manual_results_not_usable"] = self.unusable
        if gaps := unavailable_methods(self.prompt):
            context["methods_not_available_here"] = gaps
        if self.report_count is not None:
            context["report"] = {"items": self.report_count}
        if project.entered and (investigation := prompt_view(session.investigation)):
            context["conversation_investigation"] = investigation
        if project.entered:  # inside the data block: a message between the context and the user's one changed the language
            context["first_turn_after_start"] = prompts.ENTRY
        self.received["profile"] = context["dataset"]
        # A transition contains identifiers and fingerprints. Its digits cannot substantiate a numeric claim.
        self.received["sources"] += [{k: v for k, v in value.items() if k != "path"} if key == "project" else value
                                     for key, value in context.items()
                                     if key not in ("dataset", "pending_proposals_untrusted")]
        self.received["readings"] = any(item["capability_id"] in READING_CAPABILITIES for item in self.current)
        self.received["facts"] = capability_facts(self.current)
        self.context = context
        self.base = [SystemMessage(content=prompts.SYSTEM), SystemMessage(content=json.dumps(context, ensure_ascii=False,
                                                                                             default=str))]
        if self.received["readings"]:
            self.base.append(SystemMessage(content=READING_CONSEQUENCES))
            self.readings_sent = True
        if self.received["facts"]:
            self.base.append(SystemMessage(content=fact_for_model(self.received["facts"])))
        self.base += [HumanMessage(content=item["content"]) if item["role"] == "user" else AIMessage(content=item["content"])
                      for item in session.messages]
        self.base.append(HumanMessage(content=self.prompt))

    def _refresh_context(self) -> None:
        """The working messages the model receives follow the project: its view, the guide and its results."""
        self.context.update(project=project_view(self.project.state, guided=True),
                            guide=guide_texts.guide_view(self.project.state, self.position, veto=self.veto,
                                                         review_due=self._review_due(), doe_closed=self.doe_closed),
                            project_results=self._project_results())
        self.base[1] = SystemMessage(content=json.dumps(self.context, ensure_ascii=False, default=str))

    def scope(self, _state: Route) -> Route:
        context = "\n".join(item["content"] for item in self.session.messages[-4:])
        result = check_scope(self.prompt, self.model, columns=self.columns, context=context)
        language = language_of_turn(self.session, result, self.prompt, self.model, columns=self.columns, context=context,
                                    trace=self.trace)
        self.guard = {"blocked": result.blocked, "source": result.source, "error_type": result.error_type,
                      "language": language}
        if language:  # known before writing, shared with the conversational mode: one session, one call at most
            self.turn_language = self.session.known_language = self.session.language = language
        return {"route": "blocked" if result.blocked else "step"}

    def _language_line(self) -> str:
        """The language declared in the analysis calls of the turn (after a button, the proposal's); `_write` puts the
        language known before writing in its place when there is one."""
        return "\n" + LANGUAGE_LINE.format(self.language) if self.language else ""

    def _declared(self, response):
        if not isinstance(response, AIMessage) or not response.tool_calls:
            return response
        calls, tag = declared_language(response.tool_calls)
        tag = known_over_declared(response.tool_calls, tag, self.turn_language, self.trace)
        if tag and not self.language:
            self.language = self.session.language = tag
        return response.model_copy(update={"tool_calls": calls})

    def _write(self, messages: list, tools=None):
        """Every call that writes ends with the known language, as in the conversational mode."""
        return _invoke(self.model, with_known_language(messages, self.turn_language, self.session.known_language), tools)

    def _reminder(self) -> str:
        text = prompts.STEP.format(calculations=MAX_CALCULATIONS - self.calculations, choices=MAX_CHOICES - self.choices)
        return text + self._language_line()

    def _tools(self) -> list[dict]:
        writer = (sheet.tool(self.position) if self.project.state.guide.started
                  else prompts.project_tool(guided=True))
        return ([prompts.analysis_tool(item, guided=True) for item in self.visible]
                + ([prompts.consult_tool()] if not self.consulted else [])
                + [*([writer] if not self.updates_closed else []),
                   *([prompts.use_result_tool()] if self.candidates else []),
                   record_facts_tool(), *action_tools()])

    def step(self, _state: Route) -> Route:
        if self.stop or not self.can_step():
            return {"route": "close"}
        self.choices += 1
        tail = ([SystemMessage(content=self._reminder())] if self.steps else
                [SystemMessage(content=self._language_line().strip())] if self.language else [])
        messages = [*self.base, *self.steps, *tail]
        self.read_revision = self.context["project"]["revision"]
        try:
            response = self._declared(self._write(messages, self._tools()))
        except RuntimeError:
            self.failed = True
            return {"route": "answer"}
        try:
            calls = _calls(response)
        except ValueError:
            self.invalid += 1
            self.trace.append({"node": "project_step", "outcome": "invalid"})
            if self.invalid > 1:
                self.stop = "invalid"
                return {"route": "close"}
            self.steps.append(SystemMessage(content="Your last reply was neither an answer nor valid tool calls: "
                                                    "answer the user or call one of the tools."))
            return {"route": "step"}
        self.trace.append({"node": "project_step", "outcome": "calls" if calls else "answer",
                           "tools": [item.get("name") for item in calls]})
        if not calls:
            self.final = _clean_prose(_text(response))
            self._prepare()
            return {"route": "answer"}
        self.response = response
        return {"route": "act"}

    def _prepare(self) -> None:
        """The third exception to «no retry» (user decision of 2026-11-05), within the budget of the turn: when the
        answer of a turn without analysis calls describes analyses a visible tool can run now and the user did not ask
        to wait, one second call prepares them; they pass the admission as proposals, nothing runs, its text is
        discarded and the answer stays as it was."""
        asked = any(get_capability(call.get("name")) is not None for item in self.steps if isinstance(item, AIMessage)
                    for call in item.tool_calls)
        tools = [item for item in self.visible if get_capability(item) is not None]
        if self.project.state.guide.started:  # only the work the stage admits can be prepared, at no call otherwise
            tools = [item for item in tools if guide_events.task_fit(self.project.state, self.position, self.snap, item,
                                                                     {}, columns_known=False).accepted]
        if not self.final or asked or self.proposed or self.stop or not tools or self._held() is not None:
            return
        if self.model.calls + 2 + self.closing_reserve() > MAX_CALLS:
            self.trace.append({"node": "proposal_check", "outcome": "budget"})
            return
        reading = read_proposal(self.model, self.prompt, self.final, tools)
        self.trace.append({"node": "proposal_check", "outcome": "failed"} if reading is None else
                          {"node": "proposal_check", "outcome": "read", **reading.model_dump()})
        if not wants_proposal(reading):
            return
        try:
            response = self._declared(self._write([*self.base, *self.steps, AIMessage(content=self.final),
                                                   SystemMessage(content=PREPARE)],
                                                  [prompts.analysis_tool(item, guided=True) for item in tools]))
            prepared = prepared_calls(_calls(response), tools)
        except (RuntimeError, ValueError):
            prepared = []
        if len(prepared) > MAX_PREPARED:
            prepared = []
        outcomes = [self.analyse({**call, "id": call.get("id") or f"prepared{index}"}, via="prepared")
                    for index, call in enumerate(prepared, 1)]
        self.trace.append({"node": "proposal_prepare", "outcome": "prepared" if self.proposed else "none",
                           "calls": [item.get("name") for item in prepared],
                           "proposed": sum(bool(item.get("proposed")) for item in outcomes)})

    def act(self, _state: Route) -> Route:
        calls = [{**call, "id": call.get("id") or f"call{index}"} for index, call in enumerate(self.response.tool_calls)]
        if any(call.get("name") in CHAT_ACTIONS for call in calls):  # one action per message, never with analyses
            self.action_work = report_turn(calls, self.prompt, data=self.data, artifacts=self.artifacts, ports=self.ports,
                                           sources=self.received["sources"], profile=self.received["profile"],
                                           user_messages=self._user_texts())
            return {"route": "answer"}
        self.steps.append(self.response.model_copy(update={"tool_calls": calls}))
        self._controls_first(calls)  # the most restrictive control of the group, whatever its order (03 §2.2)
        analyses = []
        for call in calls:
            name = call.get("name")
            if get_capability(name) is not None:  # visibility is an aid: the admission and the gates decide
                analyses.append(call)
                continue
            handler = {CONSULT: self._consult, RECORD_FACTS: self._facts, prompts.UPDATE_PROJECT: self._update,
                       sheet.TOOL: self._sheet, prompts.USE_RESULT: self._adopt}.get(name)
            outcome = handler(call) if handler else {"refused": "This tool is not available in this step."}
            self.steps.append(ToolMessage(content=json.dumps(outcome, ensure_ascii=False, default=str),
                                          tool_call_id=call["id"]))
        for call in analyses:
            outcome = self.analyse(call)
            self.steps.append(ToolMessage(content=json.dumps(outcome, ensure_ascii=False, default=str),
                                          tool_call_id=call["id"]))
        return {"route": "close" if self.stop else "step"}

    def forced_calls(self, _state: Route) -> Route:
        calls = [{"name": item["name"], "args": item["args"], "id": f"choice{index}", "type": "tool_call"}
                 for index, item in enumerate(self.forced, 1)]
        self.language = self.project.pending_language
        self.steps.append(AIMessage(content="", tool_calls=calls))
        for call, item in zip(calls, self.forced):
            outcome = self.analyse({**call, "args": {**item["args"], **item["fields"], "_execute": True}},
                                   clicked=True, message=item["message"], via="click", task=item.get("task"))
            self.steps.append(ToolMessage(content=json.dumps(outcome, ensure_ascii=False, default=str),
                                          tool_call_id=call["id"]))
        return {"route": "close"}

    def resumed(self, _state: Route) -> Route:
        """The Yes/No click: the answer is recorded as the user's declaration and closes the question, then the
        calculations that waited for it are admitted again from the start, as if asked now."""
        item, project = self.resume, self.project
        self.language = item.get("language")
        if item.get("guide") is not None:
            if not self._guide_answer(item):
                return {"route": "close"}
            self._reposition("answer")
            return self._resume_calls(item)
        result = confirm_by_button(project.state, request_key=item["request_key"], kind=item["kind"],
                                   columns=tuple(item["columns"]), value=item["value"], counts=item["counts"],
                                   line=self.prompt, context=CommitContext(author="user_event", turn=self.session.turn,
                                                                           data=self.data, tables=self.tables))
        self.trace.append({"node": "project_confirmation", "value": item["value"],
                           "outcome": "recorded" if result.applied else result.refusal.code})
        if not result.applied:
            return {"route": "close"}
        project.state = result.state
        if item["kind"] == "time_order" and item["value"] is True and item["counts"] is None:
            self._withdraw_other_orders()
        self._reposition("answer")
        return self._resume_calls(item)

    def _resume_calls(self, item: dict) -> Route:
        calls = [{"name": waiting["name"], "args": waiting["args"], "id": f"resume{index}", "type": "tool_call"}
                 for index, waiting in enumerate(item["calls"], 1)]
        self.steps.append(AIMessage(content="", tool_calls=calls))
        for call, waiting in zip(calls, item["calls"]):
            outcome = self.analyse({**call, "args": {**waiting["args"], **waiting["fields"], "_execute": waiting["execute"]}},
                                   clicked=waiting["clicked"], message=waiting["message"], via="confirmation")
            self.steps.append(ToolMessage(content=json.dumps(outcome, ensure_ascii=False, default=str),
                                          tool_call_id=call["id"]))
        return {"route": "close"}

    def close(self, _state: Route) -> Route:
        instruction = (prompts.CLOSE_AFTER_CLICK if self.forced is not None else
                       prompts.CLOSE_AFTER_CONFIRMATION if self.resume is not None else prompts.CLOSE)
        if self.executed:  # the conversation's own instruction for explaining validated outcomes
            instruction += "\n" + FINISH
        if self.new_facts:
            instruction += "\n" + fact_for_model(self.new_facts)
        if self._review_due():
            instruction += "\n" + guide_texts.REVIEW
        if self.executed and any(item["capability_id"] in READING_CAPABILITIES for item in self.executed):
            instruction += "\n" + (READING_REMINDER if self.readings_sent else READING_CONSEQUENCES)
        instruction += self._language_line()
        try:
            response = self._write([*self.base, *self.steps, SystemMessage(content=instruction)])
            self.final = "" if _calls(response) else _clean_prose(_text(response))
        except RuntimeError:
            self.final = ""
        except ValueError:
            self.final = ""
        return {"route": "answer"}

    # ------------------------------------------------------------------ actions
    def _user_texts(self) -> list[str]:
        waiting = [item["message"] for item in self.resume["calls"]] if self.resume is not None else []
        return [self.prompt, *waiting, *(item["content"] for item in self.session.messages if item["role"] == "user"),
                *(note["quote"] for note in self.session.variable_notes)]

    def _earlier_texts(self) -> tuple[str, ...]:
        """The user's words other than the current message, the ones the conversational mode also reads numbers from,
        newest first."""
        waiting = [item["message"] for item in self.resume["calls"]] if self.resume is not None else []
        said = [item["content"] for item in self.session.messages if item["role"] == "user"]
        return tuple(text for text in (*waiting, *reversed(said), *(note["quote"] for note in self.session.variable_notes))
                     if text != self.prompt)

    def _consult(self, call: dict) -> dict:
        if self.consulted:
            return {"refused": "One consultation per turn: it was already done."}
        self.consulted = True
        try:
            reference, exposed = prompts.filtered_consultation(call.get("args"))
        except ValueError as exc:
            return {"refused": str(exc)}
        self.received["sources"].append(reference)
        self.visible = list(dict.fromkeys([*exposed, *self.visible]))[:10]
        return reference

    def _facts(self, call: dict) -> dict:
        accepted, rejected = record_facts(call.get("args"), self.prompt, self.columns, self.session.turn)
        self.session.variable_notes = keep_notes(self.session.variable_notes, accepted, self.columns)
        return {"accepted": [{key: item[key] for key in ("kind", "column", "value")} for item in accepted],
                "rejected": rejected}

    def _update_context(self) -> CommitContext:
        held = self._held()
        return CommitContext(message=self.prompt if self.forced is None else "", turn=self.session.turn,
                             columns=tuple(self.columns), earlier=self._earlier_texts(), recent=self._recent(),
                             table_columns=tuple(str(column) for entry in summary_table.summaries(self.tables)
                                                 for column in entry.frame.columns),
                             guided=True, snapshot=self.snap, held=held["reason"] if held else None,
                             data=self.data, tables=self.tables)

    def _apply_update(self, listed: list, indices: list[int], label: str | None = None) -> tuple[list, list, list]:
        """The operations at `indices` through the commit, read at the revision of the step; the indices returned are
        those of `listed`. A wait or a Stop accepted here holds the rest of the turn. `label`: the field of the sheet
        the operations come from, named in place of the operations."""
        state = self.project.state
        results = write_project_update(state, [listed[i] for i in indices], expected_revision=self.read_revision,
                                       context=self._update_context())
        accepted, created, refused = [], [], []
        for group, result in results:
            mapped = [indices[i] for i in group]
            if result.applied:
                accepted.extend(mapped)
                created.extend(result.created)
            else:
                refused.append({"indices": mapped, "code": result.refusal.code, "detail": result.refusal.detail,
                                "operation": mapped[result.refusal.operation] if result.refusal.operation is not None
                                else None})
        # What the write itself added or changed, before the events of the program that follow it (a memory, a
        # withdrawal): the receipt of the sheet reads it (user decision of 25 November).
        self.changed = results[-1][1].state != state
        self.project.state = results[-1][1].state
        self._after_update([listed[i] for i in sorted(accepted)])
        for failure in refused:
            if failure["code"] == "answer_with_the_buttons" and failure["operation"] is not None:
                self._buttons_back(listed[failure["operation"]])
        if any(isinstance(listed[i], dict) and listed[i].get("op") == "confirm_structure"
               and listed[i].get("kind") == "time_order" and listed[i].get("value") is True for i in accepted):
            self._withdraw_other_orders()
        if state.revision == self.read_revision:
            # Sibling tool calls in the same model reply observe our own preceding writes in order.
            # An intervening external revision still invalidates every remaining write from that reply.
            self.read_revision = self.project.state.revision
        for name in (label or _operation_name(listed[i]) for i in accepted):
            if name in self.not_recorded:
                self.not_recorded.remove(name)
        for failure in refused:
            for i in failure["indices"]:
                name = label or _operation_name(listed[i])
                if name and name not in self.not_recorded:
                    self.not_recorded.append(name)
        return accepted, created, refused

    def _buttons_back(self, operation) -> None:
        """A written answer to a question of the application was refused: the buttons of that question are drawn
        again, with the calls that wait for it (the question as last delivered, also after other written messages)."""
        if not isinstance(operation, dict) or operation.get("op") != "confirm_structure":
            return
        remembered = {**getattr(self.project, "asked", {}), **{item["request_key"]: item for item in self.previous}}
        still_open = {item.request_key for item in self.project.state.requests
                      if item.by_button and item.status in ("open", "partially_answered")}
        written = {str(column).casefold() for column in operation.get("columns") or []}
        for key, item in remembered.items():
            if (key not in still_open or item.get("guide") is not None or item["counts"] is not None
                    or item["kind"] != operation.get("kind")
                    or {column.casefold() for column in item["columns"]} != written
                    or any(queued["request_key"] == key for queued in self.confirmations)):
                continue
            self.confirmations.append({**item, "language": None})
            if item["question"] not in self.questions:
                self.questions.append(item["question"])
            self.trace.append({"node": "project_confirmation", "outcome": "buttons_back"})

    def _withdraw_other_orders(self) -> None:
        """The user confirmed a real time order: the other questions on the time order still open and not in the queue
        of this answer are withdrawn; each is asked again when a calculation in that order is asked again."""
        queued = {item["request_key"] for item in self.confirmations}
        revision = self.project.state.dataset_revision
        keys = {item.request_key for item in self.project.state.requests
                if item.by_button and item.status == "open" and item.request_key not in queued
                and item.request_key.startswith("confirm|time_order|") and item.request_key.endswith(f"|{revision}")}
        result = withdraw_confirmations(self.project.state, keys,
                                        context=CommitContext(author="program", turn=self.session.turn))
        if result.applied:
            self.project.state = result.state
            for key in keys:
                getattr(self.project, "asked", {}).pop(key, None)
            self.trace.append({"node": "project_confirmation", "outcome": "other_orders_withdrawn", "count": len(keys)})

    def _resync(self, action) -> None:
        """The guide may publish its edges after our own write: the sibling calls still read our own revision."""
        synced = self.read_revision == self.project.state.revision
        action()
        if synced:
            self.read_revision = self.project.state.revision

    @staticmethod
    def _listed(call: dict) -> list:
        operations = (call.get("args") or {}).get("operations")
        return operations if isinstance(operations, list) else [operations]

    def _controls_first(self, calls: list[dict]) -> None:
        """Stop, a wait, an explanation only or a consultation, wherever they are in the group: applied before any
        adoption, proposal, execution or new use of the same group, so no other write of the group can change the
        revision they are read at."""
        self.early, self.early_sheet = {}, {}
        for call in calls:
            if self.updates_closed:
                continue
            if call.get("name") == sheet.TOOL:
                args = self._sheet_args(call)
                receipts = {name: self._sheet_field(name, args[name]) for name in sheet.CONTROLS if name in args}
                if receipts:
                    self.early_sheet[call["id"]] = receipts
                    self.trace.append({"node": "project_controls", "fields": {name: item["status"]
                                                                              for name, item in receipts.items()}})
                continue
            if call.get("name") != prompts.UPDATE_PROJECT or self._update_refused():
                continue
            listed = self._listed(call)
            indices = [index for index, item in enumerate(listed) if _control(item)]
            if indices:
                self.early[call["id"]] = self._apply_update(listed, indices)
                self.trace.append({"node": "project_controls", "accepted": sorted(self.early[call["id"]][0]),
                                   "refused": self.early[call["id"]][2]})
        if any(item[0] for item in self.early.values()) or any(
                item["status"] == "recorded" for receipts in self.early_sheet.values() for item in receipts.values()):
            self._resync(lambda: self._reposition("control"))

    def _update_refused(self) -> bool:
        return self.project.state.guide.started and not ACCEPT_UPDATE_PROJECT_ON_GUIDED_PATH

    @staticmethod
    def _sheet_args(call: dict) -> dict:
        """The fields sent; one sent as null or with a blank required quote counts as not sent (24 November)."""
        args = call.get("args")
        return {key: value for key, value in args.items()
                if value is not None and not sheet.blank(key, value)} if isinstance(args, dict) else {}

    def _sheet(self, call: dict) -> dict:
        """One receipt per field: recorded, already recorded or refused with its reason. The fields are applied one at
        a time in the order of the sheet, each with its own write; a refused field does not stop the others."""
        if self.updates_closed:
            self.early_sheet.pop(call["id"], None)
            return {"fields": {}, "refused": "The project sheet is closed for this turn.",
                    "define_facts": define_facts(self.project.state)}
        args = self._sheet_args(call)
        raw = call.get("args") if isinstance(call.get("args"), dict) else {}
        empty = [key for key, value in raw.items() if value is not None and sheet.blank(key, value)]
        receipts = dict(self.early_sheet.pop(call["id"], {}))
        allowed = sheet.exposed(self.position)
        for name in [key for key in args if key not in sheet.ORDER]:
            receipts[name] = _refused("unknown_field", f"{name} is not a field of the sheet.")
        for name in sheet.ORDER:
            if name not in args or name in receipts:
                continue
            if name not in allowed:
                receipts[name] = _refused("not_at_this_stage", f"{name} is filled later on the path.")
                continue
            receipts[name] = self._sheet_field(name, args[name])
        recorded = [name for name, item in receipts.items() if item["status"] == "recorded"]
        refused = [name for name, item in receipts.items() if item["status"] == "refused"]
        for name in refused:
            self._not_recorded(name)
        self.trace.append({"node": "project_sheet", "recorded": recorded,
                           "refused": [{"field": name, "code": receipts[name]["code"]} for name in refused],
                           "empty": empty})
        self._resync(lambda: self._reposition("update" if recorded else "refusal"))
        outcome = {"fields": receipts, "revision": self.project.state.revision,
                   "guide": {"stage": self.position.stage, "focus": self.position.focus,
                             "next_step": self.position.next_step},
                   "define_facts": define_facts(self.project.state)}
        if refused:  # the facts take the place of the report only for a field still not recorded at the end
            self.update_refusals += 1
            if self.update_refusals > 1:
                self.updates_closed = True
                self.trace.append({"node": "project_updates", "outcome": "closed"})
            outcome["note"] = SHEET_NOTE
        return outcome

    def _sheet_field(self, name: str, raw) -> dict:
        try:
            value = sheet.validate(name, raw)
            if name == "unavailable":
                return _refused("not_available_yet", "This field is not active yet.")
            operations = sheet.translate(name, value, self.project.state, self.position, message=self.prompt)
        except sheet.Refused as exc:
            return _refused(exc.code, exc.reason)
        _, created, refused = self._apply_update(operations, list(range(len(operations))), label=name)
        if refused:
            first = refused[0]
            return _refused(first["code"], (first["detail"] or first["code"])[:sheet.MAX_REASON])
        return {"status": "recorded" if self.changed else "already_recorded",
                **({"created": created} if created else {})}

    def _not_recorded(self, name: str) -> None:
        if name not in self.not_recorded:
            self.not_recorded.append(name)

    def _update(self, call: dict) -> dict:
        """A refused patch can be corrected once; after the second refusal only the project updates of this turn are
        closed (user decision of 3 November): the turn goes on and the user sees no technical note about them."""
        if self._update_refused():
            self.early.pop(call["id"], None)
            return {"refused": UPDATE_NOT_ON_GUIDED_PATH}
        if self.updates_closed:
            self.early.pop(call["id"], None)
            return {"applied": False, "accepted": [], "refused": "Project updates are closed for this turn.",
                    "define_facts": define_facts(self.project.state)}
        listed = self._listed(call)
        accepted, created, refused = (list(part) for part in self.early.pop(call["id"], ([], [], [])))
        done = set(accepted) | {index for failure in refused for index in failure["indices"]}
        rest = [index for index in range(len(listed)) if index not in done]
        if rest or not done:
            more = self._apply_update(listed, rest)
            accepted, created, refused = accepted + more[0], created + more[1], refused + more[2]
        outcome = "partial" if accepted and refused else "refused" if refused else "applied"
        self.trace.append({"node": "project_commit", "outcome": outcome, "accepted": sorted(accepted),
                           "refused": refused, **({"code": refused[0]["code"]} if refused else {})})
        self._resync(lambda: self._reposition("update" if accepted else "refusal"))
        receipt = {"applied": not refused, "accepted": sorted(accepted), "created": created,
                   "revision": self.project.state.revision,
                   "define_facts": define_facts(self.project.state)}
        if not refused:
            return receipt
        self.fact_refusal |= any(is_define_operation(listed[i]) or _operation_name(listed[i]) in QUESTION_OPERATIONS
                                 for failure in refused for i in failure["indices"])
        self.update_refusals += 1
        if self.update_refusals > 1:
            self.updates_closed = True
            self.trace.append({"node": "project_updates", "outcome": "closed"})
        return {**receipt, **refused[0], "refused": refused,
                "note": ("Only accepted operations were recorded. Project updates are now closed for this turn."
                         if self.updates_closed else "Only accepted operations were recorded. Correct it once, or go on.")}

    def _adopt(self, call: dict) -> dict:
        args = call.get("args") or {}
        held = self._held()  # Stop and the veto of the turn hold an adoption as they hold a calculation
        if held is not None:
            self.trace.append({"node": "guide_authority", "capability": "use_conversation_result",
                               "reason": held["reason"], "stage": self.position.stage})
            return {"adopted": False, "reason": held["reason"], "note": held["note"]}
        item = next((entry for entry in self.candidates if entry["ref"] == args.get("result_ref")), None)
        if item is None:
            return {"refused": "No such result among conversation_results."}
        entry = item["entry"]
        arguments = dict(entry["arguments"])
        if entry.get("scope", "").startswith("table:") and get_capability(entry["capability_id"]).dataset_required:
            arguments[summary_table.FIELD] = entry["scope"][6:]  # computed on a summary table: admitted on it
        if entry.get("scope_columns"):
            arguments["columns"] = list(entry["scope_columns"])
        try:
            proposal = Proposal(capability_id=entry["capability_id"], arguments=arguments,
                                question_ref=args.get("question_ref"), adoption=True)
        except ValidationError:
            return {"refused": "Invalid question reference."}
        fields = {"_question_ref": args.get("question_ref")}
        fit = self._fit(entry["capability_id"], arguments, fields, via="adoption", words=self.prompt)
        if fit is not None and not fit.accepted:
            return self._not_adopted(fit)
        record = admit_existing(self.project.state, proposal, message=self.prompt, data=self.data,
                                dataset_name=self.name, tables=self.tables, guide_snapshot=self.snap)
        if record.outcome not in ALLOWED:
            reason = record.reasons[0]
            return {"adopted": False, "reason": reason.code, "message": reason.message}
        if fit is not None:
            fit = self._fit(entry["capability_id"], arguments, fields, via="adoption", words=self.prompt, record=record)
            if not fit.accepted:
                return self._not_adopted(fit)
        work = {"status": WorkflowStatus.OK, "evidence": [{"capability_id": entry["capability_id"],
                                                           "arguments": entry["arguments"], "result": entry["payload"]}]}
        checks = {check.evidence_key: check.turn for check in self.session.investigation.checks}
        state = self.project.state
        result = record_run(state, record, work, source="conversation_mode",
                            source_turn=checks.get(item["key"]),
                            context=CommitContext(author="program", turn=self.session.turn))
        if not result.applied:
            return {"adopted": False, "reason": result.refusal.code if result.refusal else "not_recorded"}
        self.project.state = result.state
        self.project.run_keys[item["key"]] = result.created[0]
        self.trace.append({"node": "project_adopt", "outcome": record.outcome})
        self._link(result.created[0], "adopted")
        self._reposition("adopted")
        if state.revision == self.read_revision:  # as `_resync`: the sibling calls read our own revision (25 Nov.)
            self.read_revision = self.project.state.revision
        return {"adopted": True, "run": result.created[0], "outcome": record.outcome,
                "conclusions_allowed": list(record.conclusion_ceiling), "limits": list(record.limits)}

    def _not_adopted(self, fit) -> dict:
        task = guide_texts.NEXT_LABELS.get(self.position.next_step, self.position.next_step)
        stage = guide_texts.STAGE_LABELS.get(self.position.stage, "the exit reached")
        return {"adopted": False, "reason": "outside_current_task", "code": fit.code,
                "note": guide_texts.ADOPTION_OUT_OF_TASK.format(stage=stage, task=task, detail=fit.detail)}

    def _wait_for(self, record, question: str, waiting: dict) -> None:
        """The buttons of a question still open: the calls that wait for it are resumed after the click."""
        if not any(item.request_key == record.request_key and item.by_button
                   and item.status in ("open", "partially_answered") for item in self.project.state.requests):
            return
        if question not in self.questions:
            self.questions.append(question)
        self._held_direction(waiting)
        for item in self.confirmations:
            if item["request_key"] == record.request_key:
                if waiting not in item["calls"]:
                    item["calls"].append(waiting)
                return
        self.confirmations.append({"request_key": record.request_key, "kind": record.ask_kind,
                                   "columns": [] if record.ask_counts is not None else list(record.ask_columns),
                                   "counts": record.ask_counts, "yes_value": record.yes_value, "question": question,
                                   "calls": [waiting], "language": None})

    def _planned(self, name: str, args: dict, fields: dict) -> dict[str, Any] | None:
        """The arguments a one-sided test is recognised by: the written ones with the declared counts in place of those
        the model may leave out, as the plan reads them; the call shown and the call repeated go through the same path."""
        item = next((entry for entry in reversed(self.project.state.count_inputs)
                     if entry.id == fields.get("_count_input_ref")), None)
        counts = declared_counts(item, name) if item is not None else None
        try:
            _, arguments, _ = calls_to_plan([{"name": name, "args": {**args, **(counts or {}), "_execute": True},
                                              "id": "shown"}], [name])
        except ValueError:
            return None
        return arguments.get("s1")

    def _held_direction(self, waiting: dict) -> None:
        planned = self._planned(waiting["name"], waiting["args"], waiting["fields"])
        statement = direction_statement(waiting["name"], planned) if planned is not None else None
        if statement is not None and not any(item["args"] == planned for item in self.directions):
            self.directions.append({"name": waiting["name"], "args": planned, "statement": statement})

    def _shown(self, clicked: bool) -> list[dict[str, Any]]:
        """The one-sided tests the user has seen: the proposals waiting for their buttons and, for a written message
        only, the held tests whose direction the last answer stated."""
        shown = [{"name": item["name"], "args": planned} for item in self.waiting
                 if (planned := self._planned(item["name"], item["args"], item.get("fields", {}))) is not None]
        if not clicked and self.forced is None and self.resume is None:
            shown += [{"name": item["name"], "args": item["args"]} for item in self.project.directions_shown]
        return shown

    def _refusal(self, proposal: Proposal, record, waiting: dict | None = None) -> dict:
        fingerprint = _fingerprint(proposal, record, self.revision)
        reason = record.reasons[0]
        outcome = {"admitted": False, "outcome": record.outcome, "reason": reason.code, "message": reason.message,
                   "field": reason.field}
        if fingerprint in self.told:
            self.stop = "no_progress"
            self.trace.append({"node": "project_admission", "outcome": "no_progress", "code": reason.code})
            return {**outcome, "note": "Refused again for the same reason with no new facts: the turn stops here."}
        repeated = fingerprint in self.project.refused
        self.told.add(fingerprint)
        if not repeated:
            self.project.refused = [*self.project.refused, fingerprint][-MAX_REFUSED:]
        self.trace.append({"node": "project_admission", "outcome": record.outcome, "code": reason.code})
        if record.return_to_candidates:
            outcome["note"] = "Not available here: say so and do not replace it with a similar analysis."
        if record.outcome == "NEED_INFORMATION":
            if record.request_key and record.ask_question is not None:
                question = _question(record)
                if not record.already_asked:
                    result = request_confirmation(self.project.state, request_key=record.request_key, reason=question,
                                                  context=CommitContext(author="program", turn=self.session.turn))
                    if result.applied:
                        self.project.state = result.state
                    outcome["asked_user"] = question
                    outcome["note"] = ("The application asks the user, who answers with the buttons labelled “Yes” "
                                       "and “No” (in English) under your answer; go on with independent work and do "
                                       "not record the answer yourself.")
                else:
                    outcome["note"] = ("Already asked: the user answers with the buttons labelled “Yes” and “No” (in "
                                       "English) under your answer; do not ask again and do not record the answer "
                                       "yourself.")
                if waiting is not None:
                    self._wait_for(record, question, waiting)
            elif record.already_asked:
                outcome["note"] = ("Already asked: wait for the user's answer and do not ask again. If the user "
                                   "answered in this message, record it quoting their words.")
            if record.valid_values:
                outcome["valid_values"] = record.valid_values
        shown = (record.outcome == "NEED_INFORMATION" and record.request_key is not None
                 and any(item["request_key"] == record.request_key for item in self.confirmations))
        if repeated and not shown:  # its buttons are drawn: the note above stands (user decision of 25 November)
            outcome["note"] = ("Refused earlier for the same reason, and nothing new changed it: do not propose it "
                               "again; choose another useful action or answer.")
        label = (record.outcome, reason.code) in (("NEED_INFORMATION", "information_missing"),  # not given
                                                  ("DENY_TECHNICAL", "contract_violated"))  # not a value of its column
        if label and waiting is not None and self._hold_label(waiting, reason.field):
            outcome["note"] = LABEL_NOTE
        return outcome

    def _hold_label(self, waiting: dict, field: str | None) -> bool:
        """Keeps a call whose only problem is the value to count for the buttons of that value: one per value of its
        column, read with their type from the data, when the column has at most `MAX_LABEL_BUTTONS` values."""
        capability = get_capability(waiting["name"])
        if field not in LABEL_FIELDS or capability is None or self.data is None:
            return False
        spec = next((item for item in capability.parameters if item.name == field), None)
        column = (summary_table.label_column(waiting["args"].get(summary_table.FIELD), self.data)
                  if field == summary_table.LABEL_FIELD else
                  waiting["args"].get(spec.level_of) if spec is not None and spec.level_of else None)
        if column not in self.data.columns:
            return False
        values = label_levels(self.data[column])
        if not values or len(values) > MAX_LABEL_BUTTONS:
            return False
        call = {key: waiting[key] for key in ("name", "args", "fields", "message")}
        if not any(item["call"] == call for item in self.label_waits):
            self.label_waits.append({"call": call, "field": field, "levels": values})
        return True

    def _label_choice(self) -> dict[str, Any] | None:
        """The only call held by its value to count, when nothing else waits for a button and it did not run after."""
        if len(self.label_waits) != 1 or self.proposed or self.confirmations:
            return None
        held = self.label_waits[0]
        if any(item["capability_id"] == held["call"]["name"] for item in self.executed):
            return None
        return held

    def analyse(self, call: dict, *, clicked: bool = False, message: str | None = None, via: str = "message",
                task: dict | None = None) -> dict:
        """One analysis call; what the model receives back is also a source of the numbers check of the answer. A
        question reference that names no question of the project (empty, or a name for a question not created yet) is
        left out: a result linked to a question that does not exist could never be linked to the real one."""
        args = dict(call.get("args") or {})
        ignored = args.get("_question_ref")
        if (ignored is not None and find(self.project.state.questions, ignored) is None
                and self.project.state.guide.started):
            outcome = self._unknown_question(call["name"], ignored, via)
            self.received["sources"].append(outcome)
            return outcome
        if ignored is not None and find(self.project.state.questions, ignored) is None:
            args.pop("_question_ref")
            call = {**call, "args": args}
        else:
            ignored = None
        outcome = self._analyse(call, clicked=clicked, message=message, via=via, task=task)
        if ignored is not None:
            outcome = {**outcome, "question_ref_ignored": f"{ignored!r} is not a question of the project: this result "
                                                          "is linked to no question."}
        self.received["sources"].append(outcome)
        return outcome

    def _unknown_question(self, name: str, ref: Any, via: str) -> dict:
        """On the guided path the question an analysis serves is checked like its other parameters: an explicit
        reference to a question the project does not have stops the attempt (nothing proposed or run)."""
        question = guide.primary_question(self.project.state)
        self.trace.append({"node": "guide_task", "capability": name, "via": via, "check": "requested",
                           "accepted": False, "code": "question_not_in_project", "stage": self.position.stage,
                           "focus": self.position.focus, "task": self.position.next_step, "question": str(ref),
                           "question_version": None, "current_question": question.id if question else None,
                           "plan": None, "revision": self.project.state.revision, "data": self.snap.dataset_revision})
        return {"admitted": False, "reason": "question_not_in_project",
                "note": guide_texts.UNKNOWN_QUESTION.format(ref=ref, current=question.id if question else "none")}

    def _analyse(self, call: dict, *, clicked: bool = False, message: str | None = None, via: str = "message",
                 task: dict | None = None) -> dict:
        held = self._held()  # Stop and the veto of the turn come before any admission, proposal or execution
        if held is not None:
            self.trace.append({"node": "guide_authority", "capability": call["name"], "reason": held["reason"],
                               "stage": self.position.stage})
            return held
        name, raw = call["name"], dict(call.get("args") or {})
        execute = raw.pop("_execute", False)
        fields = {key: raw.pop(key) for key in list(raw)
                  if key in prompts.PROJECT_FIELDS or key in prompts.COUNT_FIELD or key in prompts.DOE_FIELD}
        try:
            proposal = Proposal(capability_id=name, arguments=raw, question_ref=fields.get("_question_ref"),
                                user_words=fields.get("_user_words"), exploratory=bool(fields.get("_exploratory")),
                                conditions_assessed=bool(fields.get("_conditions_assessed")),
                                measurement_system=bool(fields.get("_measurement_system")),
                                count_input_ref=fields.get("_count_input_ref"), doe_table=fields.get("_doe_table"))
        except ValidationError:
            self.invalid += 1
            if self.invalid > 1:
                self.stop = "invalid"
            return {"admitted": False, "reason": "invalid_fields", "message": "The fields of the project are not valid."}
        words = self.prompt if message is None else message
        fit = self._fit(name, raw, fields, via=via, words=words)
        if fit is not None and not fit.accepted:  # before any question of confirmation, proposal or execution
            return self._outside(name, raw, fit, fields, words)
        record = admit(self.project.state, proposal, message=words, data=self.data, dataset_name=self.name,
                       tables=self.tables, guide_snapshot=self.snap)
        if record.outcome not in ALLOWED:
            waiting = {"name": name, "args": raw, "fields": fields, "message": words, "execute": execute,
                       "clicked": clicked}
            outcome = self._refusal(proposal, record, waiting)
            if record.doe_code is not None and not outcome.get("note", "").startswith("Refused again"):
                note = self._doe_question(record, proposal, waiting)
                if note is not None:
                    outcome["note"] = note
            self._reposition("refusal")
            return outcome
        if fit is not None:  # the resolved arguments, the source and the revisions the admission found
            if record.input_kind == "summary_table" and guide.table(self.snap, record.input_ref) is None:
                # made by this admission: the task and the link read the provenance of its columns
                self.snap = self.snap.model_copy(update={"tables": guide.snapshot(None, tables=self.tables).tables})
            fit = self._fit(name, raw, fields, via=via, words=words, record=record)
            if not fit.accepted:
                return self._outside(name, raw, fit, fields, words)
            served = {key: value for key, value in fit.identity().items() if key != "stage"}
            if task is not None and {key: task.get(key) for key in served} != served:
                self.trace.append({"node": "guide_authority", "capability": name, "reason": "proposal_outdated",
                                   "stage": self.position.stage, "question": fit.question_ref})
                return {"admitted": False, "reason": "proposal_outdated", "note": guide_texts.OUTDATED_PROPOSAL}
        why = self._authority(record, fields, clicked, words)
        if record.reusable_run is not None:  # never a new calculation: the result already in the project is cited
            self.trace.append({"node": "guide_authority", "capability": name, "reason": why or "existing_result",
                               "stage": self.position.stage, "reused": record.reusable_run})
            return self._reuse(record)
        pending = {"name": name, "args": raw, "fields": fields, "message": words,
                   **({"task": fit.identity()} if fit is not None else {}),
                   **({"source": record.input_ref} if record.input_kind in ("structured_table", "summary_table")
                      and record.input_ref else {})}
        if not clicked and why != "request" and self._cancelled_before(name, raw):
            self.trace.append({"node": "guide_authority", "capability": name, "reason": "cancelled_before"})
            return {"admitted": True, "run": None, "proposed": False,
                    "note": "The user cancelled this proposal on the same data: do not propose it again."}
        if not clicked:
            plan, step_arguments, _ = calls_to_plan([{"name": name, "args": {**record.arguments, "_execute": True,
                                                                            **({"columns": list(record.scope_columns)}
                                                                               if record.scope_columns else {})},
                                                      "id": "probe"}], [name])
            anchors = unanchored_parameters(plan, step_arguments, user_texts=self._user_texts(),
                                            shown=self.project.shown_arguments(), results=self.current)
            if anchors:
                self.proposed.append(pending)
                self.unanchored += [(name, issue.field, repr(step_arguments["s1"][issue.field])) for issue in anchors]
                return {"admitted": True, "run": None, "proposed": True,
                        "note": "Values the user never gave: " + ", ".join(issue.field for issue in anchors)
                                + ". Ask the user for them; nothing ran."}
            if not execute or record.needs_button:
                self.proposed.append(pending)
                self.kind = self.kind or "proposal"
                return {"admitted": True, "run": None, "proposed": True, "assisted": record.needs_button,
                        "note": "Shown to the user with a button: it runs only if the user clicks it.",
                        "conclusions_allowed": list(record.conclusion_ceiling), "limits": list(record.limits)}
            if unconfirmed_directions(plan, step_arguments, prompt=words, shown=self._shown(clicked)):
                self.proposed.append(pending)
                self.kind = "direction"
                return {"admitted": True, "run": None, "proposed": True,
                        "note": "One-sided test: the user confirms its direction with a button; nothing ran."}
            if why is None:
                self.proposed.append(pending)
                self.kind = self.kind or "proposal"
                self.trace.append({"node": "guide_authority", "capability": name, "reason": None,
                                   "stage": self.position.stage, "question": self.position.question_ref})
                return {"admitted": True, "run": None, "proposed": True, "note": guide_texts.NOT_AUTHORISED,
                        "conclusions_allowed": list(record.conclusion_ceiling), "limits": list(record.limits)}
        if self.calculations >= MAX_CALCULATIONS:
            self.stop = "calculations"
            return {"admitted": True, "run": None, "note": "The calculations of this turn are used up: nothing ran."}
        self.trace.append({"node": "guide_authority", "capability": name, "reason": why, "stage": self.position.stage,
                           "question": self.position.question_ref, "revision": self.project.state.revision})
        return self._execute(record, clicked)

    def _reuse(self, record) -> dict:
        run = find(self.project.state.runs, record.reusable_run)
        if record.question_ref is not None and not any(use.run_ref == run.id and use.question_ref == record.question_ref
                                                       for use in self.project.state.uses):
            result = commit(self.project.state, [LinkResult(op="link_result", run_ref=run.id,
                                                            question_ref=record.question_ref)],
                            expected_revision=self.project.state.revision,
                            context=CommitContext(author="program", turn=self.session.turn))
            if result.applied:
                self.project.state = result.state
        self.trace.append({"node": "project_admission", "outcome": "reused", "run": run.id})
        self.reused_runs.append(run.id)
        self._link(run.id, "reused")
        self._reposition("reused")
        return {"admitted": True, "run": run.id, "reused": True, "result": _result_for_model(_payload(run)),
                "conclusions_allowed": list(run.conclusion_ceiling), "limits": list(run.limits)}

    def _execute(self, record, clicked: bool) -> dict:
        try:
            work = execute_admitted(record, self.data, self.name, self.evidence, self.tables, self.artifacts,
                                    clicked=clicked)
            if (work.get("status") == WorkflowStatus.SYSTEM_ERROR and not work.get("evidence")
                    and any(str(item.get("code")) in (IssueCode.EXECUTION_ERROR.value, str(IssueCode.EXECUTION_ERROR))
                            for item in work.get("validation_errors", []))):
                self.trace.append({"node": "project_execution", "outcome": "retried"})  # the same input, once
                work = execute_admitted(record, self.data, self.name, self.evidence, self.tables, self.artifacts,
                                        clicked=clicked)
        except ValueError as exc:
            return {"admitted": True, "run": None, "refused": str(exc)}
        self.calculations += 1
        result = record_run(self.project.state, record, work, context=CommitContext(author="program",
                                                                                    turn=self.session.turn))
        run_id = None
        if result.applied:
            self.project.state = result.state
            run_id = result.created[0]
            self.new_runs.append(run_id)
        index = len(self.executed) + 1
        renamed = {}
        for item in work.get("evidence", []):
            step = f"p{index}"
            renamed[item["step_id"]] = step
            self.executed.append({**item, "step_id": step})
        for old, new in renamed.items():
            if old in work.get("evidence_keys", {}):
                self.evidence_keys[new] = work["evidence_keys"][old]
                if run_id is not None:
                    self.project.run_keys[work["evidence_keys"][old]] = run_id
            if old in work.get("artifact_ids", {}):
                self.artifact_ids[new] = work["artifact_ids"][old]
        self.warnings += [{**item, "step_id": renamed.get(item.get("step_id"), item.get("step_id"))}
                          for item in work.get("validation_warnings", [])]
        keys = {new: self.evidence_keys[new] for new in renamed.values() if new in self.evidence_keys}
        self.session.evidence_keys = list(dict.fromkeys([*self.session.evidence_keys, *keys.values()]))[-25:]
        _record_checks(self.session, {"evidence": [item for item in self.executed if item["step_id"] in keys],
                                      "evidence_keys": keys})
        evidence = [item for item in self.executed if item["step_id"] in renamed.values()]
        self.new_facts = merged(self.new_facts, capability_facts(evidence))
        self.trace.append({"node": "project_execution", "outcome": "succeeded" if evidence else "failed",
                           "capability": record.capability_id})
        self._link(run_id, "executed")
        self._reposition("executed")
        issues = [item.get("message") for item in work.get("validation_errors", [])]
        return {"admitted": True, "run": run_id, "status": "succeeded" if evidence else "failed",
                "outcome": record.outcome, "protocol_mode": record.protocol_mode,
                "conclusions_allowed": list(record.conclusion_ceiling), "limits": list(record.limits),
                **({"issues": issues} if issues else {}),
                "result": _result_for_model(evidence[0]["result"]) if evidence else None}

    # ------------------------------------------------------------------ the answer
    def texts(self) -> tuple[dict[str, str], dict[str, str]]:
        project, conversation, outcome = project_notes(self.model, self.session.note_texts, self.project.notes,
                                                       self.tag())
        if outcome:
            self.trace.append({"node": "note_language", "outcome": outcome, "language": self.tag()})
        self.received["notes_language"] = self.tag() if outcome in ("", "translated") and not english(self.tag()) else "en"
        return project, conversation

    def _entries(self) -> list[dict]:
        stored = [current_entry(self.evidence, key, self.revision, self.tables)
                  for key in dict.fromkeys([*self.session.evidence_keys, *self.evidence_keys.values()])]
        return [{"capability_id": entry["capability_id"], "arguments": entry["arguments"], "result": entry["payload"]}
                for entry in stored if entry is not None] + self.manual_view

    def _checked(self, prose: str) -> str:
        entries = self._entries()
        self.received["entries"], self.received["reading"] = entries, None
        facts = merged(self.received.get("facts", []), self.new_facts)
        if not prose or not reading_needed(entries, facts):
            return prose
        known = any(item.establishes_equivalence for item in self.project.state.external_results)

        def read(text: str):
            reading = read_project_answer(self.model, text)
            self.trace.append({"node": "answer_check", "outcome": "failed"} if reading is None else
                              {"node": "answer_check", "outcome": "read", **reading.model_dump()})
            return reading

        def rewrite(instruction: str) -> str:
            response = self._write([*self.base, *self.steps, AIMessage(content=prose),
                                    SystemMessage(content=instruction + self._language_line())])
            return "" if _calls(response) else _clean_prose(_text(response))

        shown, reading, outcome, appended = checked(prose, facts=facts, new_result=bool(self.new_facts),
                                                    equivalence_known=known, read=read, rewrite=rewrite,
                                                    texts=self.texts)
        self.received["reading"] = reading
        if outcome:
            self.trace.append({"node": "consistency", "outcome": outcome})
        if outcome == "fallback" or appended:
            self.trace.append({"node": "note", "kind": "fixed_text" if outcome == "fallback" else "fact",
                               "language": self.received.get("notes_language", "en"),
                               "text": shown if outcome == "fallback" else appended})
        return shown

    def _details(self, prose: str) -> str:
        parts = []
        if self.stop:
            parts.append(prompts.STOP_NOTE.format(reason=prompts.STOPPED[self.stop]))
        if self.confirmations:  # one question: the one the Yes/No buttons answer; the others wait in the queue
            parts.append("To go on, the application needs your answer:\n- " + self.confirmations[0]["question"]
                         + "\nAnswer with the `Yes` and `No` buttons below; the questions are asked in turn.")
        parts += [HELD_DIRECTION.format(statement=item["statement"]) for item in self.directions]
        parts += self.page_notes
        if not prose and self.executed:
            parts.append(_result_lines({"evidence": self.executed}))
        warnings, _ = _result_warnings({"evidence": self.executed, "validation_warnings": self.warnings})
        limits = [limit for run_id in self.new_runs for limit in find(self.project.state.runs, run_id).limits
                  if limit not in MANIFEST[find(self.project.state.runs, run_id).capability_id].limits]
        if warnings or limits:
            parts.append("Limitations and warnings:\n" + "\n".join(f"- {item}" for item in dict.fromkeys([*limits,
                                                                                                         *warnings])))
        task = guide_texts.NEXT_LABELS.get(self.position.next_step, self.position.next_step.replace("_", " "))
        for kept, text in ((True, guide_texts.KEPT_FOR_LATER), (False, guide_texts.NOT_RUN_NOW)):
            rows = [f"- {get_capability(item['name']).name}"
                    + (f": {described}" if (described := _describe(get_capability(item['name']), item["args"])) else "")
                    for item in self.deferred if get_capability(item["name"]) is not None
                    and bool(item.get("lead")) is kept]
            if rows:  # «kept for later» only for what the project now holds as the user's lead
                parts.append(text.format(task=task) + "\n" + "\n".join(rows))
        reused = [find(self.project.state.runs, run_id) for run_id in dict.fromkeys(self.reused_runs)]
        if reused:
            parts.append(guide_texts.REUSED_LINE + "\n" + "\n".join(
                f"- {get_capability(run.capability_id).name} ({run.id})" for run in reused if run is not None))
        if self.proposed:
            rows = [f"- {get_capability(item['name']).name}: "
                    + (_describe(get_capability(item['name']), item["args"]) or "default parameters")
                    for item in self.proposed]
            parts.append("Proposed analyses, nothing run:\n" + "\n".join(rows)
                         + "\nYou can run them with the buttons below or correct them.")
        return "\n\n".join(parts)

    def _refusal_shown(self) -> bool:
        """A Define fact or a question refused in the turn, or, on the guided path, any operation refused and not
        recorded later in the turn: the application's facts take the place of the model's report."""
        return self.fact_refusal or (self.project.state.guide.started and bool(self.not_recorded))

    def _review_minimum(self, answer: str) -> str:
        """A review due is given once per signature: by the model when it wrote the answer; otherwise (provider down,
        budget or no progress before the answer) the application writes its deterministic minimum now and keeps the
        interpretation due for a later turn. A technical failure is an obstacle of the application, not the user's."""
        if self.guard.get("blocked") or self.action_work is not None:
            return answer
        signature = guide.review_signature(self.project.state, self.position)
        if self.failed:
            self._commit([{"op": "set_obstacle", "kind": "technical", "requirement": "model", "reason": "provider_failed"}])
        elif self.project.state.guide.obstacle is not None and self.project.state.guide.obstacle.kind == "technical":
            self._commit([{"op": "set_obstacle", "clear": True}])
        if not self._review_due():
            return answer
        if self.failed or not self.received.get("prose"):
            self._commit([{"op": "mark_review", "which": "due", "signature": signature}])
            self.trace.append({"node": "guide_review", "outcome": "deterministic", "signature": signature})
            return answer + "\n\n" + guide_texts.local_summary(self.project.state, self.position, technical=True)
        self._commit([{"op": "mark_review", "which": "shown", "signature": signature},
                      {"op": "mark_review", "which": "due", "signature": None}])
        self.trace.append({"node": "guide_review", "outcome": "shown", "signature": signature})
        return answer

    def _delivered(self, queue: list[dict]) -> None:
        """Only the question presented with the buttons is delivered: it counts once when its buttons are drawn (a
        question delivered again after a withdrawal is shown again); a question still in the queue is not asked yet.
        A question of the guide that was waiting when the turn began and is no longer asked, never answered, is
        withdrawn: memory, buttons and open question agree, and it may come back once in its stage."""
        context = CommitContext(author="program", turn=self.session.turn)

        def remember(guide_item: dict, outcome: str) -> None:
            self.project.state = remember_shown(self.project.state, requirement=guide_item["requirement"],
                                                subject=guide_item["subject"], revisions=tuple(guide_item["revisions"]),
                                                outcome=outcome, context=context).state

        kept = {item["request_key"] for item in queue}
        for item in self.previous:
            guide_item = item.get("guide")
            if guide_item is None or item["request_key"] in kept:
                continue
            found = guide.asked(self.project.state, guide_item["requirement"], guide_item["subject"],
                                guide_item["revisions"])
            if found is not None and found.outcome == "shown":
                remember(guide_item, "withdrawn")
                self.trace.append({"node": "guide_question", "outcome": "withdrawn",
                                   "requirement": guide_item["requirement"]})
        head = queue[0] if queue else None
        guide_item = head.get("guide") if head is not None else None
        if guide_item is not None:
            found = guide.asked(self.project.state, guide_item["requirement"], guide_item["subject"],
                                guide_item["revisions"])
            if found is None or found.outcome == "withdrawn":
                remember(guide_item, "shown")

    def answer(self, _state: Route) -> Route:
        session, project = self.session, self.project
        own: list[str] = []
        delivered = None
        if not self.guard.get("blocked") and not self.failed and self.action_work is None:
            self._page_questions()
        if self.guard.get("blocked"):
            answer = BLOCKED
        elif self.failed:
            answer = MODEL_FAILED + guide_fallback()
        elif self.action_work is not None:
            answer = self.action_work["final_response"]
            session.pending_action = self.action_work.pop("pending_action", None)
            session.result_choice = self.action_work.pop("result_choice", None)
        else:
            # After a refused write, the receipt is authoritative even if the writer claims success.
            refused = self._refusal_shown()
            prose = "" if refused else self._checked(self.final)
            _, start, tail = prose.partition("<open_question>")
            question_text, end, after = tail.partition("</open_question>")
            delivered = question_text.strip() if start and end and not after.strip() else None
            if delivered is not None and self.confirmations:  # one question: the buttons of the application ask it
                prose, delivered = prose.partition("<open_question>")[0].strip(), None
                self.trace.append({"node": "guide_question", "outcome": "prose_question_dropped_for_buttons"})
            prose = prose.replace("<open_question>", "").replace("</open_question>", "").strip()
            self.received["prose"] = prose
            details = self._details(prose)
            answer = "\n\n".join(item for item in (prose, details) if item)
            if not answer and not refused:
                answer = "No calculation was run. Tell me how you want to proceed."
            if self.manual_view:
                answer = _with_provenance(answer, self.manual_view, [*self.current, *self.executed])
            if prose:
                self.received["results"] = _result_lines({"evidence": self.executed}) if self.executed else ""
                answer = _with_grounding(answer, self.received, session, self.prompt, self.data, bool(self.executed),
                                         lambda: self.texts()[1], self.trace)
            own.append(prose)
            notes = []
            if any(item["capability_id"] == "normal_capability" for item in self.executed):
                notes.append(self.texts()[0]["capability_single_sigma"])
            stage = self.position.stage
            if stage is not None and not self.position.stopped and project.shown_phase != self.position.phase:
                notes.append(phase_line(self.texts()[0], self.position.phase, guide_texts.stage_reason(self.position)))
                project.shown_phase = self.position.phase
            if notes:
                answer += "\n\n" + "\n\n".join(notes)
                if self.received.get("notes_language") not in (None, "en"):
                    own += notes
                self.trace += [{"node": "note", "kind": "project", "language": self.received.get("notes_language", "en"),
                                "text": text} for text in notes]
        if self.action_work is None and not self.guard.get("blocked") and self._refusal_shown():
            answer = "\n\n".join(["Current project facts", *define_fact_lines(project.state),
                                   guide_texts.question_line(project.state),
                                   *([guide_texts.not_recorded_line(self.not_recorded)] if self.not_recorded else []),
                                   answer])
        answer = self._review_minimum(answer)
        if self.cancelled_action is not None:
            answer = cancelled_notice(self.cancelled_action, self.ports) + "\n\n" + answer
        own += [item["text"] for item in self.trace if item.get("node") == "note"]
        answer = localized(None if self.failed else self.model, session.app_texts, self.tag(), answer, own,
                           self.columns, self.trace, extra=PRETRANSLATED, any_quotes=True, protect=True)
        project.directions_shown = self.directions if self.action_work is None else []
        if not self.guard.get("blocked") and self.action_work is None:
            project.pending = self.proposed
            project.pending_kind = (self.kind or "proposal") if self.proposed else None
            project.unanchored = self.unanchored
            project.label_choice = None
            if (held := self._label_choice()) is not None:
                project.pending, project.pending_kind, project.unanchored = [held["call"]], "label", []
                project.label_choice = {"field": held["field"], "levels": held["levels"]}
                self.trace.append({"node": "project_label", "outcome": "buttons", "field": held["field"],
                                   "values": len(held["levels"])})
            project.pending_language = self.language
            project.confirmations = [{**item, "language": item["language"] or self.language}
                                     for item in self.confirmations]
            self._delivered(project.confirmations)
            project.asked = {**getattr(project, "asked", {}), **{item["request_key"]: item for item in project.confirmations
                                                                 if item.get("guide") is None}}
            project.delivered = question_identity(project.confirmations[0]) if project.confirmations else None
            question = project.confirmations[0]["question"] if project.confirmations else None
            if not question and delivered and delivered in answer:
                question = delivered
            if not question:
                question = next((req.reason for req in reversed(project.state.requests)
                                 if req.status in ("open", "partially_answered") and req.reason in answer), None)
            lapsed = ({item.get("question") for item in self.previous}
                      - {item.get("question") for item in project.confirmations} - {None})
            if question or (self.resume is not None and not project.confirmations) or \
                    project.state.guide.open_question in lapsed:  # its buttons went: no longer the open question
                project.state = delivered_question(project.state, question, turn=session.turn)
            if self.forced is None and self.resume is None:
                project.entered = False
        methods = [get_capability(item["capability_id"]).name
                   + (f" ({args})" if (args := _describe(get_capability(item["capability_id"]), item["arguments"],
                                                         item.get("scope_columns"))) else "")
                   for item in self.executed]
        if not self.guard.get("blocked"):
            session.remember(self.prompt, answer, bool(self.executed), methods,
                             [calculation_key(item["capability_id"], item["arguments"]) for item in self.executed])
        self.trace.append({"node": "project_budget", "outcome": self.stop or "answered", "model_calls": self.model.calls,
                           "choices": self.choices, "calculations": self.calculations})
        self.work = {
            "status": WorkflowStatus.OK if not self.failed else WorkflowStatus.SYSTEM_ERROR,
            "final_response": answer, "scope_guard": self.guard, "trace": self.trace, "evidence": self.executed,
            "evidence_keys": self.evidence_keys, "artifact_ids": self.artifact_ids,
            "validation_warnings": self.warnings, "plan": None, "proposal": bool(self.proposed),
            "project_revision": project.state.revision, "model_calls": self.model.calls,
            "guide": {"stage": self.position.stage, "focus": self.position.focus, "next": self.position.next_step,
                      "outcome": self.position.outcome, "stopped": self.position.stopped},
            **({"action_result": self.action_work.get("action_result"), "action_turn": True,
                "action_id": self.action_work.get("action_id")}
               if self.action_work is not None else {}),
        }
        return {"route": "end"}


def run_project(page, prompt: str, model, ports=None, *, forced: list[dict] | None = None,
                resume: dict | None = None) -> dict:
    """One turn of the project mode on the page state (`forced`: the proposals of a clicked button; `resume`: the
    question answered with Yes/No, with the value it records and the calls that waited for it)."""
    turn = Turn(page, prompt, model, ports, forced, resume)
    graph = StateGraph(Route)
    for name, node in (("receive", turn.receive), ("scope_guard", turn.scope), ("step", turn.step), ("act", turn.act),
                       ("forced", turn.forced_calls), ("resume", turn.resumed), ("close", turn.close),
                       ("answer", turn.answer)):
        graph.add_node(name, node)
    graph.add_edge(START, "receive")
    graph.add_conditional_edges("receive", lambda state: state["route"],
                                {"guard": "scope_guard", "forced": "forced", "resume": "resume"})
    graph.add_conditional_edges("scope_guard", lambda state: state["route"], {"blocked": "answer", "step": "step"})
    graph.add_conditional_edges("step", lambda state: state["route"],
                                {"act": "act", "step": "step", "close": "close", "answer": "answer"})
    graph.add_conditional_edges("act", lambda state: state["route"],
                                {"step": "step", "close": "close", "answer": "answer"})
    graph.add_edge("forced", "close")
    graph.add_edge("resume", "close")
    graph.add_edge("close", "answer")
    graph.add_edge("answer", END)
    graph.compile().invoke({}, config={"recursion_limit": RECURSION_LIMIT})
    turn.project.seen_inputs = inputs_of(page)  # the buttons of this turn belong to these data
    return turn.work
