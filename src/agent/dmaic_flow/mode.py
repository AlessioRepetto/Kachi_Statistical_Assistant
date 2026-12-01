"""Entering and leaving the project mode, and the functions the page and the benches call whatever the active mode.

Entering, leaving and deleting the project are events of the program produced by the user's command, never a message
read by the model. In each turn exactly one mode answers. With the conversational mode active, the functions below call
those of `conversation.py` unchanged. Dataset, tables, validated results, manual-page results and report are common;
the project mode writes its messages and the keys of its results in the same fields of the conversational session.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import MutableMapping
from typing import Any
from uuid import uuid4

from src.agent.app_texts import localized
from src.agent.conversation import (
    CANCELLED_PROPOSAL, LABEL_CHOICE, STALE_CHOICE, _publish, _session, calculation_key, pending_choices,
    run_conversation_decision_turn, run_conversation_turn,
)
from src.agent.conversation_recovery import PRETRANSLATED
from src.agent.dmaic_flow import guide, guide_texts, stage_graph
from src.agent.dmaic_flow.commit import CommitContext, commit, dataset_changed, delivered_question, remember_shown
from src.agent.dmaic_flow.loop import (
    MODE_KEY, PAGE_DOE_COPY, PAGE_DOE_REF, PAGE_FMEA_REF, PROJECT_KEY, PROPOSAL_MEMORY, ProjectSession, guided_position,
    inputs_of, new_session, page_doe, page_doe_copied, page_fmea, page_question_due, proposal_subject,
    correct_page_fmea, projected_state, proposal_reads, question_identity, run_project,
)
from src.agent.dmaic_flow.loop import PAGE_DOE_KEY
from src.agent.dmaic_flow.panel import panel_lines
from src.agent.hypothesis_direction import direction_statement
from src.agent.schemas import WorkflowStatus
from src.agent.validation import dataset_fingerprint

CONVERSATION, PROJECT = "conversation", "project"
ENTERED = "Start DMAIC project."
LEFT = "Leave DMAIC project."
ENTERED_NOTICE = ("DMAIC project mode is on from your next message. The conversation, the data, the results and the "
                  "report stay as they are.")
RESUMED_NOTICE = "DMAIC project mode is on from your next message: the project is resumed where you left it."
LEFT_NOTICE = ("Conversational mode is on from your next message. The DMAIC project is kept: it resumes when you start "
               "it again.")
CANCELLED_NOTICE = "The proposals and actions waiting for confirmation were cancelled: their buttons belonged to the other mode."
DELETED_NOTICE = "The DMAIC project was deleted. The conversation, the data, the results and the report stay as they are."
STOPPED_NOTICE = "The DMAIC project is stopped: nothing runs until you resume it."
RESUME_NEEDED = "The project stays stopped: only Resume DMAIC project lifts the stop."
STOP_LINE = "Stop DMAIC project."
RESUME_LINE = "Resume DMAIC project."
SUM_UP_LINE = "Sum up the project."
STOP_DONE = "The DMAIC project is stopped: nothing runs and nothing is proposed until you resume it."
RESUME_DONE = "The DMAIC project is resumed: the path is checked again from the start."
NOT_STOPPED = "The DMAIC project is not stopped."
NO_PROJECT = "There is no DMAIC project."
STALE_COMMAND = "This command is no longer current: nothing was done."
COMMAND_LABELS = {"enter": "Start DMAIC project", "sum_up": "Sum up the project", "stop": "Stop DMAIC project",
                  "resume": "Resume DMAIC project", "leave": "Leave DMAIC project"}
MODE_LINES = {CONVERSATION: "Mode: conversation.", PROJECT: "Mode: DMAIC project."}
DATA_CHANGED_LINE = ("The data changed after your last message: what depends on them is checked again at your next "
                     "message, and a choice drawn on data that changed is no longer offered.")
# The files of the FMEA and DOE pages: visible in the panel at once, asked about in the stage of their branch.
PAGE_FMEA_LINE = "The FMEA page holds a table {state}: it is proposed with Yes/No {when}."
PAGE_DOE_LINE = "The DOE page holds a file not yet available to the assistant, “{name}”: it is proposed with Yes/No {when}."
PAGE_WHEN = {"now": "at your next message", "fmea_page": "when the project is at Analyze, hypotheses",
             "doe_page": "when the DOE branch is open in Analyze, verification",
             "stopped": "after “Resume DMAIC project”, in the stage of its branch"}
FMEA_PAGE_NOW = PAGE_FMEA_LINE.format(state=guide_texts.FMEA_PAGE_STATES["new"], when=PAGE_WHEN["now"])
FMEA_PAGE_LATER = PAGE_FMEA_LINE.format(state=guide_texts.FMEA_PAGE_STATES["new"], when=PAGE_WHEN["fmea_page"])
DOE_PAGE_LATER = PAGE_DOE_LINE.replace("{when}", PAGE_WHEN["doe_page"])
ONE_SIDED = frozenset({"greater", "less"})


def active_mode(state: MutableMapping[str, Any]) -> str:
    return PROJECT if state.get(MODE_KEY) == PROJECT and state.get(PROJECT_KEY) is not None else CONVERSATION


def project_of(state: MutableMapping[str, Any]) -> ProjectSession | None:
    project = state.get(PROJECT_KEY)
    return project if isinstance(project, ProjectSession) else None


def project_turn(project: ProjectSession) -> int:
    """The turns of the project, its own count: Clear starts a new conversation at turn 0, the project goes on."""
    return getattr(project, "turn", 0)


def _next_turn(project: ProjectSession) -> None:
    project.turn = project_turn(project) + 1


def _cancel_conversation(state) -> bool:
    session = _session(state)
    held = bool(session.pending or session.pending_action or session.result_choice or session.correction)
    session.pending, session.pending_kind, session.unanchored, session.correction = [], None, [], None
    session.pending_action, session.result_choice = None, None
    return held


def _guided(project: ProjectSession, action: str) -> bool:
    """Start, Stop and Resume as commands of the user, through the commit like every other write."""
    result = commit(project.state, [{"op": "guide_control", "action": action}], expected_revision=project.state.revision,
                    context=CommitContext(author="user_event", turn=project_turn(project), guided=True))
    project.state = result.state
    return result.applied


def _advance(state, project, event):
    position, _ = guided_position(state, project, evaluate=True)
    project.state = stage_graph.advance(project.state, position, turn=project_turn(project), event=event)


def summary(state: MutableMapping[str, Any]) -> str:
    """The review written by the application from the project's records, without the model."""
    project = project_of(state)
    if project is None:
        return NO_PROJECT
    view, position = _viewed(state, project)
    text = guide_texts.local_summary(view.state, position)
    return text + "\n" + DATA_CHANGED_LINE if inputs_changed(state, project) else text


def _viewed(state, project: ProjectSession) -> tuple[ProjectSession, Any]:
    """The project as a page read shows it: a correction of the FMEA page not yet recorded already puts its rankings
    to review (`loop.projected_state`), on a copy; nothing is written."""
    projected = projected_state(state, project)
    view = project if projected is project.state else copy.copy(project)
    view.state = projected
    position, _ = guided_position(state, view)
    return view, position


def inputs_changed(state, project: ProjectSession) -> list[str]:
    """What the user loaded, changed or removed since the last turn drew its buttons (another page, a panel)."""
    seen = getattr(project, "seen_inputs", None)
    if not seen:
        return []
    now = inputs_of(state)
    return sorted(ref for ref in {*seen, *now} if seen.get(ref) != now.get(ref))


def _reads(item: dict, seen: dict[str, str]) -> set[str]:
    """What a proposal waiting for its button reads, from the roles of its parameters and the source admitted
    (`proposal_reads`); a proposal whose reads cannot be shown reads everything, so a change asks for a new delivery."""
    reads = proposal_reads(item)
    return set(seen) | {"dataset"} if reads is None else reads


def _still_valid(item: dict, now: dict[str, str], changed: set[str]) -> bool:
    """A question of the application holds while the data it was asked on are the ones loaded now."""
    guide_item = item.get("guide")
    if guide_item is None:
        return "dataset" not in changed
    return all(now.get(ref) == revision for ref, _, revision in (entry.partition(":")
                                                                  for entry in guide_item["revisions"]))


def current_question(state, project: ProjectSession | None) -> dict | None:
    """The question the Yes/No buttons answer: the one delivered as the current question (first in the queue, with
    the identity recorded when its answer was shown), while its data are still the ones it was asked on. A successor
    in the queue is not actionable until a turn presents it."""
    if project is None or not project.confirmations or project.delivered is None:
        return None
    head = project.confirmations[0]
    if question_identity(head) != project.delivered:
        return None
    if state is not None and not any(item is head for item in offered(state, project)[1]):
        return None
    return head


def offered(state, project: ProjectSession) -> tuple[list[dict], list[dict]]:
    """The proposals and questions whose data are still the ones they were drawn on: after a change made elsewhere
    (another page, a panel) only what depends on the changed data goes; the rest keeps its buttons."""
    seen = getattr(project, "seen_inputs", None)
    if not seen:
        return project.pending, project.confirmations
    now = {**inputs_of(state), **guide.fmea_link(project.state)}  # a question on the FMEA page holds for its link
    changed = set(inputs_changed(state, project))
    pending = [] if any(_reads(item, seen) & changed for item in project.pending) else project.pending
    return pending, [item for item in project.confirmations if _still_valid(item, now, changed)]


def _withdrawal(project: ProjectSession, item: dict) -> tuple[bool, bool]:
    """What taking the buttons of a question away writes in the project: (a question of the guide shown and never
    answered is recorded withdrawn, the open question is emptied)."""
    guide_item = item.get("guide")
    found = guide.asked(project.state, guide_item["requirement"], guide_item["subject"],
                        guide_item["revisions"]) if guide_item is not None else None
    return (found is not None and found.outcome == "shown",
            bool(item.get("question")) and project.state.guide.open_question == item["question"])


def _cancel_project(project: ProjectSession | None) -> bool:
    """The buttons of the project go; an open question stays in the project and is asked again with its buttons when
    the calculation that needs it is asked again. A question of the guide shown and never answered is withdrawn (it
    may be asked again in its stage); a question whose buttons went is no longer the open question."""
    if project is None or not (project.pending or project.confirmations):
        return False
    for item in project.confirmations:
        guide_item = item.get("guide")
        shown, is_open = _withdrawal(project, item)
        if shown:
            project.state = remember_shown(project.state, requirement=guide_item["requirement"],
                                           subject=guide_item["subject"], revisions=tuple(guide_item["revisions"]),
                                           outcome="withdrawn",
                                           context=CommitContext(author="program", turn=project_turn(project))).state
        if is_open:
            project.state = delivered_question(project.state, None, turn=project_turn(project))
    project.pending, project.pending_kind, project.unanchored, project.confirmations = [], None, [], []
    project.directions_shown, project.label_choice, project.delivered = [], None, None
    return True


def enter_project(state: MutableMapping[str, Any]) -> str:
    """Start DMAIC project: the existing project is resumed, otherwise a new one is created on the current data.
    Returns the notice for the chat; nothing is sent to the model."""
    cancelled = _cancel_conversation(state)
    project = project_of(state)
    resumed = project is not None
    if project is None:
        project = state[PROJECT_KEY] = new_session(uuid4().hex)
        revision = dataset_fingerprint(state.get("data"), state.get("file_name") or "dataset")
        project.state = dataset_changed(project.state, revision, context=CommitContext(author="program")).state
    _guided(project, "start")  # Start authorises the guided path; it never lifts a Stop
    project.entered = True
    state[MODE_KEY] = PROJECT
    notice = " ".join([RESUMED_NOTICE if resumed else ENTERED_NOTICE, *([CANCELLED_NOTICE] if cancelled else [])])
    _advance(state, project, "enter")
    if not resumed:  # the first opening; a return never presents itself as a first start
        project.state = delivered_question(project.state, guide_texts.PRIMER, turn=project_turn(project))
        return notice + "\n\n" + guide_texts.PRIMER
    return notice + "\n\n" + _where(state, project)


def _where(state: MutableMapping[str, Any], project: ProjectSession) -> str:
    """After a return: the line «Back to …», the stage and the obstacle recorded, from the state."""
    position, _ = guided_position(state, project)
    lines = [guide_texts.back_line(project.state, position), guide_texts.stage_line(position)]
    if position.stopped:
        lines.append(STOPPED_NOTICE)
    if project.state.guide.open_question not in (None, guide_texts.PRIMER):  # a return is not a first start
        lines.append(guide_texts.OPEN_QUESTION.format(question=project.state.guide.open_question))
    return "\n".join(line for line in lines if line)


def stop_project(state: MutableMapping[str, Any]) -> str:
    """Stop DMAIC project: persistent until Resume; the proposals and questions waiting for a button go."""
    project = project_of(state)
    if project is None:
        return NO_PROJECT
    _cancel_project(project)
    _guided(project, "stop")
    _advance(state, project, "stop")
    return STOP_DONE + "\n\n" + summary(state)


def resume_project(state: MutableMapping[str, Any]) -> str:
    """Resume DMAIC project: the stop goes and every authorisation is checked again; nothing pending is replayed."""
    project = project_of(state)
    if project is None:
        return NO_PROJECT
    if not project.state.guide.stopped:
        return NOT_STOPPED
    _cancel_project(project)
    _guided(project, "resume")
    _advance(state, project, "resume")
    project.entered = True
    return RESUME_DONE + "\n\n" + _where(state, project) + "\n\n" + summary(state)


def leave_project(state: MutableMapping[str, Any]) -> str:
    """Leave keeps the project; leaving without a current review, the application's own summary is shown."""
    project = project_of(state)
    cancelled = _cancel_conversation(state) | _cancel_project(project)
    if project is not None:
        _advance(state, project, "leave")
    state[MODE_KEY] = CONVERSATION
    notice = " ".join([LEFT_NOTICE, *([CANCELLED_NOTICE] if cancelled else [])])
    if project is not None and (project.state.problem is not None or project.state.runs):
        position, _ = guided_position(state, project)
        if project.state.guide.review_shown != guide.review_signature(project.state, position):
            notice += "\n\n" + guide_texts.local_summary(project.state, position)
    return notice


def delete_project(state: MutableMapping[str, Any]) -> str:
    """Delete DMAIC project, after the confirmation of the page: the project goes, the rest stays."""
    if state.get(MODE_KEY) == PROJECT:
        _cancel_conversation(state)
    state[PROJECT_KEY] = None
    state[MODE_KEY] = CONVERSATION
    return DELETED_NOTICE


def after_clear(state: MutableMapping[str, Any]) -> None:
    """Clear conversation keeps the project: only the buttons of its last answer go with the answer. When a question
    goes with them, the click writes (withdrawn, no longer open), so it is the first event that writes after a
    correction of the FMEA page: the review is recorded first, on the project's own turn. Never a No, never a link."""
    project = project_of(state)
    if project is not None and any(any(_withdrawal(project, item)) for item in project.confirmations):
        _, snap = guided_position(state, project)
        correct_page_fmea(project, snap, project_turn(project))
    _cancel_project(project)


def mode_line(state: MutableMapping[str, Any]) -> str:
    return MODE_LINES[active_mode(state)]


def _when(kind: str, position) -> str:
    return PAGE_WHEN["stopped" if position.stopped else "now" if page_question_due(kind, position) else kind]


def page_file_when(state: MutableMapping[str, Any], kind: str) -> str:
    """When the question on a page's file is asked, from the same condition the turn applies (`page_question_due`):
    the panel and the pages say the same thing."""
    project = project_of(state)
    if project is None or active_mode(state) != PROJECT:
        return PAGE_WHEN[kind]
    position, _ = guided_position(state, project)
    return _when(kind, position)


def project_lines(state: MutableMapping[str, Any]) -> list[str]:
    project = project_of(state)
    if project is None:
        return []
    view, position = _viewed(state, project)
    changed = inputs_changed(state, project)
    if changed:  # the limits computed on the new data are told at the next message, with the review of what changed
        position = position.model_copy(update={"limits": ()})
    pending, _ = offered(state, project)
    shown_state = view.state
    current = current_question(state, project)
    asked = {item.get("question") for item in project.confirmations}
    if shown_state.guide.open_question in asked and (current is None or current["question"]
                                                      != shown_state.guide.open_question):
        # a question of the application whose buttons are no longer offered (its data changed): a read, no write
        shown_state = shown_state.model_copy(update={"guide": shown_state.guide.model_copy(
            update={"open_question": None})})
    lines = panel_lines(shown_state, pending, position)

    def when(kind: str) -> str:
        return _when(kind, position)

    fmea = page_fmea(state)
    if (fmea is not None and dict((item.name, item.status) for item in position.branches).get("fmea")
            == "page_table_to_link" and guide.may_ask(project.state, "fmea_page_link", PAGE_FMEA_REF,
                                                       guide.fmea_page_revisions(project.state, PAGE_FMEA_REF,
                                                                                 fmea.revision), essential=False)):
        linked = any(item.role == "fmea_table" for item in project.state.sources)
        lines.append(PAGE_FMEA_LINE.format(state=guide_texts.FMEA_PAGE_STATES["changed" if linked else "new"],
                                           when=when("fmea_page")))
    entry = page_doe(state)
    if (entry is not None and page_doe_copied(state["agent_tables"], entry) is None
            and guide.may_ask(project.state, PAGE_DOE_COPY, PAGE_DOE_REF, (f"{PAGE_DOE_REF}:{entry.revision}",),
                              essential=False)):
        lines.append(PAGE_DOE_LINE.format(name=(state.get(PAGE_DOE_KEY) or {}).get("name") or "file",
                                          when=when("doe_page")))
    if changed:
        lines.append(DATA_CHANGED_LINE)
    return lines


# ---------------------------------------------------------------------------------------------------- the buttons
def _one_sided(project: ProjectSession) -> bool:
    return any(direction_statement(item["name"], item["args"]) for item in project.pending)


def project_options(project: ProjectSession | None, state=None) -> list[tuple[str, str]]:
    """One closed choice at a time: a question of the application on the structure first (it holds a calculation),
    then the proposals, which stay waiting meanwhile. With the page state, only what is still valid on the data loaded
    now (`offered`)."""
    if project is not None and project.confirmations:  # the proposals wait behind the question
        return [("yes", "Yes"), ("no", "No")] if current_question(state, project) is not None else []
    pending = (offered(state, project)[0] if state is not None and project is not None else
               project.pending if project is not None else [])
    if project is None or not pending or project.pending_kind is None:
        return []
    if project.unanchored:
        return [("cancel", "Cancel")]
    if project.pending_kind == "label" and project.label_choice:
        return [*((f"{LABEL_CHOICE}{index}", f"Count “{value}”")
                  for index, value in enumerate(project.label_choice["levels"])), ("cancel", "Cancel")]
    if _one_sided(project):
        return [("run", "Run with this direction"), ("two_sided", "Run as two-sided"), ("cancel", "Cancel")]
    return [("run", "Run the proposal"), ("cancel", "Cancel")]


def project_token(state, project: ProjectSession) -> str:
    session = _session(state)
    current = current_question(state, project)
    raw = {"turn": session.turn, "pending": project.pending, "kind": project.pending_kind,
           "label_choice": project.label_choice, "unanchored": project.unanchored,
           "confirmations": project.confirmations, "revision": project.state.revision,
           "delivered": project.delivered, "current": question_identity(current) if current is not None else None,
           "inputs": sorted(inputs_of(state).items())}
    return hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _held_by_conversation(state) -> bool:
    session = state.get("agent_conversation")
    return session is not None and (session.pending_action is not None or session.result_choice is not None)


def assistant_choices(state, ports=None) -> tuple[list[tuple[str, str]], str | None]:
    """The buttons under the last answer and the fingerprint of the state they belong to, in the active mode."""
    if active_mode(state) == CONVERSATION or _held_by_conversation(state):
        return pending_choices(state, ports)  # a held report or dataset action uses the buttons of the conversation
    project = project_of(state)
    options = project_options(project, state)
    return (options, project_token(state, project)) if options else ([], None)


def _label(project: ProjectSession, choice: str) -> Any:
    return project.label_choice["levels"][int(choice.removeprefix(LABEL_CHOICE))]


def _line(project: ProjectSession, choice: str, answered: dict | None = None) -> str:
    if choice in ("yes", "no"):
        question = (answered or project.confirmations[0])["question"]
        return f"{'Yes' if choice == 'yes' else 'No'}, to the question of the application: {question}"
    if choice.startswith(LABEL_CHOICE):
        return f"Count “{_label(project, choice)}”."
    if choice == "run":
        return "Run with this direction." if _one_sided(project) else "Run the proposal."
    return "Run as a two-sided test." if choice == "two_sided" else "Cancelled: the proposal."


def _stale_choice(state, project: ProjectSession, choice: str, token: str | None) -> dict[str, Any]:
    """Why a click did nothing, recorded at the moment of the click: the choice and its token against what the page
    holds now (state, data, tables, proposals with the task they were made for, questions waiting, stage)."""
    shown = choice in dict(project_options(project))  # offered on the state it was drawn on, data aside
    position, _ = guided_position(state, project)
    return {"node": "stale_choice", "choice": choice, "offered": shown,
            "reason": "state_changed" if shown else "not_offered", "inputs_changed": inputs_changed(state, project),
            "token": (token or "")[:16],
            "current_token": project_token(state, project)[:16], "turn": _session(state).turn,
            "project_revision": project.state.revision,
            "data": dataset_fingerprint(state.get("data"), state.get("file_name") or "dataset"),
            "tables": sorted(state["agent_tables"].revisions().items()),
            "pending": [{"name": item["name"], "task": item.get("task")} for item in project.pending],
            "pending_kind": project.pending_kind, "questions": [item.get("question") for item in project.confirmations],
            "stage": position.stage, "focus": position.focus, "question": position.question_ref,
            "stopped": project.state.guide.stopped}


def run_project_decision(state, choice: str, token: str, model, ports=None) -> dict:
    project, session = project_of(state), _session(state)
    columns = [str(col) for col in state["data"].columns] if state.get("data") is not None else []
    local = {"blocked": False, "source": "user_choice", "error_type": None}

    def shown(text: str, trace: list) -> str:
        return localized(model, session.app_texts, session.language, text, [], columns, trace, extra=PRETRANSLATED,
                         any_quotes=True, protect=True)

    if choice not in dict(project_options(project, state)) or token != project_token(state, project):
        trace: list = [_stale_choice(state, project, choice, token)]
        return {"status": WorkflowStatus.OK, "final_response": shown(STALE_CHOICE, trace), "scope_guard": local,
                "trace": trace}
    answered = current_question(state, project) if choice in ("yes", "no") else None  # the question delivered, as drawn
    line = _line(project, choice, answered)
    _next_turn(project)
    if choice == "cancel":
        session.turn += 1
        session.cancelled = [*session.cancelled, *({"key": calculation_key(item["name"], item["args"]), "columns": [],
                                                    "turn": session.turn} for item in project.pending)][-25:]
        _, snap = guided_position(state, project)
        correct_page_fmea(project, snap, session.turn)  # Cancel is an event that writes; it never links the new scores
        for item in project.pending:  # a refusal holds for this calculation and these data, until they change
            project.state = remember_shown(project.state, requirement=PROPOSAL_MEMORY,
                                           subject=proposal_subject(item["name"], item["args"]),
                                           revisions=guide.data_revisions(snap), outcome="refused",
                                           context=CommitContext(author="user_event", turn=session.turn)).state
        project.pending, project.pending_kind, project.unanchored = [], None, []
        project.directions_shown, project.label_choice = [], None
        trace = []
        text = shown(CANCELLED_PROPOSAL, trace)
        session.remember(line, text, False)
        return {"status": WorkflowStatus.OK, "final_response": text, "scope_guard": local, "decision_line": line,
                "trace": trace}
    if answered is not None:
        value = answered["yes_value"] if choice == "yes" else not answered["yes_value"]
        rest = [item for item in offered(state, project)[1] if item is not answered]  # still valid, not yet delivered
        project.delivered = None  # consumed: the same click, or a replay of its token, answers nothing more
        work = run_project(state, line, model, ports, resume={**answered, "value": value, "rest": rest})
        return {**work, "decision_line": line}
    chosen = {}
    if choice.startswith(LABEL_CHOICE):  # the value the person clicked, never one the application chose
        chosen = {project.label_choice["field"]: _label(project, choice)}
        project.label_choice = None
    two_sided = {"alternative": "two-sided"} if choice == "two_sided" else {}
    forced = [{**item, "args": {**item["args"], **chosen,
                                **(two_sided if item["args"].get("alternative") in ONE_SIDED else {})}}
              for item in project.pending]
    work = run_project(state, line, model, ports, forced=forced)
    return {**work, "decision_line": line}


def assistant_turn(state, prompt: str, model, ports=None) -> dict:
    """A written message: the conversational mode, or one turn of the project mode."""
    if active_mode(state) == CONVERSATION:
        return run_conversation_turn(state, prompt, model, ports)
    _next_turn(project_of(state))
    return _publish(state, run_project(state, prompt, model, ports))


def assistant_decision_turn(state, choice: str, token: str, model, ports=None) -> dict:
    """A click: the held actions of the report and the dataset are settled as in the conversational mode."""
    if active_mode(state) == CONVERSATION or _held_by_conversation(state):
        return run_conversation_decision_turn(state, choice, token, model, ports)
    work = run_project_decision(state, choice, token, model, ports)
    if work.get("decision_line"):
        state["agent_messages"].append({"role": "user", "content": work["decision_line"]})
    return _publish(state, work)


COMMANDS = {"enter": (enter_project, ENTERED), "leave": (leave_project, LEFT), "stop": (stop_project, STOP_LINE),
            "resume": (resume_project, RESUME_LINE), "sum_up": (summary, SUM_UP_LINE)}


def command_options(state) -> list[tuple[str, str]]:
    """The commands the page draws for the state: Start in the conversational mode; in the project mode Sum up (also
    during a Stop), Stop or Resume, Leave."""
    if active_mode(state) == CONVERSATION:
        return [("enter", COMMAND_LABELS["enter"])]
    stopped = project_of(state).state.guide.stopped
    return [(name, COMMAND_LABELS[name]) for name in ("sum_up", "resume" if stopped else "stop", "leave")]


def command_token(state) -> str:
    """The fingerprint of the state the command buttons were drawn in: mode, project, its revision, Stop and turn."""
    project = project_of(state)
    raw = {"mode": active_mode(state), "project": project.state.project_id if project else None,
           "revision": project.state.revision if project else None,
           "stopped": project.state.guide.stopped if project else None, "turn": project_turn(project) if project else 0}
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode("utf-8")).hexdigest()


def _shown(state, text: str, model, trace: list | None = None) -> str:
    """The notice in the language known in the session, as the other texts of the application in the chat; without a
    model only the translations already kept in the session are used (no call). `trace` receives the outcome of the
    translation (node `app_text`), for the benches."""
    session = _session(state)
    columns = [str(col) for col in state["data"].columns] if state.get("data") is not None else []
    return localized(model, session.app_texts, session.language, text, [], columns, [] if trace is None else trace,
                     extra=PRETRANSLATED, any_quotes=True, protect=True)


def _breaks(text: str) -> str:
    """One line of the summary per line in the chat (Markdown joins single line breaks); the paragraphs stay."""
    return "\n\n".join(part.replace("\n", "  \n") for part in text.split("\n\n"))


def command(state, name: str, token: str | None = None, model=None, trace: list | None = None) -> str:
    """Start, leave, stop, resume or sum up the project from the page or a bench: events of the user, never a message
    read by the model; the fixed lines go to the chat. With a token (the page, the benches), a command not offered
    for the current state or drawn on another state does nothing. Start never calls the model; the other notices are
    translated like the application's texts when a model is given."""
    state.setdefault("agent_messages", [])
    if token is not None and (name not in dict(command_options(state)) or token != command_token(state)):
        notice = _shown(state, STALE_COMMAND, None)
        state["agent_messages"].append({"role": "assistant", "content": notice})
        return notice
    action, line = COMMANDS[name]
    project = project_of(state)
    if project is not None:  # a command is an event that can write: a correction of the FMEA page is recorded first
        position, snap = guided_position(state, project)
        correct_page_fmea(project, snap, project_turn(project))
    notice = _breaks(_shown(state, action(state), None if name == "enter" else model, trace))
    state["agent_messages"] += [{"role": "user", "content": line}, {"role": "assistant", "content": notice}]
    return notice
