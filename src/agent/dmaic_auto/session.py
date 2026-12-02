"""The autonomous DMAIC project on the page (10; 06 §3.1, §4.2, §6.1): its state under the key `dmaic_auto` and
the functions the page calls. Phases: none, interview, questions, roles, work, closed. Every button carries
`token(state)`: a click drawn on another state does nothing (file 13, row 9)."""
from __future__ import annotations

import pandas as pd

from src.agent.capability_registry import get_capability
from src.agent.dataset_actions import prepare_dataset_with_report
from src.agent.dmaic_auto import delivery as D
from src.agent.dmaic_auto import interview as I
from src.agent.dmaic_auto import run as R
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.screen import KEPT, KEY, PAIRS, check, conversation, draft_sheet, say, translate_fixed
from src.agent.dmaic_auto.worklist import _day_column, define_missing
from src.agent.session_support import sync_dataset
from src.agent.validation import dataset_fingerprint

TALKING, NO_CHAT, OPEN = ("interview",), ("questions", "roles", "work"), ("interview", "questions", "roles", "work")
PARTS = ("date", "week_start", "month_start")  # the period columns worklist.p_samples and the time line read
KEEP = {"cause": 1, "level": 2, "level_after": 2, "comparison": 2}  # over 25 keys the conversation keeps the last 25: these last


def ranked_keys(before: list[str], done: list) -> list[str]:
    """Explorations and charts dropped first, then cause tests; the level and the person's comparison always kept."""
    ranked = sorted(done, key=lambda c: KEEP.get(c.item.kind, 0))  # stable
    return list(dict.fromkeys([*before, *(k for c in ranked for k in c.keys)]))[-25:]


def phase(state) -> str:
    return (state.get(KEY) or {}).get("phase", "none")


def token(state) -> str:
    project = state.get(KEY) or {}
    return f"{project.get('phase', 'none')}:{project.get('serial', 0)}"


def _name(state) -> str:
    return state.get("file_name") or "dataset"


def _close(state, text: str) -> None:
    state[KEY]["phase"] = "closed"
    state["agent_messages"].append({"role": "assistant", "content": say(state, text)})


def start(state, drawn: str) -> None:
    """«Start Statistical Assessment» and «Reset assessment»: a new project waiting for the first message. Reset replaces only
    this key: chat, data, report and results stay (06 §6.1)."""
    if drawn != token(state) or phase(state) not in ("none", "closed") or state.get("data") is None:
        return
    if phase(state) == "closed":  # decision 1 of 28 November 2026: Reset clears the project's language too
        session = conversation(state)
        session.known_language = session.language = None
        session.language_asked = False
    state[KEY] = {"phase": "interview", "serial": (state.get(KEY) or {}).get("serial", 0) + 1, "name": _name(state),
                  "fingerprint": dataset_fingerprint(state["data"], _name(state)), "stop": False, "editor": 0,
                  "notes": []}


def stop(state, drawn: str) -> None:
    """Stop: during the work the running item ends and is recorded, the next page run delivers; before the work the
    project closes with a notice and no delivery."""
    if drawn == token(state) and phase(state) == "work":
        state[KEY]["stop"] = True
    elif drawn == token(state) and phase(state) in OPEN:
        _close(state, T.PAGE["stopped"])


def check_data(state) -> None:
    """The session data changed before the delivery: the project closes with a notice. The project's own addition of
    columns keeps the fingerprint after it, so it never closes the project."""
    project = state.get(KEY)
    if project and project["phase"] in OPEN and (state.get("data") is None or dataset_fingerprint(
            state["data"], _name(state)) != project["fingerprint"]):
        _close(state, T.PAGE["data_changed"])


def draft_of(sheet) -> dict:
    """The roles screen before the person's changes: the table's roles and the box's closed choices."""
    choices = {name: getattr(sheet, name) for name in T.CHOICE if name not in ("no_defect", *PAIRS)}
    return {"roles": dict(sheet.columns), "choices": {**choices, "no_defect": sheet.no_defect and sheet.no_defect[1],
                                                      **dict.fromkeys(PAIRS), **dict.fromkeys(KEPT, "keep")}}


def message(state, text: str, model) -> None:
    """The first chat message opens the interview (language asked once per project): the questions numbered in the
    chat, a box each in the form of the page (14 B.2)."""
    project, data, session = state[KEY], state["data"], conversation(state)
    if project["phase"] != "interview":
        return
    columns = [str(c) for c in data.columns]
    opening = I.ask(text, data, columns, model, known=None)  # file 13, row 3: one language call per project
    session.known_language = session.language = opening.language
    session.language_asked = True
    translate_fixed(state, model, columns)  # no call for a language already in the session's cache
    project.update(phase="questions", opening=opening, columns=columns, first=text)
    numbered = "\n".join(f"{k}. {q}" for k, q in enumerate(opening.questions, 1))
    reply = "\n\n".join(part for part in (numbered, say(state, T.PAGE["questions"])) if part)
    state["agent_messages"].append({"role": "assistant", "content": reply})


def submit(state, drawn: str, answers: list[str], note: str, model) -> None:
    """«Submit answers» (14 B.3): the answers of the boxes and the free note fill the sheet, only on the state the
    form was drawn in, so a second submission, Stop, Reset or other data fill nothing. The person's message in the
    chat is the numbered list of the answers that are not empty, then the note, without the questions."""
    check_data(state)
    if drawn != token(state) or phase(state) != "questions":
        return
    project, note = state[KEY], (note or "").strip()
    given = [(a or "").strip() for a in answers]
    shown = [f"**{k}.** {a}" for k, a in enumerate(given, 1) if a] + ([note] if note else [])
    if shown:
        state["agent_messages"].append({"role": "user", "content": "\n\n".join(shown)})
    sheet, log, proposed = I.fill(project["opening"], given, note, state["data"], model)  # proposed: box placeholders
    project.update(phase="roles", sheet=sheet, log=log, proposed=proposed, draft=draft_of(sheet), answers=given,
                   note=note)
    state["agent_messages"].append({"role": "assistant", "content": say(state, T.PAGE["roles"])})


def confirm(state, drawn: str) -> None:
    """«Confirm columns»: box and table confirmed; the columns the project adds go into the person's table."""
    project, data = state[KEY], state["data"]
    if drawn != token(state) or phase(state) != "roles" or check(state)[1]:
        return
    lines = []
    try:
        sheet = draft_sheet(state)
        order = sheet.order_col
        if order and not define_missing(sheet, data) and pd.api.types.is_datetime64_any_dtype(data[order]):
            parts = [p for p in PARTS if f"{order}_{p}" not in data.columns
                     and (p != "date" or _day_column(data, order) != order)]
            if parts:
                data, _, _ = prepare_dataset_with_report(data, clean_names=False, convert_types=False,
                                                         date_columns=[order], date_parts=parts)
                lines.append(say(state, T.PAGE["added"], cols=", ".join(f"`{order}_{p}`" for p in parts), order=order))
        work = R.start(sheet, data)
        work.log[:0] = project.get("log", [])  # the interview's log heads the delivery's (06 §3.1: causes kept)
    except ValueError as error:  # a field outside this version, or a reading the list cannot build
        project["notes"] = [say(state, T.PAGE["outside"])]
        project.setdefault("log", []).append(f"confirmation refused: {error}")  # the internal message, for the record
        return
    groups: dict[tuple, list[str]] = {}  # decision 4: a line in the chat for each kind of column added
    for column, values in work.worklist.added.items():
        data = data.assign(**{column: values})
        key, slots = work.worklist.why[column]
        groups.setdefault((key, *sorted(slots.items())), []).append(column)
    for (key, *slots), names in groups.items():
        lines.append(say(state, T.PAGE[key], col=names[0], cols=", ".join(f"`{n}`" for n in names), **dict(slots)))
    work.data = data
    if data is not state["data"]:
        state["data"] = data
        sync_dataset(state, data, project["name"])
    project.update(phase="work", sheet=sheet, project=work, fingerprint=dataset_fingerprint(data, project["name"]))
    state["agent_artifacts"].kept = set()  # 14 A.5: the results kept whole move to this project
    state["agent_messages"] += [{"role": "assistant", "content": line} for line in lines]


def progress(state) -> str | None:
    work = state[KEY]["project"]
    if not work.queue:
        return None
    item = work.queue[0]
    return T.PROGRESS.format(k=len(work.closed) + 1, n=len(work.closed) + len(work.queue),
                             stage=item.stage.capitalize(), name=D.item_name(item))


def step(state, model) -> None:
    """One item closed into the session before the page makes any other Streamlit call; when nothing is due, or after
    Stop (the running item was recorded in its own run), the delivery, passed to the conversation like an answer."""
    project = state[KEY]
    work = project["project"]
    if work.queue and not project["stop"]:
        closed = R.advance(work, state["data"], project["name"], state["agent_evidence"], state["agent_artifacts"])
        if closed is not None:
            state["agent_artifacts"].kept.update(closed.artifacts)
        return
    session = conversation(state)
    args = (work, model, project["columns"], session.app_texts, session.known_language)
    delivery = D.partial(*args) if project["stop"] and work.queue else D.deliver(*args)
    done = [c for c in work.closed if c.done]
    state["agent_messages"].append({"role": "assistant", "content": delivery.text, "summary_text": delivery.text,
                                    "artifact_ids": [i for c in done for i in c.artifacts]})
    session.reconcile(dataset_fingerprint(state["data"], project["name"]), state["agent_tables"])
    session.remember(project["first"], delivery.text, bool(done), [get_capability(c.item.tool).name for c in done],
                     [k for c in done for k in c.calls])
    session.evidence_keys = ranked_keys(session.evidence_keys, done)
    project.update(phase="closed", delivery=delivery)
