"""The Statistical Assessment on the page, from the first message and the Define draft to its delivery.

The `roles` state contains the editable Define draft. Every button carries `token(state)` so a click drawn
on another version does nothing. The confirmed sheet either stops as shown in Define or starts the conductor.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from src.agent.capability_registry import get_capability
from src.agent.dataset_actions import prepare_dataset_with_report
from src.agent.dmaic_auto import conductor
from src.agent.dmaic_auto import choice as CH
from src.agent.dmaic_auto import delivery as D
from src.agent.dmaic_auto import interview as I
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.run import PARTIAL_ENDINGS
from src.agent.dmaic_auto.screen import KEPT, KEY, PAIRS, carry_over, check, conversation, draft_sheet, say, translate_fixed
from src.agent.dmaic_auto.worklist import PERIOD_PARTS, _day_column, define_missing, stop_reason
from src.agent.session_support import sync_dataset
from src.agent.validation import dataset_fingerprint

TALKING, NO_CHAT, OPEN = ("interview",), ("questions", "roles", "work"), ("interview", "questions", "roles", "work")
PARTS = PERIOD_PARTS  # the period columns worklist.p_samples and the time line read
KEEP = {"cause": 1, "period": 1, "multiple": 1, "level": 2, "level_after": 2,
        "comparison": 2}  # over 25 keys the conversation keeps the last 25: these last


def ranked_keys(before: list[str], done: list) -> list[str]:
    """Explorations and charts dropped first, then cause tests; the level and the person's comparison always kept."""
    ranked = sorted(done, key=lambda c: KEEP.get(c.item.kind, 0))  # stable
    return list(dict.fromkeys([*before, *(k for c in ranked for k in c.keys)]))[-25:]


def phase(state) -> str:
    return (state.get(KEY) or {}).get("phase", "none")


def token(state) -> str:
    project = state.get(KEY) or {}
    drawn = f"{project.get('phase', 'none')}:{project.get('serial', 0)}"
    if project.get("phase") in ("questions", "roles"):
        version = [project.get(key) for key in ("fingerprint", "draft", "draft_revision", "clarifications")]
        encoded = json.dumps(version, default=str, sort_keys=True, ensure_ascii=False).encode("utf-8")
        drawn += ":" + hashlib.sha256(encoded).hexdigest()[:16]
    return drawn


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
    """Finish the current exchange before closing. Before confirmation, close with the existing notice."""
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
                                                      "project_question": sheet.project_question or sheet.messages[0],
                                                      **dict.fromkeys(PAIRS), **dict.fromkeys(KEPT, "keep")}}


def message(state, text: str, model) -> None:
    """The first message opens Define with a checked draft and any optional clarification questions."""
    project, data, session = state[KEY], state["data"], conversation(state)
    if project["phase"] != "interview":
        return
    columns = [str(c) for c in data.columns]
    opening = I.ask(text, data, columns, model, known=None)  # file 13, row 3: one language call per project
    session.known_language = session.language = opening.language
    session.language_asked = True
    translate_fixed(state, model, columns)  # no call for a language already in the session's cache
    answers = [""] * len(opening.questions)
    sheet, log, proposed = I.fill(opening, answers, "", data, model)
    project.update(phase="roles", opening=opening, columns=columns, first=text, sheet=sheet, log=log,
                   proposed=proposed, draft=draft_of(sheet), answers=answers, note="", draft_revision=0)
    state["agent_messages"].append({"role": "assistant", "content": say(state, T.PAGE["roles"])})


def new_clarifications(project, answers, note) -> tuple[list[str], str]:
    size = len(project["opening"].questions)
    given = [(answer or "").strip() for answer in answers[:size]]
    return given + [""] * (size - len(given)), (note or "").strip()


def pending_clarifications(project) -> bool:
    return (project.get("clarifications", (project.get("answers"), project.get("note")))
            != (project.get("answers"), project.get("note")))


def resume_draft(project) -> None:
    """Supply display defaults for an editable Define draft created before the panel was unified."""
    project.setdefault("draft_revision", 0)
    if project["phase"] == "roles":
        choices = project["draft"]["choices"]
        choices.setdefault("project_question", project["sheet"].project_question or project["first"])


def submit(state, drawn: str, answers: list[str], note: str, model) -> None:
    """Update a current Define draft from changed clarifications, preserving manual corrections."""
    check_data(state)
    if drawn != token(state) or phase(state) not in ("questions", "roles"):
        return
    project = state[KEY]
    given, note = new_clarifications(project, answers, note)
    before = project.get("sheet")
    old_answers, old_note = project.get("answers", [""] * len(given)), project.get("note", "")
    if before is not None and (given, note) == (old_answers, old_note):
        return
    reconsider = project.get("reconsider_measure", False)
    sheet, log, proposed = I.fill(project["opening"], given, note, state["data"], model, previous=before,
                                  reconsider_measure=reconsider)
    if any(entry.startswith("sheet not available:") for entry in log):
        project.setdefault("log", []).extend(log)
        project["notes"] = [say(state, T.PAGE["define_update_failed"])]
        return
    shown = [f"**{k}.** {a}" for k, (a, old) in enumerate(zip(given, old_answers), 1) if a and a != old]
    if note and note != old_note:
        shown.append(note)
    if shown:
        state["agent_messages"].append({"role": "user", "content": "\n\n".join(shown)})
    old = project.get("draft")
    measure_changed = before is not None and before.measure_col and before.measure_col != sheet.measure_col
    project.update(phase="roles", sheet=sheet, log=log, proposed=proposed, draft=draft_of(sheet), answers=given, note=note,
                   clarifications=(given, note), draft_revision=project.get("draft_revision", 0) + 1, notes=[],
                   reconsider_measure=bool(reconsider or measure_changed))
    if before is not None and old is not None:
        carry_over(state, old, draft_of(before))
    state["agent_messages"].append({"role": "assistant", "content": say(state, T.PAGE["roles"])})


def _period_columns(state, sheet, data, missing, lines):
    order = sheet.order_col
    if order and not missing and pd.api.types.is_datetime64_any_dtype(data[order]):
        parts = [p for p in PARTS if f"{order}_{p}" not in data.columns
                 and (p != "date" or _day_column(data, order) != order)]
        if parts:
            data, _, _ = prepare_dataset_with_report(data, clean_names=False, convert_types=False,
                                                     date_columns=[order], date_parts=parts)
            lines.append(say(state, T.PAGE["added"], cols=", ".join(f"`{order}_{p}`" for p in parts), order=order))
    return data


def _start_stopped(state, sheet, data, lines):
    project = state[KEY]
    work = CH.start(sheet, data, project["name"])
    work.log[:0] = project.get("log", [])
    groups: dict[tuple, list[str]] = {}
    for column, values in work.worklist.added.items():
        data = data.assign(**{column: values})
        key, slots = work.worklist.why[column]
        groups.setdefault((key, *sorted(slots.items())), []).append(column)
    for (key, *slots), names in groups.items():
        lines.append(say(state, T.PAGE[key], col=names[0], cols=", ".join(f"`{n}`" for n in names), **dict(slots)))
    work.data = data
    project["project"] = work
    return data


def confirm(state, drawn: str, model=None, ports=None) -> None:
    """Use the same stops as the roles screen. Otherwise open Measure with the person's words."""
    check_data(state)
    if drawn != token(state) or phase(state) != "roles" or pending_clarifications(state[KEY]) or check(state)[1]:
        return
    project, data = state[KEY], state["data"]
    lines = []
    try:
        sheet = draft_sheet(state)
        missing = define_missing(sheet, data)
        stopping = missing or stop_reason(sheet, data)
        data = _period_columns(state, sheet, data, missing, lines)
        if stopping:
            data = _start_stopped(state, sheet, data, lines)
    except ValueError as error:
        project["notes"] = [say(state, T.PAGE["outside"])]
        project.setdefault("log", []).append(f"confirmation refused: {error}")
        return
    if data is not state["data"]:
        state["data"] = data
        sync_dataset(state, data, project["name"])
    revision = dataset_fingerprint(data, project["name"])
    project.update(phase="work", sheet=sheet, fingerprint=revision)
    state["agent_artifacts"].kept = set()
    state["agent_messages"] += [{"role": "assistant", "content": line} for line in lines]
    if not stopping:
        periods = tuple(column for column in data.columns if column not in project["columns"])
        chain = project["chain"] = conductor.start(project, data, revision=revision, period_columns=periods)
        opening = " ".join([chain.person["question"], *chain.person["said"]])
        conductor.chat(chain, state, opening, model, ports, say(state, T.PAGE["assessment_message"]))


def progress(state) -> str | None:
    """The line under the chat (English, like the buttons): what the next page run does (`choice.due`)."""
    project = state[KEY]
    if project["phase"] != "work":
        return None
    if "chain" in project:
        chain = project["chain"]
        return T.PROGRESS["chain"].format(stage=chain.phase, criterion=conductor.CRITERIA[chain.phase][chain.current],
                                          left=chain.left)
    work = project["project"]
    due, stage = CH.due(work), work.stage.capitalize()
    if due is None:
        return None
    if due == CH.CHOICE:
        return T.PROGRESS["choice"].format(stage=stage, k=work.used + 1, n=work.budget)
    if due == CH.NO_CALL:
        return T.PROGRESS["delivery"].format(stage=stage)
    return T.PROGRESS["item"].format(stage=due.stage.capitalize(), name=D.item_name(due))


def restamp(state, work, before: str, after: str) -> None:
    """The results of the closed actions recorded on the table before a column was added, recorded again on the new
    one: they do not read the added column (`run.identity` looks only at the columns read), so `sync_dataset` must not
    drop them (user decision of 2 December 2026). Only the public methods of the two stores; any other entry stays."""
    artifacts, evidence = state["agent_artifacts"], state["agent_evidence"]
    old = {i: e for c in work.closed for i in c.artifacts if (e := artifacts.get(i)) is not None
           and e.scope == "dataset" and e.revision == before}
    facts = {k: e for c in work.closed for k in c.keys if (e := evidence.entry(k)) is not None
             and e["scope"] == "dataset" and e["revision"] == before}  # read before any record can trim the store
    ids = {}
    for i, e in old.items():
        artifacts.stage(e.plan_id, e.step_id, e.native)
        ids[i] = artifacts.commit(e.plan_id, e.step_id, e.capability_id, e.label, e.arguments, e.scope, after,
                                  e.payload)
        artifacts.get(ids[i]).figures = e.figures
        if i in artifacts.kept:
            artifacts.kept = (artifacts.kept - {i}) | {ids[i]}
    keys = {k: evidence.record(e["plan_id"], e["step_id"], e["capability_id"], e["arguments"], e["scope_columns"],
                               after, e["payload"], e["scope"], project_id=e["project_id"],
                               question_ids=e["question_ids"]) for k, e in facts.items()}
    for c in work.closed:
        c.artifacts = [ids.get(i, i) for i in c.artifacts]
        c.keys = [keys.get(k) or k for k in c.keys]


def _specification_text(state, chain) -> str:
    if not (specification := (chain.measure_baseline or {}).get("specification")):
        return ""
    measure = chain.confirmed.measure
    status = specification["status"]
    if status == "at_least_one":
        key = "spec_min" if specification["side"] == "lower" else "spec_max"
        return say(state, T.PAGE[key], measure=measure, extreme=specification["extreme"], limit=specification["limit"],
                   minimum_count=1)
    if status == "unmeasured":
        return say(state, T.PAGE["spec_unmeasured"], measure=measure)
    parts = [say(state, T.PAGE["spec_observed"], measure=measure, outside=specification["outside"],
                 n=specification["n"], excluded=specification["excluded"])]
    for key, limit in zip(("below", "above"), chain.confirmed.limits):
        if limit is not None:
            parts.append(say(state, T.PAGE[f"spec_{key}"], count=specification[key], limit=limit))
    return " ".join(parts)


def step(state, model, ports=None) -> None:
    """One move after the page draws Stop. Only the original application stops use the previous delivery."""
    check_data(state)
    project = state[KEY]
    if project["phase"] != "work":
        return
    if "chain" not in project:
        _step_stopped(state, model)
        return
    chain = project["chain"]
    if not project["stop"]:
        finished = conductor.step(chain, state, model, ports, say(state, T.PAGE["assessment_message"]))
        if not finished and not project["stop"]:
            return
    parts = list(chain.summaries)
    chain.finish_measure(state)
    if specification := _specification_text(state, chain):
        parts.append(specification)
    if project["stop"]:
        parts.append(say(state, T.PAGE["assessment_stopped"]))
    text = "\n\n".join(parts) or say(state, T.PAGE["no_summary"])
    state["agent_messages"].append({"role": "assistant", "content": text, "summary_text": text,
                                    "artifact_ids": list(chain.artifact_ids)})
    conversation(state).remember(project["first"], text, bool(chain.artifact_ids))
    project["phase"] = "closed"


def _step_stopped(state, model) -> None:
    """One page run of the cycle (`choice.step`: a calculation or a choice of the model) before the page makes any
    other Streamlit call; Stop between two runs ends the work with a partial delivery. A column an action adds goes
    into the person's table with its line in the chat, the fingerprint following it; at the end the delivery, passed
    to the conversation like an answer."""
    project, session = state[KEY], conversation(state)
    work = project["project"]
    if project["stop"] and work.ending is None:
        work.ending = "stopped"
    done = CH.step(work, model, state["agent_evidence"], state["agent_artifacts"],
                   session.known_language or work.sheet.language)
    if done.closed is not None:
        state["agent_artifacts"].kept.update(done.closed.artifacts)
    if done.added:
        restamp(state, work, project["fingerprint"], dataset_fingerprint(work.data, project["name"]))
        state["data"] = work.data
        sync_dataset(state, work.data, project["name"])
        project["fingerprint"] = dataset_fingerprint(work.data, project["name"])
        for column, (key, slots) in done.added.items():
            state["agent_messages"].append({"role": "assistant",
                                            "content": say(state, T.PAGE_MENU[key], col=column, **slots)})
    if done.kind != "end":
        return
    args = (work, model, project["columns"], session.app_texts, session.known_language)
    delivery = D.partial(*args) if work.ending in PARTIAL_ENDINGS else D.deliver(*args)
    done = [c for c in work.closed if c.done]
    state["agent_messages"].append({"role": "assistant", "content": delivery.text, "summary_text": delivery.text,
                                    "artifact_ids": [i for c in done for i in c.artifacts]})
    session.reconcile(dataset_fingerprint(state["data"], project["name"]), state["agent_tables"])
    session.remember(project["first"], delivery.text, bool(done),
                     [get_capability(c.item.tool).name for c in done if c.item.tool],  # diagnostics: no tool
                     [k for c in done for k in c.calls])
    session.evidence_keys = ranked_keys(session.evidence_keys, done)
    project.update(phase="closed", delivery=delivery)
