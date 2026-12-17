"""The Statistical Assessment on the page, from the first message and the Define draft to its delivery.

The `roles` state contains the editable Define draft. Every button carries `token(state)` so a click drawn
on another version does nothing. The confirmed sheet either stops as shown in Define or starts the conductor.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace

import pandas as pd

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agent.app_texts import (NUMBER, PARAGRAPH, SLOTS, TextTranslation, _comma_form, _key, _restored, _slotted,
                                 _split, kept, translate_all)
from src.agent.llm_factory import invoke_structured
from src.agent.scope_guard import masked as masked_names
from src.agent.note_texts import english
from src.agent.capability_registry import get_capability
from src.agent.dataset_actions import prepare_dataset_with_report
from src.agent.dmaic_auto import conductor
from src.agent.dmaic_auto import choice as CH
from src.agent.dmaic_auto import delivery as D
from src.agent.dmaic_auto import interview as I
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.run import PARTIAL_ENDINGS
from src.agent.dmaic_auto.screen import (KEPT, KEY, PAIRS, ROW_ORDER, carry_over, check, conversation, draft_sheet,
                                         figure, period_parts, say, translate_fixed)
from src.agent.dmaic_auto.sheet import Column
from src.agent.counted_label import levels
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


def top_choices(sheet) -> dict:
    """PIANO_COLLOQUIO_CONFERME §2: the requirement, the time order and the desired value of the top of the box,
    prefilled with the interview's proposal; the box is their one source until the confirmation."""
    low, high = sheet.specs or (None, None)
    return {"order_col": ROW_ORDER if sheet.row_order else sheet.order_col, "desired": sheet.desired,
            "write_reference": figure(sheet.reference_value), "write_spec_lower": figure(low),
            "write_spec_upper": figure(high)}


def draft_of(sheet) -> dict:
    """The roles screen before the person's changes: the table's roles and the box's closed choices."""
    choices = {name: getattr(sheet, name) for name in T.CHOICE if name not in ("no_defect", *PAIRS)}
    return {"roles": dict(sheet.columns), "choices": {**choices, "no_defect": sheet.no_defect and sheet.no_defect[1],
                                                      "project_question": sheet.project_question or sheet.messages[0],
                                                      **dict.fromkeys(PAIRS), **dict.fromkeys(KEPT, "keep"),
                                                      **top_choices(sheet)}}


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
        for name, value in top_choices(project["sheet"]).items():  # a draft made before the top of the box
            choices.setdefault(name, value)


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


def _period_names(sheet, data) -> dict[str, str]:
    """The period columns of the confirmed date order, by unit: only the reference period (PIANO_PERIODO_DI_RIFERIMENTO:
    the one the person chose in the box, or the day when the menu was left empty), otherwise the three; a day of an
    order without a clock is the order itself."""
    order = sheet.order_col
    if not order or order not in data.columns or not pd.api.types.is_datetime64_any_dtype(data[order]):
        return {}
    return {p: order if p == "date" and _day_column(data, order) == order else f"{order}_{p}"
            for p in ((sheet.period,) if sheet.period else PARTS)}


def _period_columns(state, sheet, data, missing, lines):
    order = sheet.order_col
    if order and not missing and pd.api.types.is_datetime64_any_dtype(data[order]):
        parts = [p for p, name in _period_names(sheet, data).items() if name not in data.columns]
        if parts:
            data, _, _ = prepare_dataset_with_report(data, clean_names=False, convert_types=False,
                                                     date_columns=[order], date_parts=parts)
            lines.append(say(state, T.PAGE["added" if len(parts) > 1 else "added.one"],
                             cols=", ".join(f"`{order}_{p}`" for p in parts), order=order))
    return data


def _new_name(data, name: str) -> str:
    """A column name the table does not hold yet: the name itself, or with a number after it."""
    return next(f"{name}_{k}" if k else name for k in range(len(data.columns) + 1)
                if (f"{name}_{k}" if k else name) not in data.columns)


def confirmed_columns(state, sheet, data, lines):
    """The columns Python adds to the person's table at the confirmation (PIANO_COLLOQUIO_CONFERME §§1, 3, decisions 1
    and 2), with their line in the chat:
    - a measure by categories with more than two values and a desired value: a 0/1 column, 1 where the value is not
      the desired one; it becomes the measure (value that counts 1, fewer is better), the person's column a part of it;
    - confirmed parallel processes: a column of the measure for each value of their column, empty elsewhere, on which
      the charts over time are made. Returns the data, the sheet and {value of the process column: column}."""
    measure = sheet.measure_col
    if sheet.desired is not None and sheet.measure_type != "yes_no" and measure:
        values = levels(data[measure], len(data))
        if len(values) > 2:
            name = _new_name(data, f"{measure}_not_desired")
            flag = (data[measure] != sheet.desired).astype(int).where(data[measure].notna())
            data = data.assign(**{name: flag})
            event = next(v for v in levels(data[name], 3) if v == 1)
            columns = {**sheet.columns, measure: Column("part_of_measure"), name: Column("measure")}
            sheet = replace(sheet, measure_col=name, measure_type="yes_no", event=event, direction="lower",
                            magnitude="share", desired_of=measure, columns=columns)
            lines.append(say(state, T.PAGE["desired_flag"], col=name, source=measure, v=sheet.desired))
    streams = {}
    if sheet.stream_col and sheet.measure_col:
        measure, stream = sheet.measure_col, sheet.stream_col
        for value in sorted(data[stream].dropna().unique(), key=str):
            plain = value.item() if hasattr(value, "item") else value
            name = _new_name(data, f"{measure}_{plain}")
            data = data.assign(**{name: data[measure].where(data[stream] == value)})
            streams[plain] = name
        if streams:
            lines.append(say(state, T.PAGE["stream"], cols=", ".join(f"`{n}`" for n in streams.values()),
                             source=measure, stream=stream))
    return data, sheet, streams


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
    lines, streams = [], {}
    try:
        sheet = draft_sheet(state)
        missing = define_missing(sheet, data)
        stopping = missing or stop_reason(sheet, data)
        # correction of 11 December 2026: the menu of the reference period shown and left empty, Python uses the day,
        # exactly as if the person had chosen it; the sheet keeps the empty choice, the roles read the source
        default_period = not sheet.period and bool(period_parts(project, data))
        used = replace(sheet, period="date") if default_period else sheet
        data = _period_columns(state, used, data, missing, lines)
        # the period columns of the confirmed order in the table, also those an earlier project made (a new project
        # after «Reset assessment» runs on the table that holds them): not only the columns added now
        periods = tuple(name for name in _period_names(used, data).values()
                        if name in data.columns and (used.period or name != used.order_col))
        if stopping:
            data = _start_stopped(state, sheet, data, lines)
        else:
            data, sheet, streams = confirmed_columns(state, sheet, data, lines)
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
        chain = project["chain"] = conductor.start(project, data, revision=revision, period_columns=periods,
                                                   streams=streams, default_period=default_period)
        opening = " ".join([chain.person["question"], *chain.person["said"]])
        conductor.chat(chain, state, opening, model, ports, say(state, T.PAGE["assessment_message"]), opening=True)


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


SIGNED = re.compile(r"(?<![\w.,])([-−+])\s?(?=\d)")
EXPONENT = re.compile(r"(?<=\d)[eE]([-−+]?)(?=\d)")
COMPARISON = re.compile(r"[<>≤≥≠]")
INTERVAL = re.compile(r"(-?\d+(?:[.,]\d+)*) to (-?\d+(?:[.,]\d+)*)")
NUMERAL = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
NAME = r"`[^`\n]+`"
# the quantitative relations the application writes, each sent to the translator as one mark it cannot open, written
# between backticks so that app_texts sends it as a slot it is told to keep (review of block 3, T1). The relations with
# words go with a model of their words, translated in the same request, whose marks must come back in the same order:
# a group with its reference, estimate and interval; a column with its estimate and interval; an interval. The
# relations without words are put back as written: a group of a process, a comparison, a number with an exponent, a
# reference of the register. Longest first.
SHAPES = (
    (re.compile(rf"({NAME}) = ({NAME}) against ({NAME}) ({NUMERAL}) \(({NUMERAL}) to ({NUMERAL})\)"),
     "{1} = {2} against {3} {4} ({5} to {6})"),
    (re.compile(rf"({NAME}) ({NUMERAL}) \(({NUMERAL}) to ({NUMERAL})\)"), "{1} {2} ({3} to {4})"),
    (re.compile(rf"({NUMERAL}) to ({NUMERAL})"), "{1} to {2}"),
    (re.compile(rf"{NAME} = {NAME}"), None),
    (re.compile(rf"{NUMERAL} ?[<>≤≥≠=] ?{NUMERAL}"), None),
    (re.compile(r"-?\d+(?:\.\d+)?[eE][-+]?\d+"), None),
    (re.compile(r"\br\d+\b"), None))
QUANTITY = re.compile("|".join(f"(?:{shape.pattern})" for shape, _ in SHAPES))
MARK = re.compile(r"`⟪([A-Z]+|\d+)⟫`")
BACKTICKED = re.compile(r"`[^`\n]+`")
# the names a translation keeps as they are: between backticks (the marks of the relations too) or quotation marks
NAMED = re.compile(r"`[^`\n]+`|«[^»\n]*»|“[^”\n]*”|\"[^\"\n]*\"")


def _signs(text: str) -> Counter:
    """The signs written before a number (a minus, written - or −, and a plus), the signs of the exponents and the
    comparison signs."""
    return Counter(["-" if sign in "-−" else sign for sign in SIGNED.findall(text)]
                   + ["e-" if sign and sign in "-−" else "e+" for sign in EXPONENT.findall(text)]
                   + COMPARISON.findall(text))


def _ends_kept(source: str, translation: str) -> bool:
    """Each interval «low to high» of the English text keeps its two ends in the same order in the translation (a
    decimal point may be a comma there), when both ends can be found once each. (The intervals of the delivery travel
    as marks: see `QUANTITY`.)"""
    for low, high in INTERVAL.findall(source):
        if low == high:
            continue
        spots = []
        for end in (low, high):
            forms = [end] + ([comma] if (comma := _comma_form(end.lstrip("-"))) else [])
            found = [m.start() for form in forms for m in re.finditer(rf"(?<![\d.,]){re.escape(form.lstrip('-'))}"
                                                                      rf"(?![\d]|[.,]\d)", translation)]
            if len(found) != 1:
                break
            spots.append(found[0])
        if len(spots) == 2 and spots[0] > spots[1]:
            return False
    return True


def strict_kept(source: str, translation: str) -> bool:
    """For the paragraphs the application adds to the delivery of the Statistical Assessment (block 3 of
    PIANO_MIGLIORAMENTO_VALUTAZIONE_STATISTICA_A_B_D_G.md, §3.2), on top of the check every translation already passes
    in app_texts (numbers, quoted names, column names, slots): the same signs before the numbers, of the exponents and
    of the comparisons, the ends of each interval in the same order, the names between backticks in the same order,
    and no placeholder of a text left unfilled. app_texts.py, shared with the ordinary chat and protected by its
    fingerprint, is not changed."""
    if re.search(r"\{[A-Za-z_]+\}", translation) and not re.search(r"\{[A-Za-z_]+\}", source):
        return False
    return (_signs(source) == _signs(translation) and _ends_kept(source, translation)
            and BACKTICKED.findall(source) == BACKTICKED.findall(translation))


def _letters(number: int) -> str:
    out = ""
    number += 1
    while number:
        number, rest = divmod(number - 1, 26)
        out = chr(65 + rest) + out
    return out


def _template(numbers: int, template: str) -> str:
    return template.format(*[""] + [f"`⟪{n}⟫`" for n in range(1, numbers + 1)])


def _marked(paragraph: str) -> tuple[str, list[tuple[str | None, list[str], str]]]:
    """The paragraph with each quantitative relation replaced by a mark `⟪A⟫`, `⟪B⟫`… (lettered within the paragraph,
    so that the same paragraph is always sent the same way), and for each relation in mark order: the model of its
    words (None when it has none), its parts and its text."""
    spans: list[tuple[str | None, list[str], str]] = []

    def mark(match):
        text = match.group(0)
        for shape, template in SHAPES:
            found = shape.fullmatch(text)
            if found:
                parts = list(found.groups())
                spans.append((_template(len(parts), template) if template else None, parts, text))
                break
        return f"`⟪{_letters(len(spans) - 1)}⟫`"
    return QUANTITY.sub(mark, paragraph), spans


def _local(text: str, comma: bool) -> str:
    """A number (or the numbers of a relation without words, never inside a name) with a decimal comma when the
    translations of the delivery write one (a decimal point may be a comma in a translation, as app_texts allows)."""
    if not comma:
        return text

    def one(match):
        number = match.group(0)
        mantissa, exponent = re.match(r"(-?[\d.]+)(.*)", number).groups()
        sign = "-" if mantissa.startswith("-") else ""
        local = _comma_form(mantissa.lstrip("-"))
        return sign + local + exponent if local else number
    return re.sub(rf"{NAME}|{NUMERAL}", lambda m: m.group(0) if m.group(0).startswith("`") else one(m), text)


# a number with what belongs to it: the sign written before it (a minus, written - or −, or a plus; not a hyphen
# inside a word or a number) and the percent sign after it, with or without a space (correction of the review of the
# interventi conclusivi, 16/12: «+2.2 ml and -1.9 ml» must not become «-2.2 ml and +1.9 ml», nor «10.02%» «10.02»)
QUANTITY_NUMBER = re.compile(rf"(?:(?<![\w.,])([-−+])\s?)?({NUMBER.pattern})(\s?%)?")


def _anchors(text: str, columns: list[str]) -> list[str]:
    """What a translation keeps as it is, in the order of the text (completion of T1 of the review of block 3): the
    marks of the relations, the names between backticks or quotation marks, the column names of the file (whole, as
    app_texts reads them) and the numbers outside them, each with its own sign and percent sign (`QUANTITY_NUMBER`)."""
    names = sorted({name for name in columns if len(name) >= 3}, key=len, reverse=True)
    parts = [NAMED.pattern, *(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])" for name in names),
             QUANTITY_NUMBER.pattern]
    return [match.group(0) for match in re.finditer("|".join(f"(?:{part})" for part in parts), text)]


def _quantity(anchor: str) -> tuple[str, str, bool] | None:
    """A number of `_anchors` as its sign (a minus written either way counts once), digits and percent sign; None for
    a mark or a name."""
    found = QUANTITY_NUMBER.fullmatch(anchor)
    if not found:
        return None
    sign, number, percent = found.groups()
    return ("-" if sign in ("-", "−") else sign or ""), number, bool(percent)


def _same_order(source: str, translation: str, columns: list[str]) -> bool:
    """The marks, names and numbers of the text in the translation, each once and all in the same order one after the
    other: a mark cannot change place with a number, nor a number with a name, nor two of them with each other, so a
    value never ends up beside the word of another; and each number keeps its own sign and percent sign, so two signs
    cannot change place between two numbers nor a percent sign be lost or moved (a decimal point may be a comma, a
    space may come before the percent sign)."""
    # a column name counts as a name only where the text writes it bare: a word of the translation equal to a column
    # name the text writes only between backticks is a word of its language («Schicht» → «shift», for `shift`; live
    # check of 17/12), never a name moved or added; the names between backticks are compared as they are
    bare = NAMED.sub(" ", source)
    columns = [name for name in columns if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", bare)]
    first, second = _anchors(source, columns), _anchors(translation, columns)
    if len(first) != len(second):
        return False
    for a, b in zip(first, second):
        one, other = _quantity(a), _quantity(b)
        if one is None or other is None:
            if a != b:
                return False
        elif one[0] != other[0] or one[2] != other[2] or (one[1] != other[1] and _comma_form(one[1]) != other[1]):
            return False
    return True


def _commas(marked: str, translation: str) -> bool:
    return any(a != b for a, b in zip(NUMBER.findall(marked), NUMBER.findall(translation)))


def _filled(translated: str | None, parts: list[str], comma: bool) -> str | None:
    """A relation with words in the person's language: the translated model with its parts put back, when its marks
    came back each once and in the same order (the order of value, group, reference, estimate and ends)."""
    if translated is None or [int(n) for n in MARK.findall(translated)] != list(range(1, len(parts) + 1)):
        return None
    return MARK.sub(lambda match: _local(parts[int(match.group(1)) - 1], comma), translated)


def _unmarked(marked: str, translation: str, values: list[str | None], columns: list[str]) -> str | None:
    """The translation with the relations put back, or None when it is not safe: a mark lost, repeated, added or
    moved, the marks, names and numbers not all in the same order (`_same_order`), a relation with words whose model
    is not safe."""
    if (MARK.findall(translation) != MARK.findall(marked) or not _same_order(marked, translation, columns)
            or any(value is None for value in values)):
        return None
    return MARK.sub(lambda match: values[_index(match.group(1))], translation)


def _index(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - 64
    return number - 1


def _composed(state, model, blocks: list[tuple[str, tuple]]) -> list[str]:
    """The texts the application composed at the end, in the person's language, with one translation request for
    every paragraph not yet translated in the session (review of block 3, C1: the paragraphs together, each checked on
    its own). `blocks`: each text with the parts already in the person's language, kept as they are. Each paragraph of
    the application travels with its quantitative relations as marks, and the words of the relations as models in the
    same request (T1); it is used translated only when the marks come back in the same order, the numbers outside them
    are the same in the same order, every model keeps its marks in order, and the checks of app_texts and `strict_kept`
    pass; otherwise it stays in English, without another call."""
    session, data = conversation(state), state.get("data")
    columns = [str(c) for c in data.columns] if data is not None else []
    tag = session.known_language
    if english(tag):
        return [text for text, _ in blocks]
    split = []
    for text, own in blocks:
        parts = [text]
        for item in sorted({piece for piece in own if piece and piece in text}, key=len, reverse=True):
            parts = [piece for part in parts for piece in (_split(part, item) if isinstance(part, str) else [part])]
        split.append(parts)
    marked = {}
    for parts in split:
        for part in parts:
            if isinstance(part, str):
                for piece in PARAGRAPH.split(part):
                    if piece.strip():
                        marked[piece.strip()] = _marked(piece.strip())
    templates = list(dict.fromkeys(t for _, spans in marked.values() for t, _, _ in spans if t))
    if model is not None:
        translate_all(model, session.app_texts, tag, [text for text, _ in marked.values()] + templates, columns,
                      protect=True)
    translations = {core: session.app_texts.get(_key(tag, text)) for core, (text, _) in marked.items()}
    comma = any(_commas(text, translations[core]) for core, (text, _) in marked.items()
                if translations[core] is not None)
    out = []
    for parts in split:
        pieces = []
        for part in parts:
            if isinstance(part, tuple):
                pieces.append(part[0])
                continue
            for piece in PARAGRAPH.split(part):
                core = piece.strip()
                if not core:
                    pieces.append(piece)
                    continue
                text, spans = marked[core]
                translation = translations[core]
                back = None
                if translation is not None:
                    values = [_local(whole, comma) if template is None
                              else _filled(session.app_texts.get(_key(tag, template)), parts, comma)
                              for template, parts, whole in spans]
                    back = _unmarked(text, translation, values, columns)
                safe = back if back is not None and strict_kept(core, back) else core
                pieces.append(piece.replace(core, safe, 1))
        out.append("".join(pieces))
    return out


# The check of the language of the whole delivery (interventi conclusivi del Blocco 3, 16/12): the texts of the model
# (interpretations, synthesis, recommendations) are never translated and the application's may stay in English when
# their translation is not safe, so the whole delivery is read once, paragraph by paragraph, and only the paragraphs
# in another language are recovered. At most two calls for each delivery: one to read the languages, one to recover;
# never a third, never a second reading of what was recovered.
LANGUAGES = ("The next message gives numbered paragraphs of a report written for a person. Return in `languages` one "
             "item for every number: `language`, the language the words of the paragraph are written in, as a short "
             "language tag (en, it, fr, de, ja, zh-Hans…); `mixed`, true when a whole sentence or clause of it is in "
             "another language. Do not count as words of the paragraph the sign ⟨⟩ (a name of the data file), the "
             "emptied quotations, numbers, symbols, references such as r3, and technical terms or abbreviations that "
             "are written the same in many languages (p-value, R², VIF). Translate nothing.")
RECOVER = ("The next message gives a target language and numbered texts of a statistical report, written for the person "
           "in another language or in more than one. Return in `translations` one item for every number, with the "
           "same number and the text written entirely in the target language with the same meaning: every word must "
           "become a word of that language; nothing added, nothing left out. Leave unchanged the numbers, the texts "
           "between backticks or quotation marks, the Markdown formatting and the line breaks, and keep each number "
           "and each mark beside the words it belongs to." + SLOTS)


class ParagraphLanguage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int
    language: str
    mixed: bool


class ReportLanguages(BaseModel):
    """The language of each numbered paragraph of the report."""
    model_config = ConfigDict(extra="forbid")

    languages: list[ParagraphLanguage]


def _primary(tag: str | None) -> str:
    return (tag or "en").strip().split("-")[0].split("_")[0].lower()


def _wrong_language(model, tag: str, cores: list[str], columns: list[str]) -> list[str] | None:
    """The paragraphs not written in the language `tag` (another language, or a sentence of another one), read by the
    model on the paragraphs with the names of the file and the quotations hidden, as the language of a message is
    read (`scope_guard.message_language`), so that the language of the data never decides; None when the call fails
    or its answer does not cover every paragraph."""
    shown = {number: masked_names(core, columns) for number, core in enumerate(cores, 1)}
    payload = {"paragraphs": {str(number): text for number, text in shown.items()}}
    try:
        answer = invoke_structured(model, ReportLanguages, [SystemMessage(content=LANGUAGES),
                                                            HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
    except Exception:
        return None
    read = {item.number: item for item in answer.languages}
    if set(read) != set(shown):
        return None
    return [core for number, core in enumerate(cores, 1)
            if read[number].mixed or _primary(read[number].language) != _primary(tag)]


def _pointed(text: str) -> str:
    """The text with each number written with a decimal comma written with a decimal point, in the cases `_comma_form`
    writes a comma (not exactly three digits after it, or nothing but 0 before it): «10,02 %» becomes «10.02 %», «4,29e-17»
    «4.29e-17», «10,375» stays. The checks of a translation compare its numbers with an English text, whose decimal mark is
    a point; a paragraph to recover is not English, and its correct translation into English, with «10.02%», was refused
    (live check of 17/12 on the delivery of the user: three correct translations refused three times out of three)."""
    def one(match):
        whole, part = match.group(1), match.group(2)
        return f"{whole}.{part}" if _comma_form(f"{whole}.{part}") else match.group(0)
    return re.sub(r"(?<![\d.,])(\d+),(\d+)(?![\d]|[.,]\d)", one, text)


def _recovered(model, tag: str, cores: list[str], columns: list[str]) -> tuple[dict[str, str], bool]:
    """The paragraphs written again in the language `tag`, with one call: each with its quantitative relations as
    marks and the words of the relations as models in the same request, its names, quotations and column names as
    slots (as in `_composed`, T1); one is used only when the marks, names and numbers come back in the same order and
    the checks of `kept` and `strict_kept` pass, otherwise the paragraph stays as it was. Returns them and whether the
    call answered."""
    plans = [(core, *_marked(_pointed(core))) for core in cores]  # its numbers with a decimal point (`_pointed`)
    templates = list(dict.fromkeys(template for _, _, spans in plans for template, _, _ in spans if template))
    texts = [marked for _, marked, _ in plans] + templates
    slotted = [_slotted(text, columns) for text in texts]
    payload = {"target_language": tag, "texts": {str(number): text for number, (text, _) in enumerate(slotted, 1)}}
    try:
        answer = invoke_structured(model, TextTranslation, [SystemMessage(content=RECOVER),
                                                            HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
    except Exception:
        return {}, False
    by_number = {item.number: item.text for item in answer.translations}
    back = {}
    for number, (text, (_, spans)) in enumerate(zip(texts, slotted), 1):
        translation = by_number.get(number)
        back.setdefault(text, _restored(translation, spans) if translation is not None and spans else translation)
    comma = any(back.get(marked) is not None and _commas(marked, back[marked]) for _, marked, _ in plans)
    out = {}
    for core, marked, spans in plans:
        translation = back.get(marked)
        if translation is None:
            continue
        values = [_local(whole, comma) if template is None else _filled(back.get(template), parts, comma)
                  for template, parts, whole in spans]
        result = _unmarked(marked, translation, values, columns)
        if result is not None and strict_kept(_pointed(core), result) and kept(_pointed(core), result, columns):
            out[core] = result
    return out, True


def _has_words(text: str, columns: list[str]) -> bool:
    """A paragraph with words to read: not only names of the file, quotations, numbers, symbols and references."""
    return bool(re.search(r"[^\W\d_]", re.sub(r"\br\d+\b", " ", masked_names(text, columns).replace("⟨⟩", " "))))


def _language_checked(state, model, chain, parts: list[str]) -> list[str]:
    """The delivery with the paragraphs in another language than the person's recovered (see `LANGUAGES`): the
    interpretations, the synthesis, the recommendations, the paragraphs of the application and the lines of the page,
    all of it as it is assembled. When the reading fails nothing changes; when the recovery fails, or the recovery of
    a paragraph is not safe, that paragraph stays as it was. What happened goes into `chain.language_check`."""
    tag = conversation(state).known_language or "en"
    data = state.get("data")
    columns = [str(c) for c in data.columns] if data is not None else []
    cores = list(dict.fromkeys(piece.strip() for part in parts for piece in PARAGRAPH.split(part) if _has_words(
        piece.strip(), columns)))
    check = chain.language_check = {"language": tag, "paragraphs": len(cores), "calls": 0, "wrong": [],
                                    "recovered": 0, "kept": 0, "outcome": ""}
    if model is None or not cores:
        check["outcome"] = "not read: no model" if model is None else "nothing to read"
        return parts
    wrong = _wrong_language(model, tag, cores, columns)
    check["calls"] = 1
    if wrong is None:
        check["outcome"] = "not read: the reading failed, the delivery is as assembled"
        return parts
    check["wrong"] = wrong
    if not wrong:
        check["outcome"] = "every paragraph in the language of the person"
        return parts
    recovered, answered = _recovered(model, tag, wrong, columns)
    check.update(calls=2, recovered=len(recovered), kept=len(wrong) - len(recovered),
                 outcome="recovered" if len(recovered) == len(wrong) else
                 "partly recovered: the others stay as they were" if recovered else
                 "not recovered: the recovery failed, the paragraphs stay as they were" if not answered else
                 "not recovered: no recovery was safe, the paragraphs stay as they were")
    out = []
    for part in parts:
        pieces = []
        for piece in PARAGRAPH.split(part):
            core = piece.strip()
            pieces.append(piece.replace(core, recovered[core], 1) if core in recovered else piece)
        out.append("".join(pieces))
    return out


def _translated(state, model, text: str, own=()) -> str:
    """One text the application composed, in the person's language: see `_composed`."""
    return _composed(state, model, [(text, tuple(own))])[0]


def result_notes(messages, artifact_ids) -> dict[str, list[str]]:
    """The notes of each result of the delivery («Parameters» and the minor warnings of its checks), as the answer of
    the chat that showed it wrote them, so that they stay under the summary when the internal dialogue is not drawn.
    The first answer with notes for a result gives them; a result shown without notes has none here either."""
    wanted, notes = set(artifact_ids), {}
    for message in messages:
        for key, value in (message.get("artifact_notes") or {}).items():
            if key in wanted and value and key not in notes:
                notes[key] = list(value)
    return notes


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
    if project["stop"] and chain.moves > 0 and not chain.ended():
        chain.end()  # the phase stopped: what its criteria reached
    blocks = []
    data = state.get("data")
    columns = [str(c) for c in data.columns] if data is not None else []
    if chain.sections:  # the conductor's texts for the person as written; the application's lines translated, without
        # the internal names of the analyses (interventi conclusivi del Blocco 3: `conductor.for_person`)
        blocks.append(("\n\n".join(s["text"] if s["by"] == "conductor" else conductor.for_person(s["text"], columns)
                                   for s in chain.sections),
                       tuple(s["text"] for s in chain.sections if s["by"] == "conductor")))
    chain.finish_measure(state)
    begun = chain.phase == "Analyze" and chain.moves > 0
    if project["stop"] and begun and chain.selection is None:
        chain.selection = {"status": "not_run", "ref": None, "reason": T.SELECTION["stopped"]}
    # the paragraphs Python writes from the register and the confirmed Define (PIANO_COLLOQUIO_CONFERME §3,
    # PIANO_ACCORTEZZE.md step D, decision 5): one list with the conditions of each, the one the synthesis read
    # (plan A, B, D, G, block 3, §3.1), so that it neither repeats them nor counts on one that is not here; all
    # translated in one request with the texts of the steps (review of block 3, C1), each paragraph checked on its
    # own, the texts already in the person's language never sent
    blocks += [(conductor.for_person(addition["text"], columns), ()) for addition in conductor.delivery_additions(chain)]
    parts = _composed(state, model, blocks)
    for kept in (item for item in chain.flagged_texts if item.get("shown", True)):  # decision 6: the sentence of
        # the synthesis the check still found in contrast the second time, with the result it contradicts, as a limit
        parts.append(_translated(state, model, T.FLAGGED) + f" «{kept['sentence']}» "
                     + _translated(state, model, T.FLAGGED_LINE.format(line=kept["line"])))
    if project["stop"]:
        parts.append(say(state, T.PAGE["assessment_stopped"]))
    if chain.failed:  # two answers of the conductor in a row without a usable move: an error of the application
        parts.append(say(state, T.PAGE["assessment_error"]))
    parts = _language_checked(state, model, chain, parts)  # the whole delivery, also what the summary reads
    text = "\n\n".join(parts) or say(state, T.PAGE["no_summary"])
    state["agent_messages"].append({"role": "assistant", "content": text, "summary_text": text,
                                    "artifact_ids": list(chain.artifact_ids),
                                    "artifact_notes": result_notes(state["agent_messages"], chain.artifact_ids)})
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
