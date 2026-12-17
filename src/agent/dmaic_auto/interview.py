"""The interview of the autonomous DMAIC project (09; rules in 06 §3, §3.1): two exchanges, two structured
calls. The first asks the questions and proposes a role for every column; the second fills the sheet. Python
checks every field: the person's words with `quoted_request`, values among the column values with their
type, numbers among those the person wrote, columns in their form; no check makes a new call. The language
is asked once per project with `message_language` (file 13, rows 1-3)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.agent.conversation import with_known_language
from src.agent.conversation_actions import quoted_request
from src.agent.conversation_tools import LANGUAGE_TAG
from src.agent.counted_label import levels
from src.agent.data_context import prompt_profile
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.sheet import (DIRECTIONS, MAGNITUDES, MEASURE_TYPES, RELIABILITY, ROLES, STATUSES, TOPICS,
                                        WRITTEN, Answer, Column, Context, Sheet, named, person_words)
from src.agent.dmaic_auto.worklist import MAX_GROUPS, PERIOD_PARTS, is_count
from src.agent.llm_factory import invoke_structured
from src.agent.manual_results import written_numbers
from src.agent.scope_guard import message_language

MAX_CAUSES = 30  # 06 §3.1: at most 30 possible causes
MAX_QUESTIONS = 15  # 14 B.1: the boxes of the form, starting value


class RoleProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    role: Literal[ROLES]
    reason: str
    modifiable: bool
    reading: Literal["groups", "numeric", ""]

    @field_validator("reading", mode="before")
    @classmethod
    def _no_reading(cls, value):
        """A null reading means no reading, as the empty string (seen with Mistral, 10 December 2026)."""
        return "" if value is None else value


def _valid_roles(value):
    """The items of a list of roles are read one by one: an invalid item (a missing or a renamed field) is dropped, not
    the whole answer; its column keeps the role already proposed (`fill`) or Python's (`merged_roles`)."""
    if not isinstance(value, list):
        return value
    kept = []
    for item in value:
        try:
            kept.append(RoleProposal.model_validate(item))
        except ValidationError:
            pass
    return kept


class Questions(BaseModel):
    """The first exchange: the language of the first message, the questions, a role for every column."""
    model_config = ConfigDict(extra="forbid")

    language: str
    questions: list[str]
    roles: list[RoleProposal]

    _roles_one_by_one = field_validator("roles", mode="before")(_valid_roles)


class Link(BaseModel):
    """File 20 §1: what a box of the form (its number; 0 is the free note) refers to: one or more topics of the sheet,
    the columns of the file it concerns and how the answer stands. Used only to choose the context of each stage."""
    model_config = ConfigDict(extra="forbid")

    box: int
    topics: list[Literal[TOPICS]]
    columns: list[str]
    status: Literal[STATUSES]


class Filled(BaseModel):
    """The second exchange: the items of the sheet with the person's words, and the roles updated by them."""
    model_config = ConfigDict(extra="forbid")

    effect: str
    population: str
    measure_col: str
    measure_quote: str
    measure_type: Literal[MEASURE_TYPES]
    exposure_quote: str
    event: str
    direction: Literal[DIRECTIONS]
    direction_quote: str
    magnitude: Literal[MAGNITUDES]
    magnitude_quote: str
    target: str
    comparison_col: str
    comparison_quote: str
    worse_group: str
    other_group: str
    order_col: str
    order_quote: str
    reliability: Literal[RELIABILITY]
    reliability_quote: str
    # before the hypothesis's words, so the model classifies first: only `precise` keeps them (never stored)
    hypothesis_status: Literal["precise", "none", "not_said"] | None = None
    cause_text: str
    cause_col: str
    solution: str
    paired_columns: list[str]
    paired_quote: str
    reference_value: str
    reference_quote: str
    expected_side: Literal["above", "below", ""]
    spec_lower: str
    spec_upper: str
    spec_lower_col: str
    spec_upper_col: str
    spec_quote: str
    no_defect_col: str
    no_defect_value: str
    no_defect_quote: str = ""  # used only with a value, and only when the person's words confirm it
    long_pairs: str
    inadequate_part: str
    change: str
    stream_col: str
    stream_reason: str
    roles: list[RoleProposal]
    links: list[Link] = Field(default_factory=list)
    project_question: str | None = None
    order_rows: bool = False  # PIANO_COLLOQUIO_CONFERME §1: «the rows are already in time order»
    desired_value: str = ""  # the requirement of a measure by categories: the value the person wants
    # PIANO_PERIODO_DI_RIFERIMENTO: the unit of time the person said, with their words; kept only with them
    period: Literal["", *PERIOD_PARTS] = ""
    period_quote: str = ""

    _roles_one_by_one = field_validator("roles", mode="before")(_valid_roles)

    @field_validator("hypothesis_status", mode="before")
    @classmethod
    def _unknown_status(cls, value):
        """A value outside the three is read as missing, not as an error of the whole sheet (as the roles)."""
        return value if value in ("precise", "none", "not_said") else None


@dataclass
class Opening:
    """What the person receives after the first message: the questions (a box each) and the table of the proposed
    roles."""
    language: str
    first: str
    questions: list[str]
    table: list[dict]  # per column: type, distinct, missing, role, reason, modifiable, reading, by
    log: list[str] = field(default_factory=list)


def kind(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    return "numeric" if pd.api.types.is_numeric_dtype(series) else "text"


def python_roles(data: pd.DataFrame, columns: list[str] | None = None) -> dict[str, str | None]:
    """06 §3.1, decision 3: identifier for text or whole numbers with a value per row; one value: not used."""
    roles = {}
    for name in columns or list(data.columns):
        series, distinct = data[name], int(data[name].nunique())
        whole = kind(series) == "text" or (kind(series) == "numeric" and bool((series.dropna() % 1 == 0).all()))
        roles[name] = ("identifier" if distinct == len(data) and len(data) > 1 and whole else
                       "not_used" if distinct <= 1 else None)
    return roles


SHARED = "rows sharing their value with another row"  # decision 6: the fact Python gives on a possible order


def shared(series: pd.Series) -> int:
    """Decision 6: the rows sharing their value with another row, for the model (interview) and the box."""
    return int(series.dropna().duplicated(keep=False).sum())


def column_rows(data: pd.DataFrame, columns: list[str]) -> list[dict]:
    """The profile of the table of roles; date and numeric columns also give the rows sharing a value."""
    return [{"column": name, "type": kind(data[name]), "distinct": int(data[name].nunique()),
             "missing": int(data[name].isna().sum()),
             **({SHARED: shared(data[name])} if kind(data[name]) != "text" else {})}
            for name in columns]


def normalized(data: pd.DataFrame, name: str, role: str, modifiable: bool, reading: str) -> Column:
    """`modifiable` only for a possible cause; `reading` only for a numeric possible cause with 3 to 10 values."""
    values = data[name].dropna()
    grouped = role == "cause" and kind(data[name]) == "numeric" and 2 < values.nunique() <= MAX_GROUPS
    return Column(role, modifiable and role == "cause", reading if grouped and reading else None)


def merged_roles(data: pd.DataFrame, columns: list[str], proposals: list[RoleProposal],
                 log: list[str]) -> tuple[dict[str, Column], dict[str, tuple[str, str]]]:
    """Python's proposals hold over the model's (09 §3); a column without a valid proposal is `not_used`. Returns the
    columns and, per column, the reason and who proposed the role."""
    by_name = {p.column: p for p in proposals if p.column in columns}
    for p in proposals:
        if p.column not in columns:
            log.append(f"role for an unknown column discarded: {p.column!r}")
    roles, reasons = {}, {}
    for name, fixed in python_roles(data, columns).items():
        proposal = by_name.get(name)
        if fixed:
            if proposal and proposal.role != fixed:
                log.append(f"role of {name!r}: Python's {fixed!r} kept over the model's {proposal.role!r}")
            roles[name], reasons[name] = Column(fixed), (T.ROLE_REASON[fixed], "python")
        elif proposal:
            roles[name] = normalized(data, name, proposal.role, proposal.modifiable, proposal.reading)
            reasons[name] = (proposal.reason.strip(), "model")
        else:
            log.append(f"no role proposed for {name!r}: not_used")
            roles[name], reasons[name] = Column("not_used"), (T.ROLE_REASON["missing"], "python")
    return roles, reasons


def known_language(first: str, model: Any, columns: list[str], known: str | None, log: list[str]) -> str | None:
    """File 13, row 3: the language known in the session, otherwise asked once on the first message."""
    if known:
        return known
    language = message_language(first, model, columns=columns)
    log.append(f"language asked alone: {language or 'failed'}")
    return language


def resolved(known: str | None, declared: str, log: list[str]) -> str:
    """The known language over the declared one (`known_over_declared`); the declared tag only without a known one."""
    declared = declared.strip()
    if known:
        if declared and declared != known:
            log.append(f"declared language {declared!r} replaced by the known {known!r}")
        return known
    if LANGUAGE_TAG.fullmatch(declared):
        log.append(f"language from the model's field: {declared!r}")
        return declared
    log.append("no language known: English, as the response language policy says")
    return "en"


def _call(model: Any, schema, instruction: str, payload: dict, language: str | None):
    messages = [SystemMessage(content=instruction),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str))]
    return invoke_structured(model, schema, with_known_language(messages, language, None))


def ask(first: str, data: pd.DataFrame, columns: list[str], model: Any, known: str | None = None) -> Opening:
    """First exchange (09 §3): the language, then a call with the first message, the profile and the columns."""
    log: list[str] = []
    language = known_language(first, model, columns, known, log)
    rows = column_rows(data, columns)
    payload = {"message": first, "profile": prompt_profile(data[columns]), "columns": rows}
    try:
        answer = _call(model, Questions, T.INTERVIEW_ASK, payload, language)
    except Exception as error:  # the table still holds Python's proposals
        log.append(f"questions not available: {type(error).__name__}")
        answer = Questions(language="", questions=[], roles=[])
    language = resolved(language, answer.language, log)
    roles, reasons = merged_roles(data, columns, answer.roles, log)
    table = [{**row, "role": roles[row["column"]].role, "reason": reasons[row["column"]][0],
              "modifiable": roles[row["column"]].modifiable, "reading": roles[row["column"]].reading,
              "by": reasons[row["column"]][1]} for row in rows]
    questions = [q.strip() for q in answer.questions if isinstance(q, str) and q.strip()]
    if len(questions) > MAX_QUESTIONS:
        log.append(f"{len(questions)} questions: the first {MAX_QUESTIONS} kept")
    return Opening(language, first, questions[:MAX_QUESTIONS], table, log)


def value_of(data: pd.DataFrame, column: str, text: str) -> Any:
    """File 13, row 12: a value of the column read with its type, equal to the model's text as written; else None."""
    return next((value for value in levels(data[column], len(data)) if str(value) == text.strip()), None)


def fill(opening: Opening, answers: list[str], note: str, data: pd.DataFrame,
         model: Any, *, previous: Sheet | None = None, reconsider_measure: bool = False
         ) -> tuple[Sheet, list[str], dict[str, str]]:
    """Second exchange (09 §4; 14 B.4): the answers of the form's boxes (one per question, in order) and the free
    note. The person's messages are the first message, each answer that is not empty and the note, apart: the person's
    words are looked for only there, never in the questions. The model receives each question with its answer and the
    note. Then Python's checks; a field that fails stays empty, with its reason. Also what the model proposed and the
    checks did not keep (`not_read`): shown in the box for reference only, never counted (06 §3; correction 2 of
    file 15)."""
    log: list[str] = []
    answers = [(a or "").strip() for a in answers] + [""] * (len(opening.questions) - len(answers))
    note = (note or "").strip()
    messages = (opening.first, *(a for a in answers if a), *((note,) if note else ()))
    columns = [row["column"] for row in opening.table]
    payload = {"message": opening.first,
               "answers": [{"box": k, "question": q, "answer": a} for k, (q, a) in enumerate(zip(opening.questions,
                                                                                               answers), 1)],
               "note": note,
               "columns": [{k: row[k] for k in ("column", "type", "distinct", "missing", SHARED, "role", "modifiable",
                                                 "reading") if k in row} for row in opening.table]}
    earlier = previous.context if previous is not None else None
    if earlier is not None:
        payload["changed_boxes"] = [index for index, (old, text) in enumerate(zip(earlier.answers, answers), 1)
                                    if old.answer != text]
        payload["note_changed"] = earlier.note != note
        payload["previous_define"] = {"effect": previous.effect, "population": previous.population,
                                      "measure": previous.measure_col, "project_question": previous.project_question}
    try:
        filled = _call(model, Filled, T.INTERVIEW_FILL, payload, opening.language)
    except Exception as error:  # nothing said: Define stays open
        log.append(f"sheet not available: {type(error).__name__}")
        return Sheet(opening.language, messages, columns={c: Column("not_used") for c in columns},
                     context=context_of(opening, answers, note, [], columns, log)), log, {}
    proposed = {p.column for p in filled.roles}  # a column without a valid item keeps the role proposed before
    filled = filled.model_copy(update={"roles": [*filled.roles, *(
        RoleProposal(column=row["column"], role=row["role"], reason=row["reason"], modifiable=row["modifiable"],
                     reading=row["reading"] or "") for row in opening.table if row["column"] not in proposed)]})
    causes = {row["column"]: row for row in opening.table if row["role"] == "cause"}  # proposed with the questions
    sheet = checked(filled, opening.language, messages, data, columns, log, causes)
    filled, sheet = hypothesis_kept(filled, sheet, log)
    context = context_of(opening, answers, note, filled.links, columns, log)
    if earlier is not None:
        context = replace(context, answers=tuple(old if old.answer == new.answer else new
                                                 for old, new in zip(earlier.answers, context.answers)))
        if earlier.note == note:
            context = replace(context, note_topics=earlier.note_topics, note_columns=earlier.note_columns)
        if previous.measure_col and (reconsider_measure or sheet.measure_col != previous.measure_col):
            changed = [(box.answer, box.topics, box.columns) for box in context.answers
                       if box.box in payload["changed_boxes"]]
            if payload["note_changed"]:
                changed.append((note, context.note_topics, context.note_columns))
            sheet = _current_measure_fields(filled, sheet, previous, changed)
        else:
            sheet = _not_lost(sheet, previous)
    sheet = replace(sheet, context=context)
    return sheet, log, not_read(filled, sheet)


def hypothesis_kept(filled: Filled, sheet: Sheet, log: list[str]) -> tuple[Filled, Sheet]:
    """The person's hypothesis stays only when the model read a precise one (`hypothesis_status`), after the checks of
    its words and column. `none` or `not_said`: the model itself says it is no hypothesis, so its text is dropped also
    from what the box shows as not read. Status missing: the sheet keeps no hypothesis, but the model's text stays in
    the box as not read, so the person sees it and can give it."""
    if filled.hypothesis_status == "precise" or not (filled.cause_text.strip() or filled.cause_col.strip()):
        return filled, sheet
    log.append(f"hypothesis status {filled.hypothesis_status or 'missing'}: cause {filled.cause_text!r} not kept")
    if filled.hypothesis_status is not None:
        filled = filled.model_copy(update={"cause_text": "", "cause_col": ""})
    return filled, replace(sheet, cause_text="", cause_col=None)


def _current_measure_fields(candidate, sheet, previous, changed):
    """Keep earlier parameters with their Y. To move or add one, use words linked to this Y in the new inputs. The
    requirement (target value, limits, desired value), the time order and the parallel processes are never lost when
    the sheet is filled again (PIANO_COLLOQUIO_CONFERME §2): a new reading replaces them, an empty one keeps them; one
    that does not suit the new measure stays visible in the box with its reason."""
    return _not_lost(_current_parameters(candidate, sheet, previous, changed), previous)


def _not_lost(kept, previous):
    """The four items of the top of the box, read at an earlier filling, that the new reading left empty."""
    carried = {name: getattr(previous, name) for name in ("specs", "spec_columns", "reference_value", "expected_side",
                                                           "desired", "target")
               if getattr(kept, name) in (None, (None, None)) and getattr(previous, name) not in (None, (None, None))}
    if carried.get("specs") is not None and "spec_columns" not in carried:
        carried["spec_columns"] = previous.spec_columns
    if not kept.order_col and not kept.row_order and (previous.order_col or previous.row_order):
        carried.update(order_col=previous.order_col, row_order=previous.row_order)
    # the reference period goes with its order column and its measure: another of either leaves it empty
    order = carried.get("order_col", kept.order_col)
    if not kept.period and previous.period and order == previous.order_col and kept.measure_col == previous.measure_col:
        carried.update(period=previous.period)
    if not kept.stream_col and previous.stream_col and previous.stream_col != kept.measure_col:
        carried.update(stream_col=previous.stream_col, stream_reason=previous.stream_reason)
    return replace(kept, **carried)


def _current_parameters(candidate, sheet, previous, changed):
    measure = sheet.measure_col
    same = measure == previous.measure_col

    def linked(quote, topic):
        if not measure or not quote:
            return False
        fresh = []
        for text, topics, columns in changed:
            explicit = named(measure, [text]) and (same or not named(previous.measure_col, [text]))
            assigned = topic in topics and columns == (measure,)
            if explicit or assigned:
                fresh.append(text)
        return bool(person_words(quote, fresh))

    specs_match = (sheet.specs, sheet.spec_columns) == (previous.specs, previous.spec_columns)
    keep_specs = (same and specs_match) or linked(candidate.spec_quote, "specification_limits")
    keep_reference = ((same and (sheet.reference_value, sheet.expected_side) ==
                       (previous.reference_value, previous.expected_side)) or linked(candidate.reference_quote, "reference"))
    return replace(sheet, measure_quote=sheet.measure_quote if (
                       same and sheet.measure_quote == previous.measure_quote or linked(sheet.measure_quote, "measure")) else "",
                   specs=sheet.specs if keep_specs else None,
                   spec_columns=sheet.spec_columns if keep_specs else (None, None),
                   reference_value=sheet.reference_value if keep_reference else None,
                   expected_side=sheet.expected_side if keep_reference else None,
                   event=sheet.event if (same and type(sheet.event) is type(previous.event)
                                         and sheet.event == previous.event or linked(candidate.event, "event")) else None,
                   exposure_constant=sheet.exposure_constant and (
                       same and previous.exposure_constant or linked(candidate.exposure_quote, "exposure")),
                   target=sheet.target if (same and sheet.target == previous.target
                                           or linked(candidate.target, "target")) else None)


def context_of(opening: Opening, answers: list[str], note: str, links: list, columns: list[str],
               log: list[str]) -> Context:
    """File 20 §1: every box with its number and question before the empty answers are dropped, the note and the first
    message apart, and the model's links kept only when Python finds them valid: a box that exists and is not empty
    (0: the note, when there is one), topics of the closed list, columns of the file; a box linked twice keeps the
    first link. A link only chooses context: the values of the work come from the confirmed sheet."""
    kept: dict[int, Any] = {}
    for link in links:
        filled = link.box == 0 and note or 0 < link.box <= len(answers) and answers[link.box - 1]
        if not filled:
            log.append(f"link to box {link.box} discarded: no such box with an answer")
            continue
        if link.box in kept:
            log.append(f"second link to box {link.box} discarded")
            continue
        unknown = [c for c in link.columns if c not in columns]
        if unknown:
            log.append(f"link to box {link.box}: columns not in the file dropped: {unknown!r}")
        kept[link.box] = (tuple(dict.fromkeys(link.topics)), tuple(dict.fromkeys(c for c in link.columns
                                                                                 if c in columns)), link.status)
    boxes = tuple(Answer(k, q, a, *kept.get(k, ((), (), ""))) for k, (q, a) in enumerate(zip(opening.questions,
                                                                                          answers), 1))
    note_topics, note_columns, _ = kept.get(0, ((), (), ""))
    return Context(opening.first, boxes, note, note_topics, note_columns)


def not_read(f: Filled, sheet: Sheet) -> dict[str, str]:
    """Correction 2 of file 15: every item the model proposed that the checks emptied or changed, with the model's
    text, for the box: the person sees what was not read and can give it there. Never part of the sheet."""
    out = {name: text.strip() for name in (*WRITTEN, "target", "cause_text", "solution", "change", "long_pairs",
                                           "inadequate_part")
           if (text := getattr(f, name)).strip() and not getattr(sheet, name)}
    joined = lambda *texts: ", ".join(t.strip() for t in texts if t.strip())  # noqa: E731
    event = f" = {f.event.strip()}" if f.measure_type == "yes_no" and f.event.strip() else ""
    pending = {"measure_col": f.measure_col.strip() + event if f.measure_col.strip() and not sheet.measure_col else "",
               "direction": f.direction if f.direction != "unsaid" and sheet.direction == "unsaid" else "",
               "magnitude": f.magnitude if f.magnitude in ("mean", "median", "variability")
               and sheet.measure_type == "numeric" and sheet.magnitude == "unsaid" else "",
               "reliability": f.reliability if f.reliability != sheet.reliability else "",
               "reference": f.reference_value if sheet.reference_value is None else "",
               "specs": joined(f.spec_lower, f.spec_upper, f.spec_lower_col, f.spec_upper_col) if sheet.specs is None
               else "",
               "pairs": joined(*f.paired_columns) if not sheet.pairs else "",
               "comparison": joined(f.comparison_col, f.worse_group, f.other_group) if f.comparison_col.strip()
               and not sheet.comparison_col else "",
               "order_col": f.order_col if not sheet.order_col else "",
               "period": f.period if f.period and not sheet.period else "",
               "desired": f.desired_value if sheet.desired is None else "",
               "stream_col": f.stream_col if not sheet.stream_col else "",
               "no_defect": f.no_defect_value if sheet.no_defect is None else "",
               "cause_col": f.cause_col if sheet.cause_text and not sheet.cause_col else ""}
    return out | {name: text.strip() for name, text in pending.items() if text.strip()}


def number_said(text: str, quote: str) -> float | None:
    """File 13, row 13; 14 B.5: the first number of the model's text, only if it is in the person's words quoted for
    it (`written_numbers`)."""
    said = [v for _, _, readings in written_numbers(quote) for v, _ in readings]
    for _, _, readings in written_numbers(text or ""):
        return next((v for v, _ in readings if any(abs(v - s) <= 1e-9 * max(1.0, abs(s)) for s in said)), None)
    return None


def single_value(data: pd.DataFrame, name: str | None) -> float | None:
    """A specification limit read from the file: a numeric column with the same value in every row."""
    values = data[name].dropna().unique() if name in data.columns and kind(data[name]) == "numeric" else []
    return float(values[0]) if len(values) == 1 else None


def checked(f: Filled, language: str, messages: tuple[str, ...], data: pd.DataFrame, columns: list[str],
            log: list[str], causes: dict | None = None) -> Sheet:
    """Python's checks of the sheet (09 §4; file 13, rows 11-13): every field with a form of 06 in its form. `causes`:
    the rows of the possible causes proposed with the questions (06 §3.1, columns the person did not name)."""
    def said(name: str, text: str) -> str:
        words = person_words(text, messages, dropped := [])  # as it is, or the pieces found (file 13, row 11)
        if dropped:
            log.append(f"{name}: pieces not found in the person's messages, dropped: {dropped!r}")
        if text.strip() and not words:
            log.append(f"{name}: words not found in the person's messages, field left empty: {text!r}")
        return words

    def column(name: str, value: str) -> str | None:
        if value and value not in columns:
            log.append(f"{name}: column {value!r} not in the file")
        return value if value in columns else None

    effect, population, target = said("effect", f.effect), said("population", f.population), said("target", f.target)
    cause_text, solution = said("cause", f.cause_text), said("solution", f.solution)
    measure_quote, comparison_quote = said("measure quote", f.measure_quote), said("comparison quote",
                                                                                 f.comparison_quote)
    # PIANO_COLLOQUIO_CONFERME §2: the model proposes the measure when it understands it, also when the person did not
    # name the column; the person confirms it in the box. Python checks only that it is a column of the file.
    measure = column("measure", f.measure_col)
    if f.measure_col and not measure:
        log.append(f"measure {f.measure_col!r} not valid: Define stays open")
    kind_of = f.measure_type if measure else "numeric"
    if kind_of == "count" and not is_count(data[measure]):
        log.append(f"measure type 'count' for {measure!r}: not non-negative whole numbers, numeric")
        kind_of = "numeric"
    event = desired = None
    if measure and f.desired_value.strip():  # the requirement of a measure by categories (PIANO_COLLOQUIO_CONFERME §1)
        desired = value_of(data, measure, f.desired_value)
        if desired is None:
            log.append(f"desired value {f.desired_value!r} is not a value of {measure!r}: not read")
    if kind_of == "yes_no":
        event = value_of(data, measure, f.event)
        values = levels(data[measure], len(data))
        if desired is not None and len(values) == 2:  # the value that counts is the other one, the direction «lower»
            event = next(v for v in values if v != desired)
        if event is None:  # the measure stays: the person chooses the value that counts in the box
            log.append(f"event {f.event!r} is not a value of {measure!r}: value that counts to be chosen")
    pairs = tuple(f.paired_columns) if f.paired_columns and said("pairs quote", f.paired_quote) else None
    if pairs and not (len(pairs) == 2 and len(set(pairs)) == 2 and measure in pairs and kind_of == "numeric"
                      and all(c in columns and kind(data[c]) == "numeric" for c in pairs)):
        log.append(f"pairs {list(pairs)!r} discarded: not two different numeric columns of the file with the measure")
        pairs = None
    measure = pairs[0] if pairs else measure
    comparison = column("comparison", f.comparison_col) if comparison_quote else None
    worse = other = None
    if comparison and comparison in (measure, *(pairs or ())):
        log.append(f"comparison column {comparison!r} is the measure: no comparison")
        comparison = None
    if comparison:  # decision 2: a pair of groups, or the whole column with an optional expected worse group
        worse, other = value_of(data, comparison, f.worse_group), value_of(data, comparison, f.other_group)
        values = levels(data[comparison], len(data))
        if worse is not None and other is None and not f.other_group.strip() and len(values) == 2:
            other = next(v for v in values if v != worse)
        # more than a pair of values, or a pair with no group named: the whole column, no expected worse group needed
        whole = not f.other_group.strip() and (len(values) > 2 or len(values) == 2 and not f.worse_group.strip())
        if whole and worse is None and f.worse_group.strip():
            log.append(f"expected worse group {f.worse_group!r} is not a value of {comparison!r}: none expected")
        if not whole and (worse is None or other is None or worse == other):
            log.append(f"groups {f.worse_group!r}, {f.other_group!r} are not values of {comparison!r}: no comparison")
            comparison = worse = other = None
    order_words = said("order quote", f.order_quote)  # the words it comes from, when the person said it
    order = column("order", f.order_col)
    if order and order in (measure, *(pairs or ())):
        log.append(f"order column {order!r} is the measure: no order")
        order = None
    row_order = bool(f.order_rows) and not order
    # PIANO_PERIODO_DI_RIFERIMENTO: a unit of time of a date order column, for a measure of good and bad units, only
    # with the person's words; otherwise the box's menu starts empty
    period_words = said("period quote", f.period_quote) if f.period else ""
    period = (f.period if f.period and period_words and order and kind(data[order]) == "date"
              and (kind_of == "yes_no" or desired is not None) else None)
    if f.period and period is None:
        log.append(f"period {f.period!r} not read: no words of the person, no date order column or no yes/no measure")
    reliability = f.reliability if f.reliability != "not_verified" and said("reliability quote",
                                                                            f.reliability_quote) else "not_verified"
    if reliability != f.reliability:
        log.append(f"reliability {f.reliability!r} without the person's words: not_verified")
    cause_col = column("cause column", f.cause_col) if cause_text else None
    # PIANO_COLLOQUIO_CONFERME §2: the numbers of the requirement are among those the person wrote, in any of their
    # messages, or columns of the file with one value; whether they suit the measure is said in the box, which keeps
    # «Confirm columns» off until the person corrects them (nothing is emptied in silence)
    written = "\n".join(messages)
    specs, sources, requirement_words = None, (None, None), ""
    if (f.spec_lower + f.spec_upper + f.spec_lower_col + f.spec_upper_col).strip():
        requirement_words = said("specification quote", f.spec_quote)  # shown in the box, never required
        given = ((f.spec_lower, f.spec_lower_col), (f.spec_upper, f.spec_upper_col))
        sides = [(number_said(w, written), None) if w.strip() else (single_value(data, column("spec", n)), n or None)
                 for w, n in given]
        bad = [w or n for (w, n), (v, _) in zip(given, sides) if (w.strip() or n) and v is None]
        (low, low_col), (high, high_col) = sides
        if bad or (low is None and high is None) or (None not in (low, high) and not low < high):
            log.append(f"specification limits {bad or [low, high]!r} discarded: not numbers the person wrote nor "
                       "columns with a value in every row, or lower not below upper")
        else:
            specs, sources = (low, high), (low_col, high_col)
    reference = number_said(f.reference_value, written) if f.reference_value.strip() else None
    if f.reference_value.strip():
        reference_words = said("reference quote", f.reference_quote)  # shown in the box, never required
        requirement_words = "; ".join(dict.fromkeys(w for w in (requirement_words, reference_words) if w))
    if f.reference_value.strip() and reference is None:
        log.append(f"reference_value {f.reference_value!r} discarded: no number the person wrote")
    if reference is not None and specs and reference in specs and f.spec_quote.strip() and (
            quoted_request(f.reference_quote, f.spec_quote) or quoted_request(f.spec_quote, f.reference_quote)):
        log.append(f"reference_value {f.reference_value!r} discarded: its words are the specification limit")
        reference = None
    if reference is not None and kind_of == "yes_no" and ("%" in f.reference_value or reference > 1):
        reference /= 100  # a share written as a percentage
    no_defect = None
    if f.no_defect_value.strip() and said("no defect quote", f.no_defect_quote):
        name = column("no defect column", f.no_defect_col)
        value = value_of(data, name, f.no_defect_value) if name else None
        no_defect = (name, value) if value is not None else None
        if no_defect is None:
            log.append(f"no defect value {f.no_defect_value!r} is not a value of {f.no_defect_col!r}")
    change = said("change", f.change)
    if change and comparison_quote and (quoted_request(change, comparison_quote)
                                        or quoted_request(comparison_quote, change)):
        log.append("change discarded: it is the person's comparison")
        change = ""
    stream = column("stream", f.stream_col)
    if stream and stream in (measure, order, *(pairs or ())):
        log.append(f"stream column {stream!r} is the measure or the order: none")
        stream = None
    roles, reasons = merged_roles(data, columns, f.roles, log)
    dropped = {name: roles[name].role for name in causes or {} if roles[name].role in ("not_used", "subgroup")
               and reasons[name][1] == "model" and not named(name, messages)}  # 06 §3.1: possible causes not named
    measures = (*(pairs or (measure,)),)
    for name, role in roles.items():  # coherence: a single measure and a single order, those of the top of the box
        if role.role in ("measure", "order") and name not in (*measures, order):
            log.append(f"role {role.role!r} of {name!r} is not the measure or the order of the box: not_used")
            roles[name] = Column("not_used")
    if order:
        roles[order] = Column("order")
    if stream:  # the column of the parallel processes is a condition to examine, locked in the table
        roles[stream] = normalized(data, stream, "cause", roles[stream].modifiable, roles[stream].reading or "")
    for name in measures if measure else ():
        roles[name] = Column("measure")
    if comparison:
        roles[comparison] = replace(roles[comparison], role="cause")
    for name, role in dropped.items():  # they stay possible causes, unless Python fixed the column's role above
        if name not in (order, comparison, *(measures if measure else ())):
            log.append(f"role of {name!r}: 'cause' of the questions kept over the model's {role!r} after the answer: "
                       "the person did not name the column")
            roles[name] = normalized(data, name, "cause", causes[name]["modifiable"], causes[name]["reading"] or "")
    direction = f.direction if f.direction != "unsaid" and said("direction quote", f.direction_quote) else "unsaid"
    if direction != f.direction:
        log.append(f"direction {f.direction!r} without the person's words: unsaid")
    if desired is not None and kind_of == "yes_no":
        direction = "lower"  # the value that counts is not the desired one: fewer is better
    asked = f.magnitude in ("mean", "median", "variability") and said("magnitude quote", f.magnitude_quote)
    if f.magnitude in ("mean", "median", "variability") and not asked:
        log.append(f"magnitude {f.magnitude!r} without the person's words: unsaid")
    return Sheet(language=language, messages=messages, effect=effect, population=population,
                 measure_quote=measure_quote if measure else "", measure_col=measure, measure_type=kind_of,
                 event=event, direction=direction, magnitude="share" if kind_of == "yes_no" else
                 f.magnitude if asked and kind_of == "numeric" else "unsaid",
                 target=target or None, comparison_quote=comparison_quote if comparison else "",
                 comparison_col=comparison, worse_group=worse, other_group=other,
                 columns=roles, order_col=order, reliability=reliability, cause_text=cause_text,
                 cause_col=cause_col, solution=solution,
                 exposure_constant=kind_of == "count" and bool(said("exposure quote", f.exposure_quote)),
                 pairs=pairs, reference_value=reference,
                 expected_side=(f.expected_side or None) if reference is not None else None,
                 specs=specs, spec_columns=sources, no_defect=no_defect,
                 long_pairs=said("long pairs", f.long_pairs), inadequate_part=said("inadequate part",
                                                                                   f.inadequate_part),
                 change=change, stream_col=stream, stream_reason=f.stream_reason.strip() if stream else "",
                 project_question=(f.project_question or "").strip(), row_order=row_order, desired=desired,
                 period=period,
                 words={k: v for k, v in (("measure", measure_quote if measure else ""),
                                          ("requirement", requirement_words),
                                          ("order", order_words if order or row_order else ""),
                                          ("period", period_words if period else "")) if v})


def locked(sheet: Sheet) -> set[str]:
    """06 §3.1: the measure (both columns for pairs) and the column of the person's comparison cannot change role; the
    time order and the parallel processes neither: their one source is the box (PIANO_COLLOQUIO_CONFERME §1)."""
    return {name for name in (sheet.measure_col, sheet.comparison_col, *(sheet.pairs or ()), sheet.order_col,
                              sheet.stream_col) if name}


def confirm_roles(sheet: Sheet, changes: dict[str, Column]) -> Sheet:
    """The person's confirmation (09 §4), a pure function: the changes applied, the final sheet returned. Refused with
    an explicit error: an unknown column, a new role for a locked column, a second measure or order, over 30 causes."""
    unknown = sorted(set(changes) - set(sheet.columns))
    if unknown:
        raise ValueError(f"Unknown columns: {unknown}.")
    for name, column in changes.items():
        if name in locked(sheet) and column.role != sheet.columns[name].role:
            raise ValueError(f"Column {name} is locked: its role stays {sheet.columns[name].role!r}.")
    columns = {**sheet.columns, **changes}
    measures = [n for n, c in columns.items() if c.role == "measure" and n not in (sheet.measure_col,
                                                                                  *(sheet.pairs or ()))]
    if measures:
        raise ValueError(f"The measure is fixed in the interview: {measures} cannot become a measure.")
    orders = [n for n, c in columns.items() if c.role == "order" and n != sheet.order_col]
    if orders:  # PIANO_COLLOQUIO_CONFERME §1: the order comes from the box only, never from the table
        raise ValueError(f"The time order is chosen in the box: {orders} cannot become the order.")
    causes = sum(c.role == "cause" for c in columns.values())
    if causes > MAX_CAUSES:
        raise ValueError(f"{causes} possible causes: at most {MAX_CAUSES}.")
    return replace(sheet, columns=columns)
