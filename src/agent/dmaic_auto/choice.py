"""The choice of the model and the cycle of the Statistical Assessment (file 17, step B; file 16 §5.1): Python builds
the menu of the admitted actions, the model chooses from one to five actions or a decision, Python checks the group
(`menu.review`), runs every calculation through the shared gates and records everything. One page run does at most one
calculation or one choice call, so Stop stays possible between two steps. Decisions of the user at the start of step
B: file 17 §4. File 18: the call carries the tools' `returns`, every result with the operation behind it and the menu
as operations; the instruction has only the paragraph of the current stage; the schema of the answer is built from the
options shown; one invocation with the raw answer kept; Python decides what is admitted and says why per action."""
from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Optional, Union

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, create_model

from src.agent.capability_returns import returns_of
from src.agent.conversation import with_known_language
from src.agent.dmaic_auto import delivery as D
from src.agent.dmaic_auto import menu as M
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.run import (FULL_ENDINGS, PARTIAL_ENDINGS, Choice, Closed, Project, columns_of, identity,
                                      read_outcomes, run_item)
from src.agent.dmaic_auto.sheet import Answer, Sheet
from src.agent.dmaic_auto.worklist import (MAX_GROUPS, PERIOD_PARTS, Builder, Item, build, define_missing, stop_reason,
                                           values_of)
from src.agent.llm_factory import LLMConfigurationError, call_with_retry, extract_message_text

BUDGET = 15  # PROVISIONAL (user decision 1 of step B, file 17 §4): the value will be chosen from the traces of step C
MAX_REFUSALS = 4  # file 16 §5.1 §7: four refused groups in a row end the work with a partial delivery
CHOICE = "choice"  # `due`: a choice call of the model is the next step
NO_CALL = "no call"  # `due`: the next step records an ending or reads the tests, with no calculation and no call
NEXT = M.NEXT  # forward only
NOT_GIVEN, UNSAID = "not given", "not said by the person"
TYPE = {"numeric": "numeric", "yes_no": "yes/no", "count": "number of defects per unit"}
DIRECTION = {"lower": "lower is better", "higher": "higher is better", "toward": "a value to reach", "unsaid": UNSAID}
MAGNITUDE = {"mean": "mean", "median": "median", "share": "share", "variability": "variability", "unsaid": UNSAID}
READINGS = {"numeric": "numeric", "two_groups": "a pair of groups", "categories": "groups"}
RELIABILITY = {"adequate": "adequate", "not_verified": "not verified", "inadequate": "inadequate"}
ANSWER = "Answer"  # the class name of the schema: the records and the tools recognise the choice call by it
FIELDS = ("decision", "actions", "reason")  # the fields of an answer
TEXTS = ("question", "motive")  # the texts of an action, besides its name and parameters
# File 18, point 8: the form of the schema for each adapter (`_llm_type`). Checked offline by binding the schema with
# the installed adapters and reading the request each one would send (langchain-openai 1.6.3, also for Ollama Cloud;
# langchain-mistralai 1.1.6; langchain-google-genai 4.4.0; langchain-ollama 1.1.0): every one sends the object of each
# action family (anyOf, with the enum of the action and of its values); langchain-ollama drops `maxItems` and the top
# `additionalProperties` in both forms, and Python checks the count anyway. An unknown adapter gets the simple form;
# the precise menu always reaches the model in the JSON of the call.
FORMS = {"openai-chat": "precise", "mistralai-chat": "precise", "chat-google-generative-ai": "precise",
         "chat-ollama": "precise"}


@dataclass
class Step:
    kind: str  # "item", "choice", "read", "end"
    closed: Closed | None = None
    added: dict = field(default_factory=dict)  # columns added to the data in this step -> (text key, slots)


def start(sheet: Sheet, data: pd.DataFrame, name: str = "dataset", budget: int = BUDGET) -> Project:
    """A project in Define on a copy of the data with the columns of the confirmation (none missing when the page
    already added them); past Define, whether the measure stops the work (06 §4.1), for the delivery."""
    worklist = build(sheet, data)
    missing = {c: v for c, v in worklist.added.items() if c not in data.columns}
    project = Project(sheet, worklist, data=data.assign(**missing) if missing else data.copy(), name=name,
                      stage="define", budget=budget)
    if not worklist.define_missing:
        project.stop = stop_reason(sheet, project.data)
    return project


# --- what the model receives (file 16 §3; file 17, step B; file 18, part 1) -------------------------------------------

def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _asked(s: Sheet) -> dict | str:
    if s.pairs:
        return {"before column": s.pairs[0], "after column": s.pairs[1]}
    if s.reference_value is not None:  # a reference of a share also as a percentage (file 18, point 13)
        return {"reference value": s.reference_value, "expected side": s.expected_side or UNSAID,
                **({"reference value as a percentage": D.num(100 * float(s.reference_value))}
                   if s.measure_type == "yes_no" else {})}
    if s.comparison_col:
        return {"column": s.comparison_col, "group expected worse": "none" if s.worse_group is None else s.worse_group,
                "other group": "all the groups" if s.other_group is None else s.other_group}
    return "none asked"


def sheet_view(sheet: Sheet, data: pd.DataFrame, stage: str = "define") -> dict:
    """The confirmed sheet, the person's words as they are and what the person did not say said as such, so that it is
    never taken as an answer (file 16 §3; corrections 1-2 of file 15). Never values of the rows; of a yes/no measure
    the value that counts and its other value (file 18, point 13), as the names of groups. In Measure the possible
    causes and the defect types by name only: they are examined in Analyze."""
    s = sheet
    readings = Builder(s, data).readings if not define_missing(s, data) else {}
    if stage == "measure":
        return _names_only(_sheet(s, data, {}, none=(None, None)))
    return _sheet(s, data, readings, s.no_defect or (None, None))


def _names_only(view: dict) -> dict:
    return {**view, "possible causes": [c["column"] for c in view["possible causes"]],
            "defect type columns": [c["column"] for c in view["defect type columns"]]}


def _sheet(s: Sheet, data: pd.DataFrame, readings: dict, none: tuple) -> dict:
    others = ([v for v in values_of(data, s.measure_col) if v != s.event]
              if s.measure_type == "yes_no" and s.measure_col in data.columns else [])
    view = {"effect": s.effect or NOT_GIVEN, "process, units and period": s.population or NOT_GIVEN,
            "measure": {"column": s.measure_col or NOT_GIVEN, "type": TYPE[s.measure_type],
                        **({"value that counts": _plain(s.event), "other values": others}
                           if s.measure_type == "yes_no" else {})},
            "direction": DIRECTION[s.direction], "magnitude": MAGNITUDE[s.magnitude],
            "target": s.target or "not given: to be agreed", "comparison asked": _asked(s),
            "possible causes": [{"column": c, **({"reading": READINGS[readings[c]]} if c in readings else {}),
                                 "can be changed": s.columns[c].modifiable} for c in s.role_columns("cause")],
            "time order column": s.order_col or "not confirmed", "subgroup columns": s.role_columns("subgroup"),
            "defect type columns": [{"column": c, **({"value meaning no defect": none[1]} if none[0] == c else {})}
                                    for c in s.role_columns("defect_type")],
            "column of the processes running side by side": s.stream_col or "none",
            "specification limits": ({"lower": "none" if s.specs[0] is None else s.specs[0],
                                      "upper": "none" if s.specs[1] is None else s.specs[1],
                                      "confirmed from": ("the columns " + ", ".join(c for c in s.spec_columns if c))
                                      if any(s.spec_columns) else "the person's words"}
                                     if s.specs else "none confirmed"),
            "reliability of the measure": RELIABILITY[s.reliability]}
    if s.cause_text:
        view["explanation"] = {"words": s.cause_text, "said by": "the person",
                               "column recording it": s.cause_col or "no column records it"}
    for key, words in (("solution proposed", s.solution), ("change during the period", s.change),
                       ("measure inadequate for a part", s.inadequate_part),
                       ("before and after on different rows", s.long_pairs)):
        if words:
            view[key] = words
    return view


def _outcome(project: Project, key: str) -> dict:
    """What happened to an item an action chose: done, closed by a rule of 06, stopped by the checks of the gates (with
    their message), or not run yet (file 20 §4)."""
    found = next((c for c in project.closed if c.item.key == key), None)
    if found is None:
        held = any(i.key == key for i, _ in project.held)
        return {"result": key, "outcome": "runs only under its condition" if held else "not run"}
    if found.done:
        return {"result": key, "outcome": "done"}
    if found.item.not_possible:
        return {"result": key, "outcome": "closed without a calculation",
                "why": T.NOT_POSSIBLE.get(found.item.not_possible, found.item.not_possible)}
    return {"result": key, "outcome": "stopped by the checks", "why": found.reason}


def register(project: Project) -> list[dict]:
    """The previous choices (file 20 §3): stage, decision, the actions with their parameters, your question and motive
    and what became of each of their items; the reason of a decision; why a choice was refused. The model's texts are
    marked as its own («your …») and an emptied one says so: they are never the person's words nor evidence."""
    out = []
    for k, c in enumerate(project.choices, 1):
        row: dict = {"choice": k, "stage": c.stage, "decision": c.decision}
        if c.decision == "run" or c.actions:
            row["actions"] = [{"action": a["action"], "parameters": a["params"], "your question": a["question"],
                               "your motive": a["motive"],
                               **({"items": [_outcome(project, i) for i in a.get("items", [])]}
                                  if c.refused is None else {})} for a in c.actions]
        if c.decision not in (None, "run") or c.reason:
            row["your reason"] = c.reason
        if c.emptied:
            row["your texts emptied by the checks"] = list(c.emptied)
        if c.refused:
            row |= {"refused because": T.REFUSED[c.refused], "nothing ran": True}
        out.append(row)
    return out


def passed(project: Project) -> dict | None:
    """File 20 §3: the reason of the accepted «advance» that opened the current stage, as it passed the checks, with
    the stage it came from and the number of its choice; an emptied reason stays empty and says so."""
    found = next(((k, c) for k, c in reversed(list(enumerate(project.choices, 1))) if c.decision == "advance"
                  and c.refused is None and NEXT.get(c.stage) == project.stage), None)
    if found is None:
        return None
    k, c = found
    return {"from stage": D.STAGE[c.stage], "choice": k, "your reason": c.reason, "what it is": T.MENU_TEXT["passed"],
            **({"emptied by the checks": True} if "reason" in c.emptied else {})}


def comparison_status(project: Project) -> dict:
    """The comparison the person asked for (file 18, point 5): not asked, to be done with «comparison» in Analyze,
    done with the key of its result, closed without a calculation with its reason, or not possible because the measure
    stops the work. A comparison the model thinks of is never this one (file 20 §3)."""
    s = project.sheet
    if not D.asked_comparison(s):
        return {"status": T.MENU_TEXT["comparison.not_asked"]}
    if project.stop:
        return {"status": T.MENU_TEXT["comparison.stopped"]}
    found = next((c for c in project.closed if c.item.kind == "comparison"), None)
    if found is None:
        return {"status": T.MENU_TEXT["comparison.open"]}
    if found.done:
        return {"status": T.MENU_TEXT["comparison.done"], "result": found.item.key}
    return {"status": T.MENU_TEXT["comparison.closed"], "result": found.item.key,
            "reason": T.NOT_POSSIBLE.get(found.item.not_possible) or found.reason}


def original(project: Project) -> list[str]:
    """The columns of the person's file (the sheet's), apart from those the application added."""
    return [c for c in project.data.columns if c in project.sheet.columns]


def _profile(project: Project, row: dict) -> dict:
    """File 20 §2: the missing values of the profile attributed to the table actually profiled: the person's columns
    apart from those the application added (empty by construction where they do not apply)."""
    own = set(original(project))
    missing = row.get("columns with missing values", [])
    return {**row, "table profiled": T.MENU_TEXT["profiled"],
            "columns with missing values": [m for m in missing if m["column"] in own],
            "columns added by the application with missing values": [m for m in missing if m["column"] not in own]}


def results(project: Project) -> list[dict]:
    """Every closed action, the latest included (file 20 §2), with the fields of `delivery.facts`, the choice that
    asked for it, the operation behind it (`menu.operation`, the same description as the options), the actual reason
    of a refusal of the gates (a refused chart too, when the next one ran), the warnings of the tool. Never rows of the
    file."""
    out = []
    for c in project.closed:
        row = D.facts(project, c)
        if c.item.kind == "profile":
            row = _profile(project, row)
        row["chosen in choice"] = c.chosen_in + 1 if c.chosen_in is not None else "run by the application"
        row["operation"] = M.operation(project, c.item)
        if not c.done and not c.item.not_possible:
            row["stopped by the checks"] = c.reason
        warnings = [str(w) for w in ((c.result or {}).get("warnings") or [])][:5]
        if warnings:
            row["warnings"] = warnings
        out.append(row)
    return out


def returns(project: Project, entries: list[M.Entry]) -> dict:
    """`returns_of` once for every registered tool of the options shown and of the results (file 18, point 1)."""
    found = M.tools(project, entries)
    for c in project.closed:
        if c.item.kind == "diagnostics":
            found += [x.item.tool for x in project.closed if x.item.key == c.item.part and x.item.tool]
        elif c.item.tool and not c.item.not_possible:
            found.append(c.item.tool)
    return {tool: returns_of(tool) for tool in dict.fromkeys(found)}


# --- the person's context for the stage (file 20 §1) ------------------------------------------------------------------

STAGE_TOPICS = {  # file 20 §1, the table: the topics of the answers each stage shows
    "define": ("effect", "population", "period", "measure", "target", "magnitude", "direction", "event", "reference",
               "comparison"),
    "measure": ("measure", "event", "exposure", "reliability", "specification_limits", "order", "subgroups",
                "parallel_streams", "pairs", "change"),
    "analyze": ("comparison", "explanation", "possible_causes", "change", "solution")}


def _used(project: Project, entries: list[M.Entry]) -> set[str]:
    """The columns the options shown and the results read (the profile aside: it reads every column)."""
    items = [*M.items_shown(project, entries), *(c.item for c in project.closed if c.item.kind != "profile")]
    return {c for i in items for c in columns_of(i.args, project.data)}


def _conditional(s: Sheet) -> dict[str, list]:
    """Analyze: the topics shown when an option or a result uses their columns (file 20 §1)."""
    measures = [c for c in (s.measure_col, *(s.pairs or ())) if c]
    return {"order": [s.order_col], "parallel_streams": [s.stream_col], "pairs": list(s.pairs or ()),
            "exposure": measures if s.measure_type == "count" else [], "reliability": measures,
            "subgroups": s.role_columns("subgroup"), "defect_types": s.role_columns("defect_type"),
            "specification_limits": [c for c in s.spec_columns if c]}


def _box(a: Answer) -> dict:
    """An answer as the model reads it: the box, its question, the answer as written, how it stands and its topics;
    the note (box 0) without a question."""
    head = {"box": a.box, "question": a.question} if a.box else {"note": True}
    return {**head, "answer": a.answer, "status": T.STATUS_TEXT[a.status if a.answer else "empty"],
            **({"about": list(a.topics)} if a.topics else {})}


def person_context(project: Project, entries: list[M.Entry]) -> tuple[dict, set[str]]:
    """File 20 §1: the person's answers that concern this stage, each once with its question (a topic of the stage, or,
    in Analyze, a topic or a column an option or a result uses); the further context, shown at every stage (answers
    with no valid link or only «other», empty boxes, a note with no topic); the changes made in the box, the confirmed
    value being the current one; and the columns those answers name. Without the interview kept (a state before file
    20) nothing: the call gives the first message and the sheet, and no pair is guessed."""
    ctx = project.sheet.context
    if ctx is None:
        return {}, set()
    used = _used(project, entries)
    topics = set(STAGE_TOPICS[project.stage])
    if project.stage == "analyze":
        topics |= {t for t, cols in _conditional(project.sheet).items() if set(cols) & used}
    note = [Answer(0, "", ctx.note, ctx.note_topics, ctx.note_columns, "gives_information")] if ctx.note else []
    shown, further, named = [], [], set()
    for a in [*ctx.answers, *note]:
        own = set(a.topics) - {"other"}
        if a.answer and (own & topics or (project.stage == "analyze" and set(a.columns) & used)):
            shown.append(_box(a))
            named |= set(a.columns)
        elif not a.answer or not own:
            further.append(_box(a))
            named |= set(a.columns)
    out = {"person's answers for this stage": shown, "further context from the person": further}
    if ctx.corrections:
        out["changes the person made in the box"] = [{"item": f, "at the interview": a or "none", "confirmed": b or "none"}
                                                     for f, a, b in ctx.corrections]
    return out, named


def _why(project: Project, column: str) -> str | None:
    """Why the application added a column: its chat line (`texts.PAGE`, `PAGE_MENU`), or the calendar part of a date
    added at the confirmation."""
    found = project.worklist.why.get(column)
    if found:
        key, slots = found
        text = T.PAGE.get(key) or T.PAGE_MENU.get(key)
        return text.format(col=column, cols=f"`{column}`", **{k: M._plain(v) for k, v in slots.items()})
    order = project.sheet.order_col
    part = column[len(order) + 1:] if order and column.startswith(f"{order}_") else None
    return T.MENU_TEXT["date_part"].format(part=part, source=order) if part in PERIOD_PARTS else None


def _column_row(project: Project, name: str, uncertain: set[str]) -> dict:
    series, s = project.data[name], project.sheet
    values = series.dropna()
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    row = {"column": name, "type": "date" if pd.api.types.is_datetime64_any_dtype(series) else
           "numeric" if numeric else "text", "rows with a value": int(values.size),
           "distinct values": int(values.nunique())}
    if not numeric and 0 < values.nunique() <= MAX_GROUPS and not pd.api.types.is_datetime64_any_dtype(series):
        row["values"] = [M._plain(v) for v in values_of(project.data, name)]
    if name in s.columns:
        row["role"] = T.ROLE_TEXT[s.columns[name].role]
        if name in uncertain and s.columns[name].role == "not_used":
            row["meaning"] = T.MENU_TEXT["uncertain"]
    else:
        why = _why(project, name)
        row["role"] = T.MENU_TEXT["added"].format(why=why) if why else T.MENU_TEXT["added"].format(why="")
    return row


def columns_view(project: Project, entries: list[M.Entry], named: set[str]) -> dict:
    """File 20 §1: name, type and role of the columns the sheet, the answers shown, the results and the menu name: the
    person's columns apart from those the application added, with why it added them."""
    s = project.sheet
    sheet = {c for c, col in s.columns.items() if col.role not in ("not_used", "identifier")}
    sheet |= {c for c in (s.measure_col, s.comparison_col, s.cause_col, s.order_col, s.stream_col, *(s.pairs or ()),
                          *s.spec_columns, *(s.no_defect or (None,))[:1]) if c}
    wanted = sheet | named | _used(project, entries)
    names = [c for c in project.data.columns if c in wanted]
    own = set(original(project))
    out = {"columns of the person's file": [_column_row(project, c, named) for c in names if c in own],
           "columns added by the application": [_column_row(project, c, named) for c in names if c not in own]}
    if project.stage != "measure":
        return out
    full = (M.baseline_columns(s) | {c for c in (s.stream_col, *s.spec_columns) if c} | set(s.role_columns("subgroup"))
            | named | _used(project, entries))
    brief = [{"column": c, "role": T.ROLE_TEXT[s.columns[c].role]}
             for c in names if c in own and c not in full]
    out["columns of the person's file"] = [r for r in out["columns of the person's file"] if r["column"] in full]
    return out | ({"other columns": {"what they are": T.MENU_TEXT["brief"], "columns": brief}} if brief else {})


def payload(project: Project, found: M.Offer) -> dict:
    """The data of a choice call (file 20 §2), in this order: the first message, the sheet, the state of the comparison
    asked, why the measure stops the work, the person's answers for this stage and the further context, the changes in
    the box and the columns named; the stage and the question passed from the previous stage; every result and the
    keys of those new since the last choice; the register and the options done or covered; the decisions available
    and the menu; the choices left, this one included; the notice of a refused choice; the tools' returns. Never rows
    of the file."""
    read_outcomes(project, final=False)
    s = project.sheet
    context, named = person_context(project, found.entries)
    since = project.choices[-1].received if project.choices else 0
    handed = passed(project)
    return {"first message": s.context.first if s.context else (s.messages[0] if s.messages else ""),
            "sheet": sheet_view(s, project.data, project.stage), "comparison asked": comparison_status(project),
            **({"measure stops the work": D.stop_fields(project)} if project.stop else {}),
            **context, "columns": columns_view(project, found.entries, named),
            "stage": project.stage, **({"question passed from the previous stage": handed} if handed else {}),
            "results": results(project), "new since your last choice": [c.item.key for c in project.closed[since:]],
            "register": register(project), "done or covered": M.history(project),
            "decisions available": list(found.decisions), "menu": M.view(found, project),
            "choices left": project.budget - project.used, **({"notice": project.notice} if project.notice else {}),
            "returns": returns(project, found.entries)}


MODEL_TEXTS = ("question passed from the previous stage", "notice")  # what the model wrote, or what it is told of it


def sources_of(sent: dict) -> dict:
    """File 20 §3: what this call sent, less the model's own texts (its earlier reasons, questions and motives, and the
    notice that repeats its answer): they are never a source of numbers or names."""
    out = {k: v for k, v in sent.items() if k not in MODEL_TEXTS}
    out["register"] = [{k: v for k, v in r.items() if not k.startswith("your")} | (
        {"actions": [{k: v for k, v in a.items() if not k.startswith("your")} for a in r["actions"]]}
        if "actions" in r else {}) for r in sent.get("register", [])]
    return out


# --- the schema of the answer (file 18, part 2; file 20 §4) -----------------------------------------------------------

def _enum(values) -> Any:
    """A choice among the values offered, written as text (the option keeps their type: file 13, row 12)."""
    found = tuple(dict.fromkeys(str(v) for v in values))
    return Annotated[Literal[found], WithJsonSchema({"type": "string", "enum": list(found)})]


def _strict(name: str, **fields) -> type[BaseModel]:
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)


TEXT = Annotated[str, Field(min_length=1)]  # a prose field: text with content when received (file 20 §4)


def _family_model(entry: M.Entry) -> type[BaseModel]:
    """The precise object of a family: its name, only the parameters `menu.PARAMETERS` admits with the values offered,
    question and motive."""
    fields: dict = {"action": (_enum([entry.family]), ...)}
    for name, required in M.PARAMETERS[entry.family].items():
        if name == "columns":
            fields[name] = (list[_enum(entry.candidates)], Field(..., min_length=2))
            continue
        values = [v for o in entry.options for v in ((o.params.get(name) or []) if name in M.LISTS
                                                       else [o.params[name]] if name in o.params else [])]
        kind = list[_enum(values)] if name in M.LISTS else _enum(values)
        size = {"min_length": 2, "max_length": 2} if name == "groups" else {}
        fields[name] = (kind, Field(..., **size)) if required else (Optional[kind], Field(None, **size))
    return _strict(f"Action_{entry.family}", **fields, question=(TEXT, ...), motive=(TEXT, ...))


def _simple_model(entries: list[M.Entry]) -> type[BaseModel]:
    """The simple object: `action` among the families shown, every parameter of those families optional."""
    names = list(dict.fromkeys(p for e in entries for p in M.PARAMETERS[e.family]))
    fields = {p: (Optional[list[str]] if p in M.LISTS else Optional[str], None) for p in names}
    return _strict("Action", action=(_enum([e.family for e in entries]), ...), **fields, question=(TEXT, ...),
                   motive=(TEXT, ...))


def answer_schema(found: M.Offer, form: str = "precise") -> type[BaseModel]:
    """The schema of the answer, built at every call from the offer (file 20 §4): `decision` among the decisions
    offered; `actions` (one to five) when `run` is offered, `reason` when a decision is: each required when it is the
    only branch, both optional when both are offered, so that a valid `run` without a reason and a valid decision
    without actions are read at the first pass. An optional field is absent by default, never «null» in the schema:
    langchain-ollama empties a field written as a choice with «null». The exact contract is checked by Python
    (`_check`)."""
    actions = found.entries
    fields: dict = {"decision": (_enum(found.decisions), ...)}
    if actions:
        one = (Union[tuple(_family_model(e) for e in actions)] if form == "precise" and len(actions) > 1
               else _family_model(actions[0]) if form == "precise" else _simple_model(actions))
        many = Annotated[list[one], Field(min_length=1, max_length=M.MAX_ACTIONS)]
        fields["actions"] = (many, Field(None)) if found.words else (many, ...)
    if found.words:
        fields["reason"] = (TEXT, Field(None)) if actions else (TEXT, ...)
    return _strict(ANSWER, **fields)


def structured_method(model) -> str:
    """The method of `llm_factory.invoke_structured`, repeated here (file 18, point 9): JSON schema for Gemini, a
    function call otherwise."""
    return "json_schema" if getattr(model, "_llm_type", None) == "chat-google-generative-ai" else "function_calling"


def form_of(model) -> str:
    return FORMS.get(getattr(model, "_llm_type", None), "simple")


def _invoke(model, schema: type[BaseModel], messages: list, on_retry=None) -> tuple[str, Any]:
    """One invocation, built as `llm_factory.invoke_structured` builds it (decision 1 of the user, file 18) but with
    `include_raw`, so that the arguments the provider returned outside the schema are kept with the answer read. A
    request refused for frequency or overload is sent again (`call_with_retry`); an answer received never is."""
    if not hasattr(model, "with_structured_output"):
        raise LLMConfigurationError("The configured model does not expose the structured output required.")
    bind = model.with_structured_output
    supports = any(p.name == "method" or p.kind == inspect.Parameter.VAR_KEYWORD
                   for p in inspect.signature(bind).parameters.values())
    kind = structured_method(model)
    runnable = bind(schema, method=kind, include_raw=True) if supports else bind(schema, include_raw=True)
    return kind, call_with_retry(lambda: runnable.invoke(messages), "choice", on_retry)


def arguments(result: Any, kind: str) -> dict | None:
    """The structured arguments of the invocation (file 18, point 9): the answer read when it fits the schema;
    otherwise, with a function call, the call named as the schema in the raw message; with a JSON schema, the JSON of
    the raw content. Free text never counts: with a function call the content is never read."""
    if not isinstance(result, dict):
        return None
    parsed = result.get("parsed")
    if isinstance(parsed, BaseModel):
        return parsed.model_dump(exclude_unset=True)  # the fields as the model gave them (file 20 §4)
    if isinstance(parsed, dict):
        return parsed
    raw = result.get("raw")
    if kind == "function_calling":
        call = next((c for c in getattr(raw, "tool_calls", None) or [] if c.get("name") == ANSWER), None)
        return call["args"] if call is not None and isinstance(call.get("args"), dict) else None
    try:
        found = json.loads(extract_message_text(raw))
    except (ValueError, TypeError):
        return None
    return found if isinstance(found, dict) else None


# --- the answer checked by Python (file 18, part 3) -------------------------------------------------------------------

def _file_value(data: pd.DataFrame, name: str) -> bool:
    """A value of a column of the table, as text or as the same number."""
    for column in data.columns:
        values = data[column].dropna()
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            try:
                if (values == float(name)).any():
                    return True
            except ValueError:
                continue
        elif (values.astype(str) == name).any():
            return True
    return False


def _checked(project: Project, choice: Choice, text: Any, sent: dict, what: str) -> str:
    """File 13, rows 14 and 23 (decision 3 of file 17 §4; file 18, point 13; file 20 §3): numbers from what this call
    sent less the model's own texts (`sources_of`), names between backticks among the columns of the file and the
    values of the file this call sent (never keys or names of fields); a text that fails is emptied and recorded as
    emptied, the choice stays valid."""
    text = (text if isinstance(text, str) else "").strip()
    strings = set(D._strings(sent))
    names = set(map(str, project.data.columns)) | {n.strip() for n in re.findall(r"`([^`]+)`", text)
                                                    if n.strip() in strings and _file_value(project.data, n.strip())}
    why = ("a number has no known source" if not D.answer_numbers_ok(text, [sent]) else
           "a name between backticks is not a column nor a value of the file sent" if not D.names_ok(text, names)
           else None)
    if why:
        project.log.append(f"choice {len(project.choices)}: {what} emptied: {why}: {text!r}")
        choice.emptied.append(what)
        return ""
    return text


def _given(value: Any) -> bool:
    """A field given: not absent, not null, not an empty text (an empty list is given: file 20 §4)."""
    return value is not None and value != ""


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _form(args: dict) -> dict | None:
    """The form of an answer (file 18, point 10): its fields, a decision as text, actions as a list of objects with a
    name, texts as text. None when the form is admitted."""
    extra = [k for k in args if k not in FIELDS]
    actions = args.get("actions")
    if extra:
        return {"problem": "form", "fields not admitted": extra}
    if not isinstance(args.get("decision"), str) or not isinstance(args.get("reason", ""), (str, type(None))):
        return {"problem": "form", "fields": ["decision", "reason"]}
    if actions is not None and not isinstance(actions, list):
        return {"problem": "form", "fields": ["actions"]}
    for k, a in enumerate(actions or [], 1):
        if not isinstance(a, dict) or not isinstance(a.get("action"), str) or any(
                not isinstance(a.get(t, ""), (str, type(None))) for t in TEXTS):
            return {"problem": "form", "position": k}
    return None


def _check(project: Project, found: M.Offer, args: dict) -> M.Review:
    """Python's check of an answer (file 20 §4), in order: the form of its fields; the decision against the offer (a
    `run` when no calculation is offered, a decision held back while the person's comparison can be done, a decision
    of another stage); the form of the branch (`run`: exactly `decision` and one to five `actions`, each with its
    question and motive; a decision: exactly `decision` and a `reason`, no `actions` even empty); then parameters,
    types, combinations, ambiguity and duplicates of the whole group (`menu.review`). One problem refuses the group."""
    wrong = _form(args)
    if wrong is not None:
        return M.Review([], [wrong], [])
    decision, actions = args["decision"], args.get("actions")
    if decision not in found.decisions:
        if decision == "run":
            return M.Review([], [{"problem": "no_run"}], [])
        if decision in found.withheld:
            return M.Review([], [{"problem": found.withheld[decision], "decision": decision}], [])
        return M.Review([], [{"problem": "not_in_menu", "decision": decision,
                              "decisions available": list(found.decisions)}], [])
    if decision != "run":
        if actions is not None:
            return M.Review([], [{"problem": "decision", "decision": decision, "actions given": len(actions)}], [])
        if not _text(args.get("reason")):
            return M.Review([], [{"problem": "reason", "decision": decision}], [])
        return M.Review([M.Chosen(decision, {})], [], [])
    if _given(args.get("reason")):
        return M.Review([], [{"problem": "reason_with_run"}], [M.given_params(a) for a in actions or []])
    if not actions or len(actions) > M.MAX_ACTIONS:
        return M.Review([], [{"problem": "count", "actions given": len(actions or [])}],
                        [M.given_params(a) for a in actions or []])
    found_ = M.review(project, actions)
    texts = [{"position": k, "action": a["action"], "problem": "texts",
              "missing": [t for t in TEXTS if not _text(a.get(t))]}
             for k, a in enumerate(actions, 1) if not all(_text(a.get(t)) for t in TEXTS)]
    problems = sorted([*texts, *found_.problems], key=lambda p: p.get("position", 0))
    return M.Review([] if problems else found_.chosen, problems, found_.params)


def notice(project: Project, problems: list[dict], actions: list, found: M.Offer) -> dict:
    """What the model reads at the next ordinary choice (file 20 §4): that nothing of the group ran, the concrete
    problem with its position and parameter when they apply, the actions of the group that were valid, and the
    choices really available in the round that receives the notice (`found`), even when it has become the last."""
    general = [p for p in problems if "position" not in p]
    if general and general[0]["problem"] == "no_run":
        hints = [T.PROBLEM[f"no_run.{d}"].format(next=D.STAGE.get(NEXT.get(found.stage), "")) for d in found.words]
        out: dict = {"nothing ran": T.PROBLEM["no_run"].format(stage=D.STAGE[found.stage],
                                                               options=", or choose ".join(hints))}
    else:
        out = {"nothing ran": T.PROBLEM["nothing ran"]}
        if general:
            p = general[0]
            out["problem"] = {"problem": T.PROBLEM[p["problem"]], **{k: v for k, v in p.items() if k != "problem"}}
    wrong = [p for p in problems if "position" in p]
    if wrong:
        out["actions refused"] = [{"position": p["position"], "action": p.get("action"), "problem":
                                   T.PROBLEM[p["problem"]], **{k: v for k, v in p.items()
                                                               if k not in ("position", "action", "problem")}}
                                  for p in wrong]
        bad = {p["position"] for p in wrong}
        valid = [{"position": k, "action": a.get("action")} for k, a in enumerate(actions, 1)
                 if k not in bad and isinstance(a, dict)]
        if valid:
            out["actions that were valid"] = valid
    out["choices available now"] = {"decisions": list(found.decisions),
                                    **({"actions": [e.family for e in found.entries]} if found.entries else {})}
    return json.loads(json.dumps(out, ensure_ascii=False, default=str))


def _refuse(project: Project, choice: Choice, problems: list[dict], actions: list) -> None:
    """A refused group: nothing runs; the notice is computed for the round that receives it, the state being the same
    (`menu.offer` of the next choice)."""
    choice.refused = problems[0]["problem"]
    choice.notice = notice(project, problems, actions, M.offer(project, project.budget - project.used == 1))
    project.notice = choice.notice
    project.refusals += 1
    if project.refusals >= MAX_REFUSALS:
        project.ending = "refusals"


def failure(error: Exception) -> str:
    """A failed invocation as the register keeps it: its class, the HTTP status and the start of the provider's answer
    when the error carries them (the request, with its key, is never written), so that a stop of the provider can be
    told apart from a refused format or a limit of the account."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None) or getattr(error, "status_code", None)
    try:
        body = response.text if response is not None else ""
    except Exception:  # a streamed answer not read: no text
        body = ""
    body = " ".join(str(body or "").split())[:500] or " ".join(str(error).split())[:500]
    return type(error).__name__ + (f" {status}" if status else "") + (f": {body}" if body else "")


def _choose(project: Project, model, language: str | None) -> Step:
    """One choice call (file 16 §5.1 §§2, 5, 7; decisions 2, 3 and 5 of file 17 §4; files 18 and 20): one invocation,
    no second attempt; the offer of the round builds the menu, the schema and the check; the arguments read are
    checked by Python for every provider. An accepted «advance» changes only the stage."""
    found = M.offer(project, last=project.budget - project.used == 1)
    data = payload(project, found)
    sent = json.dumps(data, ensure_ascii=False, default=str)
    messages = with_known_language([SystemMessage(content=T.choice_instruction(project.stage)),
                                    HumanMessage(content=sent)], language, None)  # file 13, rows 1-2
    project.used += 1
    choice = Choice(project.stage, received=len(project.closed), decision=None)
    project.choices.append(choice)
    try:
        retried = lambda status, wait, attempt: project.log.append(  # noqa: E731
            f"choice {len(project.choices)}: provider refused the request ({status}), attempt {attempt} after "
            f"{wait:g} s")
        kind, result = _invoke(model, answer_schema(found, form_of(model)), messages, retried)
    except Exception as error:  # file 16 §5.1 §5: binding or invocation failed, no second attempt, a partial delivery
        project.log.append(f"choice not available: {failure(error)}")
        choice.refused, project.ending = "unavailable", "unavailable"
        return Step(CHOICE)
    if isinstance(result, dict) and result.get("parsed") is None:  # file 20 §5: an error of the parser, recorded
        error = result.get("parsing_error")
        choice.parser_error = f"{type(error).__name__}: {str(error)[:300]}" if error is not None else "not read"
    args = arguments(result, kind)
    choice.arguments = args
    if args is None:  # no structured arguments: free text never authorises a calculation
        project.log.append("choice unreadable: no structured arguments in the answer")
        choice.refused, project.ending = "unreadable", "unavailable"
        return Step(CHOICE)
    sources, out = sources_of(json.loads(sent)), Step(CHOICE)
    review = _check(project, found, args)
    decision = args.get("decision")
    choice.decision = decision if isinstance(decision, str) else None
    actions = args.get("actions") if isinstance(args.get("actions"), list) else []
    if decision == "run":
        choice.actions = [{"action": a.get("action") if isinstance(a, dict) else None, "params": p,
                           "question": _checked(project, choice, a.get("question"), sources, f"question {k}"),
                           "motive": _checked(project, choice, a.get("motive"), sources, f"motive {k}")}
                          for k, (a, p) in enumerate(zip(actions, review.params or [M.given_params(a) if isinstance(
                              a, dict) else {} for a in actions]), 1) if isinstance(a, dict)]
    if _given(args.get("reason")):
        choice.reason = _checked(project, choice, args.get("reason"), sources, "reason")
    if review.problems:
        _refuse(project, choice, review.problems, actions)
        return out
    project.refusals, project.notice = 0, None
    if decision in ("close", "deliver"):
        project.ending = {"close": "closed", "deliver": "delivered"}[decision]
    elif decision == "advance":
        project.stage = NEXT[project.stage]
    for record, c in zip(choice.actions, review.chosen if decision == "run" else ()):
        record["items"] = [i.key for i in c.items]
        for column, values in c.added.items():
            if column not in project.data.columns:
                project.data = project.data.assign(**{column: values})
                project.worklist.why[column] = out.added[column] = c.why[column]
        leading = M.leading(c.items)
        project.pending += [(i, len(project.choices) - 1) for i in leading]
        project.held += [(i, len(project.choices) - 1) for i in c.items if i not in leading]
    return out


# --- the cycle -------------------------------------------------------------------------------------------------------

def _run(project: Project, item: Item, chosen_in: int | None, evidence, artifacts) -> Closed:
    """An item through the shared gates (or the reading of a result), closed into the register; a refused chart is
    followed by its second way (06 §4.2), not by a new attempt."""
    closed = (M.read(project, item) if item.kind == "diagnostics"
              else run_item(item, project.data, project.name, evidence, artifacts))
    closed.chosen_in = chosen_in
    M.close(project, closed)
    if not closed.done:
        second = [h for h in project.held if h[0].when_refused == item.key]
        project.held = [h for h in project.held if h not in second]
        project.pending[:0] = [(i, chosen_in) for i, _ in second]
    return closed


def _final(project: Project) -> Step:
    """The final reading (decision 10 of file 17 §4; 06 §5.1): the tests at the threshold of the tests run, then the
    charts of the supported tests, outside the budget; a chart already made on the same data is not made again."""
    read_outcomes(project, final=True)
    supported, seen = {o.item.key for o in project.outcomes if o.outcome == "supported"}, set(project.ids)
    for item, _ in project.held:
        key = identity(item, project.data, project.name)
        if item.when_supported in supported and key not in seen:
            seen.add(key)
            project.pending.append((item, None))
    project.read = True
    return Step("read")


def _profiled(project: Project) -> bool:
    return any(c.item.kind == "profile" for c in project.closed)


def step(project: Project, model, evidence, artifacts, language: str | None) -> Step:
    """One page run: at most one calculation or one choice call (file 17, step B)."""
    if project.ending is None and project.worklist.define_missing:  # decision 6: no call, no calculation
        project.ending, project.read = "define", True
        return Step("end")
    if project.ending in PARTIAL_ENDINGS:  # decision 4: read at the threshold of the tests run; pending not done
        if project.read:
            return Step("end")
        read_outcomes(project, final=True)
        project.read = True
        return Step("read")
    if project.pending:
        item, chosen_in = project.pending.pop(0)
        return Step("item", _run(project, item, chosen_in, evidence, artifacts))
    if not project.worklist.define_missing and not _profiled(project):  # file 16 §5.1 §7: before the first choice
        item = Builder(project.sheet, project.data).profile()[0]
        return Step("item", _run(project, item, None, evidence, artifacts))
    if project.ending is None and project.used >= project.budget:  # decision 3: a technical stop, read in this step
        project.ending = "technical"
    if project.ending in FULL_ENDINGS:
        return Step("end") if project.read else _final(project)
    return _choose(project, model, language)


def due(project: Project) -> Item | str | None:
    """What the next `step` does: the next item, `CHOICE`, `NO_CALL` (an ending recorded or the tests read), or None
    when the work is over. For the page's progress line and Stop button."""
    if project.ending is None and project.worklist.define_missing:
        return NO_CALL
    if project.ending in PARTIAL_ENDINGS:
        return None if project.read else NO_CALL
    if project.pending:
        return project.pending[0][0]
    if not project.worklist.define_missing and not _profiled(project):
        return Builder(project.sheet, project.data).profile()[0]
    if project.ending in FULL_ENDINGS or project.used >= project.budget:
        return None if project.read else NO_CALL
    return CHOICE


def counts(project: Project) -> dict:
    """The register's counts (file 16 §5.1 §5; file 20 §5): choice calls; answers the parser did not read; groups
    refused by Python; actions chosen, accepted, refused, executed, closed without a calculation or refused by the
    gates (also apart: closed by a rule, stopped by the gates), not executed; Python calculations, the final charts
    included."""
    accepted = sum(len(c.actions) for c in project.choices if c.refused is None)
    refused = sum(len(c.actions) for c in project.choices if c.refused is not None)
    chosen = [c for c in project.closed if c.chosen_in is not None]
    return {"choice calls": len(project.choices),
            "answers not read by the parser": sum(c.parser_error is not None for c in project.choices),
            "groups refused by the application": sum(c.refused not in (None, "unreadable", "unavailable")
                                                     for c in project.choices),
            "actions chosen": accepted + refused,
            "actions in groups accepted": accepted, "actions in groups refused": refused,
            "actions executed": sum(c.done for c in chosen),
            "actions closed without a calculation or refused by the gates": sum(not c.done for c in chosen),
            "actions closed by a rule without a calculation": sum(not c.done and bool(c.item.not_possible)
                                                                  for c in chosen),
            "actions stopped by the gates": sum(not c.done and not c.item.not_possible for c in chosen),
            "actions not executed": len(project.pending) if project.ending in PARTIAL_ENDINGS else 0,
            "Python calculations": sum(bool(c.item.tool) and not c.item.not_possible for c in project.closed)}
