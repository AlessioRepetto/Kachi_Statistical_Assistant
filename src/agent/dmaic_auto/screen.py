"""What the page shows of the autonomous DMAIC project before the work (10 §3; 06 §3.1): the fixed texts in the
person's language (one translation per language, then the session's cache, file 13 row 6), «What I
understood» with its closed choices, the table of the roles and its checks. No Streamlit."""
from __future__ import annotations

import re
from dataclasses import replace

from src.agent.app_texts import localized, translate_all
from src.agent.conversation import ConversationSession
from src.agent.counted_label import levels
from src.agent.dmaic_auto import interview as I
from src.agent.dmaic_auto.delivery import limits_text
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.sheet import RELIABILITY, SIDES, WRITTEN, Answer, Context, Sheet, named
from src.agent.dmaic_auto.worklist import MAX_GROUPS, define_missing, is_count, stop_reason

KEY = "dmaic_auto"
NO_READING = "—"  # a cell without reading: Streamlit would show an empty select as the English «None»
BARE = re.compile(r"(?<![`«{])\{(\w+)\}(?![`»}])")  # a placeholder outside backticks and «»
KEPT = {f"keep_{name}": name for name in T.KEEP}  # the box's «keep / remove» choices, per field of the sheet
WRITE = {f"write_{name}": name for name in T.WRITE}  # the box's text fields, per item
WRITES = {"vague_effect": "effect", "missing_population": "population"}  # the reason of the stop each field changes
NUMBERS = ("reference", "spec_lower", "spec_upper")  # written as numbers, read by Python (correction 2 of file 15)
PAIRS = ("pair_before", "pair_after")  # the box's menus of the pairs not read: not fields of the sheet
MEASURE_FIELDS = ("event", "measure_type", "exposure_constant", "expected_side", "write_target",
                  *(f"write_{n}" for n in NUMBERS))


def conversation(state) -> ConversationSession:
    if not isinstance(state.get("agent_conversation"), ConversationSession):
        state["agent_conversation"] = ConversationSession()
    return state["agent_conversation"]


def page_texts() -> list[str]:
    """The fixed texts of the page, translated together (file 13, row 6); with the chat lines of the columns an action
    of the cycle adds (`texts.PAGE_MENU`, file 17 step B)."""
    return [*T.PAGE.values(), *T.ROLE_LABEL.values(), *T.READING_LABEL.values(), *T.TYPE_LABEL.values(),
            *T.HEADER.values(), *T.CHOICE.values(), *T.OPTION.values(), *T.ROLE_REASON.values(), T.LINES["target"],
            T.LINES["target.none"], *T.KEEP.values(), *T.WRITE.values(), *T.NOT_READ.values(),
            *(T.WHAT[f"spec_{k}"] for k in ("lower", "upper", "from")),  # the box's limits (06 §3.1)
            *T.PAGE_MENU.values()]


def _wrapped(text: str) -> str:
    return BARE.sub(r"`{\1}`", text)


def translate_fixed(state, model, columns: list[str]) -> None:
    session = conversation(state)
    if model is not None and session.known_language:
        translate_all(model, session.app_texts, session.known_language, [_wrapped(t) for t in page_texts()], columns,
                      protect=True)


def say(state, template: str, **values) -> str:
    """A fixed text in the person's language from the kept translations (never a call), then filled in."""
    session, wrapped = conversation(state), _wrapped(template)
    found = localized(None, session.app_texts, session.known_language, wrapped, [], [], [], protect=True)
    if found != wrapped:
        for name in BARE.findall(template):
            found = found.replace(f"`{{{name}}}`", f"{{{name}}}")
        try:
            return found.format(**values)
        except (KeyError, IndexError, ValueError):
            pass
    return template.format(**values)


def form(state) -> list[tuple[str, str]]:
    """14 B.2: the boxes of the form, a key and a label each: every question numbered as in the chat, then the free
    note, whose label is a fixed text in the person's language."""
    questions = state[KEY]["opening"].questions
    return [*((f"answer_{k}", f"{k}. {q}") for k, q in enumerate(questions, 1)), ("note", say(state, T.PAGE["note"]))]


def form_locations(state) -> dict[str, str]:
    """Place linked clarifications at the associated control. An exact column name can place a question before a reply."""
    project = state[KEY]
    choices, roles = project["draft"]["choices"], project["draft"]["roles"]
    context = project["sheet"].context
    topics = {"measure": "measure_col", "event": "event", "exposure": "exposure_constant",
              "specification_limits": "specs", "reference": "reference", "comparison": "comparison",
              "order": "role_table", "subgroups": "role_table", "parallel_streams": "stream_col",
              "possible_causes": "role_table", "target": "target"}
    locations = {}
    for index, question in enumerate(project["opening"].questions):
        answer = context.answers[index] if context and index < len(context.answers) else None
        candidates = set(topics[topic] for topic in (answer.topics if answer else ()) if topic in topics)
        if not candidates:
            columns = list(answer.columns) if answer and answer.columns else [col for col in roles if named(col, [question])]
            for col in columns:
                if col == choices["measure_col"]:
                    candidates.add("measure_col")
                elif col == choices["comparison_col"]:
                    candidates.add("comparison")
                elif col == choices["stream_col"]:
                    candidates.add("stream_col")
                else:
                    candidates.add("role_table")
        if len(candidates) == 1:
            locations[f"answer_{index + 1}"] = candidates.pop()
    return locations


def labels(state, names: dict) -> dict:
    return {key: say(state, text) for key, text in names.items()}


def table(state) -> list[dict]:
    """The file's columns with type, distinct and missing values, role, modifiable, reading and reason, labels in the
    person's language: the proposed roles while the questions wait, the person's draft after the answer."""
    project = state[KEY]
    draft = project.get("draft", {}).get("roles")
    rows = []
    for row in project["opening"].table:
        column = draft[row["column"]] if draft else I.Column(row["role"], row["modifiable"], row["reading"])
        rows.append({"column": row["column"], "type": say(state, T.TYPE_LABEL[row["type"]]),
                     "distinct": row["distinct"], "missing": row["missing"],
                     "role": say(state, T.ROLE_LABEL[column.role]), "modifiable": column.modifiable,
                     "reading": say(state, T.READING_LABEL[column.reading]) if column.reading else NO_READING,
                     "reason": say(state, row["reason"]) if row["by"] == "python" else row["reason"]})
    return rows


def edit(state, rows: list[dict]) -> bool:
    """The table as the person left it, back to roles: the measure and the comparison column keep their role, no
    other column becomes the measure, `modifiable` and `reading` only where 06 §3.1 allows them. True when Python put
    a value back: the page draws the table again from the draft."""
    project, data = state[KEY], state["data"]
    sheet, draft = project["sheet"], project["draft"]["roles"]
    role_of = {v: k for k, v in labels(state, T.ROLE_LABEL).items()}
    reading_of = {v: k for k, v in labels(state, T.READING_LABEL).items()}
    notes, back, fixed = [], False, _fixed(project)
    for row in rows:
        name = row["column"]
        shown = (role_of.get(row["role"]), bool(row["modifiable"]), reading_of.get(row["reading"] or ""))
        role = shown[0] or draft[name].role
        if name in fixed and role != fixed[name]:
            notes.append(say(state, T.PAGE["locked"], col=name))
            role = fixed[name]
        elif role == "measure" and name not in fixed:
            notes.append(say(state, T.PAGE["measure.fixed"], col=name))
            role = sheet.columns[name].role if sheet.columns[name].role != "measure" else "not_used"
        draft[name] = I.normalized(data, name, role, shown[1], shown[2] or "")
        back = back or (draft[name].role, draft[name].modifiable, draft[name].reading) != shown
    project["notes"] = notes or project.get("notes", [])
    project["editor"] += back
    return back


def written(choices: dict, name: str) -> str:
    return (choices.get(f"write_{name}") or "").strip()


def number(choices: dict, name: str) -> float | None:
    """The first number the person wrote in a field of the box, read with `written_numbers`; None without one."""
    text = written(choices, name)
    return I.number_said(text, text) if text else None


def typed_specs(choices: dict) -> tuple[float | None, float | None] | None:
    """The specification limits written in the box: at least one, the lower below the upper."""
    low, high = number(choices, "spec_lower"), number(choices, "spec_upper")
    return None if (low is None and high is None) or (None not in (low, high) and not low < high) else (low, high)


def box_pairs(project) -> tuple[str, str] | None:
    """The before and after columns chosen in the box when the interview's pairs were not read."""
    before, after = (project["draft"]["choices"].get(k) for k in PAIRS)
    return (before, after) if before and after and before != after else None


def _fixed(project) -> dict:
    """The locked roles: the measure of the box (both columns for pairs) and the comparison column."""
    choices, sheet = project["draft"]["choices"], project["sheet"]
    measure = choices["measure_col"]
    pairs = box_pairs(project) or (sheet.pairs if sheet.pairs and measure == sheet.pairs[0] else None)
    fixed = {name: "measure" for name in ((pairs if pairs and measure == pairs[0] else ())
                                          or ((measure,) if measure else ()))}
    comparison = choices.get("comparison_col")
    return {**fixed, **({comparison: "cause"} if comparison else {})}


def yes_no(project, data, column) -> bool:
    """06 §3.1: two values are yes/no; one value stays yes/no when read so (case 13: no denominator)."""
    distinct, sheet = (data[column].dropna().nunique() if column else 0), project["sheet"]
    return distinct == 2 or (distinct == 1 and column == sheet.measure_col and sheet.measure_type == "yes_no")


def defect_column(project) -> str | None:
    """The defect type column the «no defect» value belongs to: the interview's, or the first in the table."""
    roles, sheet = project["draft"]["roles"], project["sheet"]
    named = sheet.no_defect[0] if sheet.no_defect else None
    return named if named in roles and roles[named].role == "defect_type" else next(
        (n for n, c in roles.items() if c.role == "defect_type"), None)


def draft_sheet(state) -> Sheet:
    """The sheet «Confirm columns» confirms (`session.confirm`) and the box's line on the stop reads: the box's choices
    and the table's roles are the person's own; a page-chosen measure has no quote; the words written in a text field
    of the box are a message of the person, so the one check of the quotes finds them. A ValueError of
    `confirm_roles` for a draft no sheet can hold goes to the caller."""
    project, data = state[KEY], state["data"]
    choices, interview = project["draft"]["choices"], project["sheet"]
    question_shown = (interview.project_question or project["first"]).strip()
    measure = choices["measure_col"]
    same_measure = measure == interview.measure_col and not project["draft"].get("measure_epoch")
    two = yes_no(project, data, measure)
    kind = "yes_no" if two else "count" if measure and choices["measure_type"] == "count" and is_count(
        data[measure]) else "numeric"
    defect = defect_column(project)
    removed = {KEPT[k]: "" for k in KEPT if choices.get(k) == "remove"}  # «Remove» empties the person's words
    texts = {WRITE[k]: v for k, v in choices.items() if k in WRITE and v}
    pairs = box_pairs(project) or (interview.pairs if interview.pairs and measure == interview.pairs[0] else None)
    reference = number(choices, "reference")
    if reference is not None and two and ("%" in written(choices, "reference") or reference > 1):
        reference /= 100  # a share written as a percentage, as in the interview
    if not written(choices, "reference") and same_measure:
        reference = interview.reference_value
    manual_specs = any(written(choices, name) for name in ("spec_lower", "spec_upper"))
    inherited_specs = interview.specs if same_measure and not manual_specs else None
    specs = typed_specs(choices) if manual_specs else inherited_specs
    comparison = choices["comparison_col"]
    chosen = {**{k: v for k, v in choices.items() if k in T.CHOICE and k not in PAIRS}, **removed,
              **{k: v for k, v in texts.items() if k not in NUMBERS},
              "messages": (*interview.messages, *texts.values()),
              **({"cause_col": None} if "cause_text" in removed else {}),
              "measure_quote": interview.measure_quote if same_measure else "",
              "project_question": (choices.get("project_question") or question_shown).strip(),
              "target": texts.get("target", interview.target if same_measure else None),
              "event": choices["event"] if two else None, "measure_type": kind,
              "magnitude": "share" if two else "unsaid" if kind == "count" or choices["magnitude"] == "share"
              else choices["magnitude"],
              "exposure_constant": kind == "count" and bool(choices["exposure_constant"]),
              "comparison_quote": interview.comparison_quote if comparison == interview.comparison_col else "",
              "reference_value": reference,
              "expected_side": choices["expected_side"] if reference is not None else None,
              "no_defect": (defect, choices["no_defect"]) if defect and choices["no_defect"] is not None else None,
              "pairs": pairs if pairs and measure == pairs[0] else None,
              "specs": specs if kind == "numeric" else None,
              "spec_columns": interview.spec_columns if inherited_specs and kind == "numeric" else (None, None),
              "stream_col": choices["stream_col"] if kind != "yes_no" else None}
    final = I.confirm_roles(replace(interview, **chosen, columns=dict(project["draft"]["roles"])), {})
    context = interview.context or positional(project)
    shown = replace(interview, project_question=question_shown)
    return replace(final, context=context and replace(context, corrections=corrections(shown, final)))


CORRECTED = ("effect", "population", "project_question", "measure_col", "event", "measure_type", "exposure_constant", "direction",
             "magnitude", "target", "comparison_col", "worse_group", "other_group", "reference_value", "expected_side",
             "specs", "order_col", "stream_col", "reliability", "cause_text", "cause_col", "solution", "long_pairs",
             "inadequate_part", "change", "no_defect", "pairs")  # the fields of the sheet the box can change


def corrections(interview: Sheet, final: Sheet) -> tuple[tuple[str, str, str], ...]:
    """File 20 §1: what the person changed in the box before confirming, as (field, value at the interview, value
    confirmed); a role of a column too. The confirmed value is the current state."""
    text = lambda v: "" if v is None or v == "" else str(v)  # noqa: E731
    out = [(name, text(getattr(interview, name)), text(getattr(final, name))) for name in CORRECTED
           if getattr(interview, name) != getattr(final, name)]
    out += [(f"role of {name}", interview.columns[name].role, column.role) for name, column in final.columns.items()
            if name in interview.columns and interview.columns[name].role != column.role]
    return tuple(out)


def positional(project) -> Context | None:
    """A project of a state before file 20: its boxes by position, only when the original questions and boxes are
    kept (no links: none is guessed); otherwise None, and the call gives the first message and the sheet."""
    opening, answers = project.get("opening"), project.get("answers")
    if opening is None or answers is None:
        return None
    given = list(answers) + [""] * (len(opening.questions) - len(answers))
    return Context(opening.first, tuple(Answer(k, q, a) for k, (q, a) in enumerate(zip(opening.questions, given), 1)),
                   project.get("note", ""))


def stop_line(state) -> str | None:
    """06 §4.1: the box's last line when the work of the draft sheet would stop, decided by the functions that stop
    it (`define_missing`, then `stop_reason`), with what changes it; None when the work would not stop."""
    try:
        sheet = draft_sheet(state)
    except ValueError:  # a draft no sheet can hold: `check` keeps «Confirm columns» off or `confirm` says «outside»
        return None
    data = state["data"]
    missing = define_missing(sheet, data)
    stop = None if missing else stop_reason(sheet, data)
    if missing:
        head, reasons = "stops.define", list(missing)
    elif stop == "inadequate":  # the person's words on a part, their judgement of the whole measure, or both
        head, reasons = "stops.measure", [k for k, on in (("inadequate_part", sheet.inadequate_part),
                                                          ("inadequate", sheet.reliability == "inadequate")) if on]
    elif stop:
        head, reasons = "stops.measure", [stop]
    else:
        return None
    label = {"pairs_rows": T.KEEP["long_pairs"], "inadequate_part": T.KEEP["inadequate_part"],
             "inadequate": T.CHOICE["reliability"],  # the box's choice or text field that changes the reason
             **{k: T.WRITE[name] for k, name in WRITES.items()}}
    text = {"pairs_rows": sheet.long_pairs, "inadequate_part": sheet.inadequate_part}
    shown = to_write(state[KEY]["sheet"])
    keys = {k: f"why.{k}.write" if WRITES.get(k) in shown else f"why.{k}" for k in reasons}
    return " ".join([say(state, T.PAGE[head]), *(say(state, T.PAGE[keys[k]], text=text.get(k, ""),
                                                     remove=say(state, T.OPTION["remove"]),
                                                     label=say(state, label[k]) if k in label else "")
                                                 for k in reasons)])


def to_write(interview: Sheet) -> list[str]:
    """06 §3: the Define items the interview left empty, which the person writes in the box's text fields."""
    return [name for name in WRITTEN if not getattr(interview, name)]


def choose(state, values: dict) -> bool:
    """A closed choice of the box or the words written in one of its text fields, the person's own decision; True when
    the measure or the line on the stop changed (box redrawn)."""
    project, data = state[KEY], state["data"]
    choices, roles = project["draft"]["choices"], project["draft"]["roles"]
    old, line = choices["measure_col"], stop_line(state)
    compared, paired = choices.get("comparison_col"), [choices.get(k) for k in PAIRS]
    values = {k: (v or "").strip() if k in WRITE or k == "project_question" else v for k, v in values.items()
              if k in T.CHOICE or k in KEPT or k in WRITE or k == "project_question"}
    cleared_text = any(k in WRITE and choices.get(k) and not v for k, v in values.items())
    choices.update({k: None if v == "" else v for k, v in values.items()})
    if [choices.get(k) for k in PAIRS] != paired and box_pairs(project):  # pairs chosen here: «before» is the measure
        choices["measure_col"] = choices["pair_before"]
    if choices.get("comparison_col") != compared:  # a comparison chosen here: its column is a cause, groups anew
        choices["worse_group"] = choices["other_group"] = None
        name = choices["comparison_col"]
        if name:
            roles[name] = I.normalized(data, name, "cause", roles[name].modifiable, roles[name].reading or "")
    new = choices["measure_col"]
    if new != old:
        project["draft"]["measure_epoch"] = project["draft"].get("measure_epoch", 0) + 1
        choices.update(dict.fromkeys(MEASURE_FIELDS))
        choices.update(measure_type="numeric", exposure_constant=False)
        for name in [n for n, c in roles.items() if c.role == "measure"]:
            roles[name] = I.Column("not_used")
        for name, role in _fixed(project).items():
            if role == "measure":
                roles[name] = I.Column("measure")
        choices["magnitude"] = "share" if yes_no(project, data, new) else "unsaid" if choices["magnitude"] == \
            "share" else choices["magnitude"]
    if not yes_no(project, data, new) or choices["event"] not in levels(data[new], 3):
        choices["event"] = None
    if not new or not is_count(data[new]):
        choices["measure_type"] = "numeric"
    return cleared_text or new != old or choices.get("comparison_col") != compared or stop_line(state) != line


def carry_over(state, old, proposed):
    """Reapply manual differences to the new proposal, keeping measure-specific choices with their measure."""
    project = state[KEY]
    changed = {key: value for key, value in old["choices"].items() if value != proposed["choices"].get(key)}
    primary = {key: changed.pop(key) for key in ("measure_col", "comparison_col", *PAIRS) if key in changed}
    if primary:
        choose(state, primary)
    if project["draft"]["choices"]["measure_col"] != old["choices"]["measure_col"]:
        changed = {key: value for key, value in changed.items() if key not in MEASURE_FIELDS}
    if project["draft"]["choices"]["comparison_col"] != old["choices"]["comparison_col"]:
        changed.pop("worse_group", None)
        changed.pop("other_group", None)
    if changed:
        choose(state, changed)
    fixed, roles = _fixed(project), project["draft"]["roles"]
    for name, column in old["roles"].items():
        suggested = proposed["roles"].get(name)
        if (column == suggested or name not in roles or column.role == "measure"
                or (suggested and suggested.role == "measure" and column.role == "not_used")):
            continue
        role = fixed.get(name, column.role)
        roles[name] = I.normalized(state["data"], name, role, column.modifiable, column.reading or "")


def _select(state, name: str, options: list, plain: bool = False, none: str | None = None) -> tuple:
    """`plain` only for the file's columns and values, shown as they are; every coded option shows its label of
    `T.OPTION` in the person's language, and "" its «no value» text (06 §3.1, the box)."""
    names = {o: say(state, none or T.OPTION[None]) if o == "" else str(o) if plain else say(state, T.OPTION[o])
             for o in options}
    current = state[KEY]["draft"]["choices"].get(name, "keep")  # «none» travels as "" (None breaks the widget)
    label = say(state, T.KEEP[KEPT[name]] if name in KEPT else T.CHOICE[name])
    return "select", name, label, options, names, "" if current is None and (plain or "" in options) else current


def _text(state, name: str) -> tuple:
    """06 §3: the text field of an item the interview left empty, empty at first; the model's emptied proposal kept at
    the interview is its placeholder, for reference only and never counted."""
    proposed = state[KEY].get("proposed", {}).get(name)
    placeholder = ("" if name not in WRITTEN else say(state, T.PAGE["proposed"], text=proposed) if proposed
                   else say(state, T.PAGE[f"{name}.none"]))  # elsewhere the line «not read» comes just before
    choice = f"write_{name}"
    return "text", choice, say(state, T.WRITE[name]), state[KEY]["draft"]["choices"].get(choice) or "", placeholder


def box(state, *, anchors=False) -> list[tuple]:
    """«What I understood»: read-only lines, closed choices and the text fields of the items to write (decisions of 27
    and 28 November 2026; 06 §3)."""
    project, data = state[KEY], state["data"]
    s, choices, proposed = project["sheet"], project["draft"]["choices"], project.get("proposed", {})
    measure = choices["measure_col"]
    reselected = bool(project["draft"].get("measure_epoch"))
    reconsidered = reselected or project.get("reconsider_measure", False)
    same_measure = measure == s.measure_col and not reselected
    manual_reference = bool(written(choices, "reference"))
    manual_specs = any(written(choices, name) for name in ("spec_lower", "spec_upper"))
    manual_pairs = any(choices.get(name) for name in PAIRS)
    inherited_reference = s.reference_value if same_measure and not manual_reference else None
    def line(key, **values):
        result = ("line", say(state, T.PAGE[key], **values))
        return (*result, key) if anchors else result

    def said(key, text, **values):
        return line(key if text else f"{key}.none", text=text, **values)
    keep = lambda name: [_select(state, f"keep_{name}", ["keep", "remove"])]  # noqa: E731

    def unread(name: str) -> list[tuple]:
        """Correction 2 of file 15: what the interview did not keep of the model's proposal, said where it belongs."""
        text = proposed.get(name)
        if not text:
            return []
        shown = say(state, T.OPTION[text]) if name in ("direction", "magnitude", "reliability") else text
        return [line("not_read", label=say(state, T.NOT_READ[name]), text=shown)]

    def statement(name: str, page: str) -> list[tuple]:
        """A statement of the person: kept or removed when read; when not read, the line and a field to write it."""
        if written(choices, name):
            return [_text(state, name)]
        if getattr(s, name):
            return [line(page, text=getattr(s, name)), *keep(name)]
        return [*unread(name), _text(state, name)] if name in proposed else []

    out = [line("box"), *(_text(state, n) if n in to_write(s) or written(choices, n) else said(n, getattr(s, n))
                          for n in WRITTEN),
           *unread("measure_col"), _select(state, "measure_col", ["", *project["columns"]], True)]
    numeric = bool(measure) and not yes_no(project, data, measure)
    if measure and not numeric:
        out += [_select(state, "event", ["", *levels(data[measure], 3)], True, T.PAGE["not_chosen"]),
                *unread("direction"), _select(state, "direction", ["lower", "higher", "unsaid"]), line("share")]
    elif numeric:
        out.append(_select(state, "measure_type", ["numeric", "count"] if is_count(data[measure]) else ["numeric"]))
        if choices["measure_type"] == "count":
            out.append(_select(state, "exposure_constant", [True, False]))
        out += [*unread("direction"), _select(state, "direction", ["lower", "higher", "toward", "unsaid"])]
        if choices["measure_type"] != "count":
            out += [*unread("magnitude"), _select(state, "magnitude", ["mean", "median", "unsaid", "variability"])]
    pairs = box_pairs(project) or (s.pairs if s.pairs and measure == s.pairs[0] else None)
    reference = inherited_reference if inherited_reference is not None else number(choices, "reference")
    read = "pairs" if pairs and measure == pairs[0] else "reference" if reference is not None else ""
    if manual_pairs or "pairs" in proposed:  # chosen here: «before» becomes the measure
        numbers = ["", *(c for c in project["columns"] if I.kind(data[c]) == "numeric")]
        out += [*unread("pairs"), *(_select(state, name, numbers, True, T.PAGE["no_value"]) for name in PAIRS)]
    elif pairs and read == "pairs":
        out.append(line("pairs", before=pairs[0], after=pairs[1]))
    out += statement("long_pairs", "long_pairs")
    comparison = choices["comparison_col"]
    if comparison and comparison == s.comparison_col:  # with pairs/reference, no groups to choose
        values = levels(data[s.comparison_col], len(data))
        two = s.other_group is not None or choices["other_group"] is not None
        out += [said("comparison", s.comparison_quote, col=s.comparison_col),
                line(f"comparison.{read}", col=s.comparison_col) if read else _select(
                    state, "worse_group", values if two else ["", *values], True, T.PAGE["no_value"])]
        out += [_select(state, "other_group", values, True)] if two and not read else []
    elif "comparison" in proposed or comparison != s.comparison_col:
        out += [*unread("comparison"), _select(state, "comparison_col", ["", *project["columns"]], True,
                                               T.PAGE["no_value"])]
        if comparison and read:
            out.append(line(f"comparison.{read}", col=comparison))
        elif comparison:
            values = ["", *levels(data[comparison], len(data))]
            out += [_select(state, name, values, True, T.PAGE["no_value"]) for name in ("worse_group", "other_group")]
    elif not s.pairs and reference is None:
        out.append(line("comparison.none"))
    if inherited_reference is not None:
        out.append(line("reference", v=inherited_reference))
    elif measure and (manual_reference or reconsidered or "reference" in proposed):
        out += [*([] if reconsidered or manual_reference else unread("reference")), _text(state, "reference")]
    if reference is not None:
        out.append(_select(state, "expected_side", ["", *SIDES], none=T.PAGE["no_value"]))
    if numeric and choices["measure_type"] != "count":
        if same_measure and s.specs and not manual_specs:
            out.append(line("specs", limits=limits_text(s, lambda text, **v: say(state, text, **v))))
        elif manual_specs or reconsidered or "specs" in proposed:
            out += [*([] if reconsidered or manual_specs else unread("specs")),
                    _text(state, "spec_lower"), _text(state, "spec_upper")]
    column = defect_column(project)
    out += unread("no_defect")
    if column:
        out.append(_select(state, "no_defect", ["", *levels(data[column], 20)], True, T.PAGE["no_value"]))
    out += unread("order_col")
    orders = [n for n, c in project["draft"]["roles"].items() if c.role == "order"]
    out += unread("stream_col")
    if numeric and orders:
        out.append(_select(state, "stream_col", ["", *project["columns"]], True, T.PAGE["all_rows"]))
        out += [line("shared", col=o, k=k, n=int(data[o].notna().sum())) for o in orders if (k := I.shared(data[o]))]
        stream = choices["stream_col"]
        if stream and stream == s.stream_col and s.stream_reason:
            out.append(line("stream_reason", reason=s.stream_reason))
        if stream:
            out.append(line("charts", k=data[stream].nunique(), col=stream))
    if written(choices, "target") or (reconsidered and measure and (reselected or not s.target)):
        out.append(_text(state, "target"))
    elif s.target or "target" not in proposed:
        out.append(("line", say(state, T.LINES["target"], target=s.target) if s.target
                    else say(state, T.LINES["target.none"])))
    else:
        out += [*unread("target"), _text(state, "target")]
    out += [*unread("reliability"), _select(state, "reliability", list(RELIABILITY))]
    out += statement("inadequate_part", "inadequate_part") + statement("change", "change")
    if written(choices, "cause_text"):
        out.append(_text(state, "cause_text"))
    elif s.cause_text or "cause_text" not in proposed:
        out += [said("explanation", s.cause_text), *(keep("cause_text") if s.cause_text else [])]
    else:
        out += [*unread("cause_text"), _text(state, "cause_text")]
    if (s.cause_text and choices.get("keep_cause_text") != "remove") or written(choices, "cause_text"):
        out += [*unread("cause_col"), _select(state, "cause_col", ["", *project["columns"]], True)]
    out += statement("solution", "solution")
    return out + [("line", text) for text in [stop_line(state)] if text]  # the last line, before «Confirm columns»


def check(state) -> tuple[str, list[str]]:
    """The counter of the possible causes and the lines that keep «Confirm columns» off."""
    project, data = state[KEY], state["data"]
    roles, choices = project["draft"]["roles"], project["draft"]["choices"]
    causes = [n for n, c in roles.items() if c.role == "cause"]
    off = [say(state, T.PAGE["over"])] if len(causes) > I.MAX_CAUSES else []
    if "project_question" in choices and not (choices["project_question"] or "").strip():
        off.append(say(state, T.PAGE["define_question_required"]))
    if sum(c.role == "order" for c in roles.values()) > 1:
        off.append(say(state, T.PAGE["one_order"]))
    off += [say(state, T.PAGE["reading"], col=n) for n in causes if roles[n].reading is None
            and I.kind(data[n]) == "numeric" and 2 < data[n].dropna().nunique() <= MAX_GROUPS]
    sheet, measure, comparison = project["sheet"], choices["measure_col"], choices["comparison_col"]
    if comparison and choices["other_group"] is not None and choices["worse_group"] == choices["other_group"]:
        off.append(say(state, T.PAGE["same_groups"]))
    elif comparison and comparison != sheet.comparison_col and choices["other_group"] is not None \
            and choices["worse_group"] is None:
        off.append(say(state, T.PAGE["groups_worse"]))
    off += [say(state, T.PAGE["number"], label=say(state, T.WRITE[name])) for name in NUMBERS
            if written(choices, name) and number(choices, name) is None]
    low, high = number(choices, "spec_lower"), number(choices, "spec_upper")
    if None not in (low, high) and not low < high:
        off.append(say(state, T.PAGE["limits_order"]))
    before, after = (choices.get(k) for k in PAIRS)
    if (before or after) and not box_pairs(project):
        off.append(say(state, T.PAGE["pairs_both"]))
    elif before and measure != before:
        off.append(say(state, T.PAGE["pairs_measure"]))
    stream = choices["stream_col"]
    if stream and (stream == measure or roles[stream].role in ("measure", "order")):
        off.append(say(state, T.PAGE["stream.same"]))
    if measure and measure == comparison:
        off.append(say(state, T.PAGE["measure.comparison"], col=measure))
    elif measure and yes_no(project, data, measure) and choices["event"] is None:
        off.append(say(state, T.PAGE["event"], col=measure))
    return say(state, T.PAGE["counter"], k=len(causes)), off
