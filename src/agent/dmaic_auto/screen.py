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
from src.agent.dmaic_auto.sheet import RELIABILITY, SIDES, WRITTEN, Sheet
from src.agent.dmaic_auto.worklist import MAX_GROUPS, define_missing, is_count, stop_reason

KEY = "dmaic_auto"
NO_READING = "—"  # a cell without reading: Streamlit would show an empty select as the English «None»
BARE = re.compile(r"(?<![`«{])\{(\w+)\}(?![`»}])")  # a placeholder outside backticks and «»
KEPT = {f"keep_{name}": name for name in T.KEEP}  # the box's «keep / remove» choices, per field of the sheet
WRITE = {f"write_{name}": name for name in T.WRITE}  # the box's text fields, per item
WRITES = {"vague_effect": "effect", "missing_population": "population"}  # the reason of the stop each field changes
NUMBERS = ("reference", "spec_lower", "spec_upper")  # written as numbers, read by Python (correction 2 of file 15)
PAIRS = ("pair_before", "pair_after")  # the box's menus of the pairs not read: not fields of the sheet


def conversation(state) -> ConversationSession:
    if not isinstance(state.get("agent_conversation"), ConversationSession):
        state["agent_conversation"] = ConversationSession()
    return state["agent_conversation"]


def page_texts() -> list[str]:
    return [*T.PAGE.values(), *T.ROLE_LABEL.values(), *T.READING_LABEL.values(), *T.TYPE_LABEL.values(),
            *T.HEADER.values(), *T.CHOICE.values(), *T.OPTION.values(), *T.ROLE_REASON.values(), T.LINES["target"],
            T.LINES["target.none"], *T.KEEP.values(), *T.WRITE.values(), *T.NOT_READ.values(),
            *(T.WHAT[f"spec_{k}"] for k in ("lower", "upper", "from"))]  # the box's limits (06 §3.1)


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
    return (before, after) if "pairs" in project.get("proposed", {}) and before and after and before != after else None


def _fixed(project) -> dict:
    """The locked roles: the measure of the box (both columns for pairs) and the comparison column."""
    choices, sheet = project["draft"]["choices"], project["sheet"]
    measure = choices["measure_col"]
    pairs = sheet.pairs if sheet.pairs and measure == sheet.pairs[0] else box_pairs(project)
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
    measure = choices["measure_col"]
    two = yes_no(project, data, measure)
    kind = "yes_no" if two else "count" if measure and choices["measure_type"] == "count" and is_count(
        data[measure]) else "numeric"
    defect = defect_column(project)
    removed = {KEPT[k]: "" for k in KEPT if choices.get(k) == "remove"}  # «Remove» empties the person's words
    texts = {WRITE[k]: v for k, v in choices.items() if k in WRITE and v}
    pairs = interview.pairs if interview.pairs and measure == interview.pairs[0] else box_pairs(project)
    reference = interview.reference_value
    if reference is None and (reference := number(choices, "reference")) is not None and two and (
            "%" in written(choices, "reference") or reference > 1):
        reference /= 100  # a share written as a percentage, as in the interview
    specs = interview.specs or typed_specs(choices)
    comparison = choices["comparison_col"]
    chosen = {**{k: v for k, v in choices.items() if k in T.CHOICE and k not in PAIRS}, **removed,
              **{k: v for k, v in texts.items() if k not in NUMBERS},
              "messages": (*interview.messages, *texts.values()),
              **({"cause_col": None} if "cause_text" in removed else {}),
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
              "spec_columns": interview.spec_columns if interview.specs else (None, None),
              "stream_col": choices["stream_col"] if kind != "yes_no" else None}
    return I.confirm_roles(replace(interview, **chosen, columns=dict(project["draft"]["roles"])), {})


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
    values = {k: v.strip() if k in WRITE else v for k, v in values.items() if k in T.CHOICE or k in KEPT or k in WRITE}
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
        for name in [n for n, c in roles.items() if c.role == "measure"]:
            roles[name] = I.Column("not_used")
        for name, role in _fixed(project).items():
            if role == "measure":
                roles[name] = I.Column("measure")
        choices["event"] = None  # the value that counts is chosen again for the new column
        choices["magnitude"] = "share" if yes_no(project, data, new) else "unsaid" if choices["magnitude"] == \
            "share" else choices["magnitude"]
    if not yes_no(project, data, new) or choices["event"] not in levels(data[new], 3):
        choices["event"] = None
    if not new or not is_count(data[new]):
        choices["measure_type"] = "numeric"
    return new != old or choices.get("comparison_col") != compared or stop_line(state) != line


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


def box(state) -> list[tuple]:
    """«What I understood»: read-only lines, closed choices and the text fields of the items to write (decisions of 27
    and 28 November 2026; 06 §3)."""
    project, data = state[KEY], state["data"]
    s, choices, proposed = project["sheet"], project["draft"]["choices"], project.get("proposed", {})
    measure = choices["measure_col"]
    said = lambda key, text, **v: ("line", say(state, T.PAGE[key if text else f"{key}.none"], text=text, **v))  # noqa
    line = lambda key, **v: ("line", say(state, T.PAGE[key], **v))  # noqa: E731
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
        if getattr(s, name):
            return [line(page, text=getattr(s, name)), *keep(name)]
        return [*unread(name), _text(state, name)] if name in proposed else []

    out = [line("box"), *(_text(state, n) if n in to_write(s) else said(n, getattr(s, n)) for n in WRITTEN),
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
    pairs = s.pairs if s.pairs and measure == s.pairs[0] else box_pairs(project)
    reference = s.reference_value if s.reference_value is not None else number(choices, "reference")
    read = "pairs" if pairs and measure == pairs[0] else "reference" if reference is not None else ""
    if s.pairs:
        out += [line("pairs", before=s.pairs[0], after=s.pairs[1])] if read == "pairs" else []
    elif "pairs" in proposed:  # chosen here: «before» becomes the measure
        numbers = ["", *(c for c in project["columns"] if I.kind(data[c]) == "numeric")]
        out += [*unread("pairs"), *(_select(state, name, numbers, True, T.PAGE["no_value"]) for name in PAIRS)]
    out += statement("long_pairs", "long_pairs")
    if s.comparison_col:  # §34: with pairs or a reference its groups are a possible cause, no group to choose
        values, two = levels(data[s.comparison_col], len(data)), s.other_group is not None
        out += [said("comparison", s.comparison_quote, col=s.comparison_col),
                line(f"comparison.{read}", col=s.comparison_col) if read else _select(
                    state, "worse_group", values if two else ["", *values], True, T.PAGE["no_value"])]
        out += [_select(state, "other_group", values, True)] if two else []
    elif "comparison" in proposed:  # not read: the column and, between groups, the two groups chosen here
        chosen = choices["comparison_col"]
        out += [*unread("comparison"), _select(state, "comparison_col", ["", *project["columns"]], True,
                                               T.PAGE["no_value"])]
        if chosen and read:
            out.append(line(f"comparison.{read}", col=chosen))
        elif chosen:
            values = ["", *levels(data[chosen], len(data))]
            out += [_select(state, name, values, True, T.PAGE["no_value"]) for name in ("worse_group", "other_group")]
    elif not s.pairs and s.reference_value is None:
        out.append(line("comparison.none"))
    if s.reference_value is not None:
        out.append(line("reference", v=s.reference_value))
    elif "reference" in proposed:
        out += [*unread("reference"), _text(state, "reference")]
    if reference is not None:
        out.append(_select(state, "expected_side", ["", *SIDES], none=T.PAGE["no_value"]))
    if numeric and choices["measure_type"] != "count":
        if s.specs:
            out.append(line("specs", limits=limits_text(s, lambda text, **v: say(state, text, **v))))
        elif "specs" in proposed:
            out += [*unread("specs"), _text(state, "spec_lower"), _text(state, "spec_upper")]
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
    if s.target or "target" not in proposed:
        out.append(("line", say(state, T.LINES["target"], target=s.target) if s.target
                    else say(state, T.LINES["target.none"])))
    else:
        out += [*unread("target"), _text(state, "target")]
    out += [*unread("reliability"), _select(state, "reliability", list(RELIABILITY))]
    out += statement("inadequate_part", "inadequate_part") + statement("change", "change")
    if s.cause_text or "cause_text" not in proposed:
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
