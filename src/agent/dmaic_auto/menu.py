"""The menu of the Statistical Assessment (file 17, step A; file 16 §5.1): the families of actions of each stage with
a readable name, the parameters the data admit (columns, groups, periods, results), the prerequisites as facts taken
from the rules of file 06, the builders of the items (`worklist.Builder`), the identity of every calculation and the
check of a group of actions. File 18, parts 1 and 3: every option and every result described by the same function
(`operation`: tool, observations, grouping, outputs used), the options already done or covered by another action, and
the review of the model's actions with a problem per action. No model call here: the cycle of `choice.py` calls the
model and runs the actions the page asks for (file 17, step B)."""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field, replace
from itertools import combinations, permutations
from typing import Any

import pandas as pd

from src.agent.calendar_parts import ROLES, VALUES
from src.agent.conversation import calculation_key  # noqa: F401  (part of the identity, read here by the tests)
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.delivery import diagnostics, output_key, outputs_of
from src.agent.dmaic_auto.run import Closed, columns_of, identity, rows  # noqa: F401  (columns_of: moved to run)
from src.agent.dmaic_auto.sheet import Sheet
from src.agent.dmaic_auto.worklist import MAX_GROUPS, Builder, Item, define_missing, values_of

MAX_ACTIONS = 5  # file 16 §5.1: from one to five actions in a choice
STAGES = ("define", "measure", "analyze")
NEXT = {"define": "measure", "measure": "analyze"}  # forward only
DECISIONS = {"define": ("advance", "close"), "measure": ("advance", "close"), "analyze": ("deliver",)}
FAMILIES = {  # file 16 §5.1, §3: the stages of each family of actions; the order of the rows prescribes no path
    "usability": ("measure", "analyze"), "level": ("measure",), "distribution": ("measure",), "time": ("measure",),
    "capability": ("measure",), "comparison": ("analyze",), "localize": ("analyze",), "groups": ("analyze",),
    "hypothesis": ("analyze",), "distinguish": ("analyze",), "periods": ("analyze",), "diagnostics": ("analyze",)}
PARAMETERS = {  # file 18, point 7: what the model writes for each family, name -> required; the same table builds the
    # schema of the call (`choice.answer_schema`) and checks the answer (`review`)
    "usability": {"column": True}, "level": {}, "distribution": {}, "time": {}, "capability": {}, "comparison": {},
    "localize": {"column": True}, "groups": {"column": True, "groups": False}, "hypothesis": {"column": True},
    "distinguish": {"columns": True}, "periods": {"at": True, "group": False}, "diagnostics": {"result": True}}
LISTS = ("groups", "columns")  # the parameters written as a list
USABLE_ROLES = ("measure", "cause", "part_of_measure", "defect_type", "order", "subgroup")
DIAGNOSED = ("simple_linear_regression", "multiple_linear_regression", "one_way_anova", "two_sample_ttest",
             "mann_whitney_test")  # the tools whose results carry residuals or the spread of the groups
CHANGES = ("line_chart", "imr_chart")  # charts whose points are rows or periods: the point of a change is an order value
COVERING = {"usability": "level"}  # file 18, point 4: a check of the data the same calculation of the level runs


@dataclass
class State:
    sheet: Sheet
    data: pd.DataFrame  # the person's table with the columns Python added (the project copy)
    stage: str = "define"
    closed: list[Closed] = field(default_factory=list)  # every action closed, in order (done, not possible, refused)
    name: str = "dataset"
    ids: list[tuple] = field(default_factory=list)  # the identity of each closed action, on the data it ran on


@dataclass(frozen=True)
class Option:
    params: dict  # what the model writes to choose it, besides the name of the action
    items: tuple[Item, ...]
    added: dict = field(default_factory=dict)  # columns the action adds to the person's table
    why: dict = field(default_factory=dict)  # per added column: text key of the chat line, slots (`Builder.why`)


@dataclass(frozen=True)
class Entry:
    family: str
    options: tuple[Option, ...] = ()  # each admitted combination is a distinct action (file 16 §5.1, §7)
    candidates: tuple[str, ...] = ()  # «distinguish»: the columns among which the model chooses at least two
    done: tuple = ()  # file 18, point 4: (parameters, key of the result) of the options already done on these data
    covered: tuple = ()  # (parameters, family that covers it, key of its result or None)

    label = property(lambda self: T.FAMILY[self.family])


def close(state: State, closed: Closed) -> None:
    """The register (file 17, step A): an action closed, with the identity of its calculation on the data it ran on."""
    state.closed.append(closed)
    state.ids.append(identity(closed.item, state.data, state.name))


def done(state: State) -> set[tuple]:
    """The identities of every action closed, whatever the stage: the same calculation on the same data leaves the
    menu; on changed data it can run again."""
    return set(state.ids)


def leading(items) -> list[Item]:
    """The items an action runs at once: not the charts of a supported test nor the second way of a refused chart."""
    return [i for i in items if not i.when_supported and not i.when_refused]


def _with(data: pd.DataFrame, added: dict) -> pd.DataFrame:
    new = {k: v for k, v in added.items() if k not in data.columns}
    return data.assign(**new) if new else data


def _fresh(option: Option, state: State, seen: set[tuple]) -> bool:
    data = _with(state.data, option.added)
    return not all(identity(i, data, state.name) in seen for i in leading(option.items))


def result_of(option: Option, state: State) -> str | None:
    """The key of the closed action whose calculation is the option's (its first leading item), on the same data: the
    option is already done (file 18, point 4). None when it can still run."""
    seen = done(state)
    if _fresh(option, state, seen):
        return None
    data = _with(state.data, option.added)
    key = identity(leading(option.items)[0], data, state.name)
    return next((c.item.key for c, i in zip(state.closed, state.ids) if i == key), None)


def _builder(state: State) -> Builder | None:
    return None if define_missing(state.sheet, state.data) else Builder(state.sheet, state.data)


def _option(state: State, params: dict, method: str, *args) -> Option:
    """An option with the items of its builder (a fresh one, so that `added` holds the columns this action needs)."""
    b = Builder(state.sheet, state.data)
    return Option(params, tuple(getattr(b, method)(*args)), b.added, b.why)


# --- prerequisites as facts (file 16 §5.1, §7; rules of file 06) -------------------------------------------------------

def changes(state: State) -> list[dict]:
    """Correction 9 of file 15: the changes of the mean found by the line over time or by the individuals chart
    (`series_steps`), as order values of the first point of the new segment. A change whose count of points before it
    does not match the table it comes from is left out (fail closed)."""
    s, b, out = state.sheet, _builder(state), []
    if b is None or not s.order_col:
        return []
    for c in state.closed:
        if not c.done or c.item.tool not in CHANGES:
            continue
        steps, before = rows(c.result, "series_steps"), {}
        for r in sorted(steps, key=lambda r: (str(r.get("group")), _point(r["x_at"]))):
            group = r.get("group") if c.item.tool == "line_chart" else _stream(b, c.item.args["value_col"])
            before[group] = before.get(group, 0) + int(r["n_before"])
            at = _order_value(state, c.item, r["x_at"], group, before[group])
            if at is not None:
                out.append({"at": at, **({"group": group} if group is not None else {})})
    return [dict(t) for t in dict.fromkeys(tuple(sorted(o.items())) for o in out)]


def _point(x) -> Any:
    return pd.Timestamp(x) if isinstance(x, str) else x


def _stream(b: Builder, column: str) -> Any:
    return next((v for v in b.values if f"{b.y}_{v}" == column), None)


def _order_value(state: State, item: Item, x_at, group, before: int) -> str | float | None:
    """The order value where a change starts, checked against the number of points before it in the chart."""
    data, s = state.data, state.sheet
    order = s.order_col
    rows_in = data[order].notna() & (data[s.stream_col] == group if group is not None else True)
    if item.tool == "imr_chart":  # points = rows with a value, sorted by the order (ties are refused by the gates)
        values = data.loc[rows_in & data[item.args["value_col"]].notna(), order].sort_values(kind="stable")
        position = int(x_at) - 1
        if not 0 < position < len(values) or position != before:
            return None
        at = values.iloc[position]
    else:  # the line over time: points = rows with a value, or the values of X when it counts a label
        at, x = _point(x_at), item.args["x_col"]
        measured = item.args.get("y_col") or item.args.get("label_col")
        used = rows_in & data[x].notna() & data[measured].notna()
        points = data.loc[used, x]
        count = int((points < at).sum()) if item.args.get("y_col") else int(points[points < at].nunique())
        if count != before:
            return None
    return at.isoformat() if isinstance(at, pd.Timestamp) else float(at)


def _same_calculation(a: Item, b: Item) -> bool:
    return (a.tool, a.args) == (b.tool, b.args)


def baseline_columns(sheet: Sheet) -> set[str]:
    """The columns of the baseline of Measure: the measure (or its pair of columns) and its time order."""
    return {c for c in (sheet.measure_col, *(sheet.pairs or ()), sheet.order_col) if c}


def _usability(state: State) -> tuple[list[Option], list[Option]]:
    """The checks of the data (the data, not the measure: also when the measure stops the work): in Measure on the
    columns of the baseline, in Analyze on the other columns with a role of the sheet; those whose calculation is an
    operation of the level (`COVERING`) are covered by it, only while the level can run or has run (file 18, point 4).
    No exclusion by the name of a column."""
    s, own = state.sheet, baseline_columns(state.sheet)
    names = [c for c in state.data.columns if (c in own) == (state.stage == "measure")
             and (c in own or (s.columns.get(c) and s.columns[c].role in USABLE_ROLES))]
    found = [Option(o.params, tuple(replace(i, stage=state.stage) for i in o.items), o.added, o.why)
             for o in (_option(state, {"column": c}, "usability", c) for c in names)]
    level = [i for o in options(state, COVERING["usability"]) for i in leading(o.items)]
    covered = [o for o in found if any(_same_calculation(o.items[0], i) for i in level)]
    return [o for o in found if o not in covered], covered


def options(state: State, family: str) -> list[Option]:
    """The admitted combinations of a family, before removing those already done (prerequisites as facts)."""
    s, b = state.sheet, _builder(state)
    if b is None:  # Define not passed: no action needs the measure
        return []
    option = lambda params, method, *args: _option(state, params, method, *args)  # noqa: E731
    if family == "usability":
        return _usability(state)[0]
    if b.stop:  # 06 §4.1: a measure with one value, pairs on different rows, a measure judged inadequate
        return []
    if family in ("level", "distribution", "time", "capability", "comparison"):
        found = option({}, {"distribution": "shape"}.get(family, family))
        return [found] if found.items else []
    readings, causes = b.readings, b.causes
    if family == "localize":
        return ([option({"column": c}, "explore", c) for c in causes]
                + [option({"column": c}, "pareto", c) for c in s.role_columns("defect_type")]
                + ([option({"column": s.order_col}, "time_line")] if s.order_col else []))
    if family == "groups":
        found = []
        for c in (c for c in causes if readings[c] != "numeric"):
            values = values_of(state.data, c)
            if not b.same_as_comparison(c, values):
                found.append(option({"column": c}, "cause", c))
            if 2 < len(values) <= MAX_GROUPS:
                found += [option({"column": c, "groups": [a, g]}, "pair", c, a, g)
                          for a, g in combinations(values, 2) if not b.same_as_comparison(c, [a, g])]
        return found
    if family == "hypothesis":
        return [option({"column": c}, "cause", c) for c in causes if readings[c] == "numeric"]
    if family == "periods":
        return [option(dict(ch), "period", s.order_col, ch["at"], ch.get("group")) for ch in changes(state)]
    if family == "diagnostics":
        return [Option({"result": c.item.key}, tuple(b.diagnostics(c.item.key, c.item.column)))
                for c in state.closed if c.done and c.item.tool in DIAGNOSED]
    return []


def candidates(state: State) -> list[str]:
    """«Distinguish competing explanations» (correction 8 of file 15): a numeric measure (not pairs, not a count, not
    variability) and the possible causes read as numeric, as a pair of groups, or by groups with at most `MAX_GROUPS`
    groups: the terms of a column are tested together by the partial F test of `run.select` (user decision of 2
    December 2026); a column with more groups is not tested (06 §5)."""
    s, b = state.sheet, _builder(state)
    if b is None or b.stop or s.measure_type != "numeric" or s.pairs or s.magnitude == "variability":
        return []
    return [c for c in b.causes if b.readings[c] in ("numeric", "two_groups")
            or (b.readings[c] == "categories" and len(values_of(state.data, c)) <= MAX_GROUPS)]


def open_comparison(state: State) -> bool:
    """The person's comparison can still be chosen, whatever the stage (file 16 §5.1 §7; decision 5 of file 17 §4): an
    option of «comparison» not done on these data. An option closed by a rule of 06 counts as open: choosing it
    records why the comparison is impossible."""
    seen = done(state)
    return any(_fresh(o, state, seen) for o in options(state, "comparison"))


def _multiples(state: State) -> tuple:
    """«Distinguish»: the multiple regressions already closed, as done options (file 18, point 4)."""
    return tuple(({"columns": c.item.column.split(",")}, c.item.key) for c in state.closed if c.item.kind == "multiple")


def _entry(state: State, family: str) -> Entry:
    """A family of the stage: the options that can run, those already done with the key of their result, and those
    covered by another action (file 18, point 4)."""
    if family == "distinguish":
        names = candidates(state)
        return Entry(family, candidates=tuple(names) if len(names) >= 2 else (), done=_multiples(state))
    offered, covering = (_usability(state) if family == "usability" and _builder(state) is not None
                         else (options(state, family), []))
    fresh, finished = [], []
    for o in offered:
        key = result_of(o, state)
        (fresh if key is None else finished).append(o if key is None else (o.params, key))
    covered = ()
    if covering:
        by = next((k for o in options(state, COVERING[family]) if (k := result_of(o, state))), None)
        covered = tuple((o.params, COVERING[family], by) for o in covering)
    return Entry(family, tuple(fresh), done=tuple(finished), covered=covered)


def menu(state: State, exhausted: bool = False) -> list[Entry]:
    """The actions of the stage not done yet, then its decisions (Define: «advance» only when the sheet passes
    `define_missing`). An exhausted family leaves the menu, unless `exhausted` (the view of the choice call, file 18
    point 4: its options done or covered are shown with their results); the decisions always stay."""
    out = []
    for family, stages in FAMILIES.items():
        if state.stage not in stages:
            continue
        entry = _entry(state, family)
        if entry.options or entry.candidates or (exhausted and (entry.done or entry.covered)):
            out.append(entry)
    for decision in DECISIONS[state.stage]:
        if decision != "advance" or state.stage != "define" or not define_missing(state.sheet, state.data):
            out.append(Entry(decision))
    return out


def available(entry: Entry) -> bool:
    """A family the model can choose now: options that can run, or candidate columns."""
    return bool(entry.options or entry.candidates)


# --- what the model can choose now: one representation (file 20 §§2, 4) ------------------------------------------------

@dataclass
class Offer:
    """The choices admitted in this round, built once and used to show the menu, build the schema, check the answer
    and explain a refusal (file 20 §§2, 4): the decisions offered (`run` only when at least one action can run and this
    is not the last choice), the families that can run, and the decisions of the stage held back, with why."""
    stage: str
    decisions: tuple[str, ...]
    entries: list[Entry]
    withheld: dict
    last: bool

    @property
    def words(self) -> list[str]:
        """The decisions written with a reason."""
        return [d for d in self.decisions if d != "run"]


def offer(state, last: bool = False) -> Offer:
    """File 20 §4: the decisions of the stage (Define: «advance» only when the sheet passes `define_missing`), less
    «close» in Measure and «deliver» in Analyze while the person's comparison can still be done and this is not the
    last choice (file 16 §5.1 §7); `run` first when an action can run and this is not the last choice."""
    entries = [] if last else [e for e in menu(state) if e.family in PARAMETERS and available(e)]
    decisions = [e.family for e in menu(state) if e.family in DECISIONS[state.stage]]
    withheld = ({d: "comparison_open" for d in decisions if (state.stage, d) in (("measure", "close"),
                                                                                ("analyze", "deliver"))}
                if not last and open_comparison(state) else {})
    decisions = [d for d in decisions if d not in withheld]
    return Offer(state.stage, tuple((["run"] if entries else []) + decisions), entries, withheld, last)


def history(state) -> list[dict]:
    """The options of the stage already done or covered by another action, with the key of the result: part of the
    history, never selectable (file 20 §2)."""
    out = []
    for e in menu(state, exhausted=True):
        if e.family in PARAMETERS:
            out += [{"action": e.family, "parameters": p, "result": k} for p, k in e.done]
            out += [{"action": e.family, "parameters": p, "covered by": f, **({"result": k} if k else {})}
                    for p, f, k in e.covered]
    return out


# --- what the model reads of an operation (file 18, part 1; file 20 §2: plain words, said once) --------------------------

def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _named(value) -> list[str]:
    return [x for x in (value if isinstance(value, list) else [value]) if isinstance(x, str)]


def _quoted(names) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _setting(value) -> str:
    value = _plain(value)
    return f"`{value}`" if isinstance(value, str) else str(value)


def operation(state, item: Item, why: dict | None = None, data: pd.DataFrame | None = None) -> dict:
    """One description for an operation of an option and for the action behind a result (file 18, points 2-3; file 20
    §2): the registered tool (its outputs are in `returns`), a sentence in plain English on the observations it reads
    (the columns read as values), how it groups them (the columns in the roles of `calendar_parts.ROLES` of the tool)
    or that it gives one result over all those rows, its fixed arguments and what it gives in this configuration
    (`texts.GIVES`), and the names of the outputs its line uses (`delivery.OUTPUTS`). A reading of diagnostics names the
    result and its tool; an item closed by a rule of 06 its reason and the expected outcome."""
    data = state.data if data is None else data
    if item.kind == "diagnostics":
        source = next((c.item for c in state.closed if c.item.key == item.part), None)
        tool = source.tool if source is not None else None
        key = output_key(item, state.sheet, tool)
        return {"reads the result": item.part, "tool of that result": tool,
                "does": T.MENU_TEXT["does.diagnostics"].format(result=item.part, tool=tool,
                                                                gives=T.GIVES.get(key, "")),
                "outputs used": outputs_of(item, state.sheet, tool)}
    if item.not_possible or item.tool is None:
        return {"closes without a calculation": T.NOT_POSSIBLE.get(item.not_possible, item.not_possible),
                "expected outcome": T.MENU_TEXT["closes"]}
    roles = ROLES.get(item.tool, {})
    values = VALUES.get(item.tool) or tuple(k for k in item.args if k not in roles)
    read = list(dict.fromkeys(c for k in values if k in item.args for c in _named(item.args[k]) if c in data.columns))
    grouped = [(c, roles[k]) for k in item.args if k in roles for c in _named(item.args[k]) if c in data.columns]
    settings: dict = {}
    for k, v in item.args.items():
        if k in T.SETTING:
            settings.setdefault(T.SETTING[k], []).append(_setting(v))
    does = T.MENU_TEXT["does"].format(
        tool=item.tool, observations=(T.MENU_TEXT["does.values"].format(cols=_quoted(read)) if read
                                      else T.MENU_TEXT["does.table"]),
        grouping=(T.MENU_TEXT["does.grouped"].format(cols=", ".join(f"`{c}` ({T.ROLE_NAME[r]})" for c, r in grouped))
                  if grouped else T.MENU_TEXT["does.whole"]),
        settings="".join(f"; {name}: {', '.join(v)}" for name, v in settings.items()),
        gives=T.GIVES.get(output_key(item, state.sheet), ""))
    return {"tool": item.tool, "does": does, "outputs used": outputs_of(item, state.sheet)}


def _operations(state, option: Option) -> dict:
    """The operations of an option: those it runs at once and those it runs only under a condition (06 §§4.2, 5.1)."""
    data = _with(state.data, option.added)
    lead = leading(option.items)
    if lead and all(i.not_possible for i in lead):
        out = operation(state, lead[0], data=data)
    else:
        out = {"runs now": [operation(state, i, data=data) for i in lead]}
    supported = [i for i in option.items if i.when_supported]
    refused = [i for i in option.items if i.when_refused]
    if supported:
        out["runs only if the test is supported at the final reading"] = [operation(state, i, data=data)
                                                                           for i in supported]
    if refused:
        out["runs only if the previous chart is refused by the checks"] = [operation(state, i, data=data)
                                                                          for i in refused]
    return out


PLACEHOLDER = re.compile(r"`\{\w+\}`")  # the value of a parameter, written as `{name}` in a configuration


def _abstract(config: dict, params: dict) -> dict:
    """A configuration with the values of an option's parameters written as `{name}`: options that behave the same way
    share one description (file 20 §2)."""
    text = json.dumps(config, ensure_ascii=False, default=str)
    for name, value in params.items():
        for x in (value if isinstance(value, (list, tuple)) else [value]):
            text = text.replace(f"`{_plain(x)}`", f"`{{{name}}}`")
    return json.loads(text)


def _distinguish(state, entry: Entry) -> Option:
    b = Builder(state.sheet, state.data)
    return Option({"columns": list(entry.candidates)}, tuple(b.multiple(list(entry.candidates))), b.added, b.why)


def tools(state, entries: list[Entry]) -> list[str]:
    """The registered tools the options shown name, conditional ones and the tool of a result a diagnostics reads
    included (file 18, point 1: their `returns` go to the model)."""
    found = []
    for e in entries:
        items = [i for o in e.options for i in o.items]
        if e.candidates:
            items += list(_distinguish(state, e).items)
        for i in items:
            if i.kind == "diagnostics":
                found += [c.item.tool for c in state.closed if c.item.key == i.part and c.item.tool]
            elif i.tool and not i.not_possible:
                found.append(i.tool)
    return list(dict.fromkeys(found))


def items_shown(state, entries: list[Entry]) -> list[Item]:
    """Every item the options shown would run, conditional ones included: the columns they read are named in the
    call (file 20 §1)."""
    return [i for e in entries for o in ([_distinguish(state, e)] if e.candidates else e.options) for i in o.items]


def _advance(state) -> dict:
    """«Advance»: the families the next stage opens (`menu` on the state with the next stage) and what is done there
    (file 18, point 5)."""
    following = copy.copy(state)
    following.stage = NEXT[state.stage]
    names = [T.FAMILY[e.family] for e in menu(following) if available(e)]
    return {"opens in the next stage": names, "next stage": T.MENU_TEXT[f"advance.{state.stage}"]}


def view(found: Offer, state) -> list[dict]:
    """The menu as the model reads it (`choice.payload`, file 20 §2): for every family that can run, its parameters,
    each distinct configuration described once (`_operations`, the values of the parameters as `{name}`) and the
    admitted options, each with its parameters and the number of its configuration; then the decisions offered,
    «advance» with what the next stage opens. Nothing done or covered is listed here (`history`)."""
    out = []
    for e in found.entries:
        row: dict = {"action": e.family, "name": e.label,
                     "parameters": ({p: T.MENU_TEXT[f"parameter.{p}"] for p in PARAMETERS[e.family]}
                                    if PARAMETERS[e.family] else T.MENU_TEXT["no_parameters"])}
        configs: list[dict] = []
        options = []
        if e.candidates:
            configs.append({"configuration": 1, **_operations(state, _distinguish(state, e))})
            row |= {"candidate columns": list(e.candidates), "choose at least": 2}
            options.append({"parameters": {"columns": T.MENU_TEXT["distinguish"]}, "configuration": 1})
        for o in e.options:
            if not o.items:
                continue
            config = _abstract(_operations(state, o), o.params)
            number = next((c["configuration"] for c in configs
                           if {k: v for k, v in c.items() if k != "configuration"} == config), None)
            if number is None:
                number = len(configs) + 1
                configs.append({"configuration": number, **config})
            options.append({"parameters": o.params, "configuration": number})
        row |= {"configurations": configs, "options": options}
        if any(PLACEHOLDER.search(json.dumps(c)) for c in configs):
            row["note"] = T.MENU_TEXT["configuration"]
        if e.family == "usability":
            row["columns not offered"] = T.MENU_TEXT["usability.measure" if state.stage == "measure" else "no_role"]
        out.append(row)
    for decision in found.words:
        out.append({"action": decision, "name": T.FAMILY[decision]}
                   | (_advance(state) if decision == "advance" and state.stage in NEXT else {}))
    return out


# --- a group of actions (file 16 §5.1, §2; file 18, part 3) -------------------------------------------------------------

@dataclass(frozen=True)
class Chosen:
    family: str
    params: dict
    items: tuple[Item, ...] = ()
    added: dict = field(default_factory=dict)
    why: dict = field(default_factory=dict)


@dataclass
class Review:
    """The review of a choice: the chosen actions (none when a problem refuses the group), a problem per wrong action
    or for the whole group (key of `texts.PROBLEM` with its details), the parameters of each action as recorded (the
    option's, with their type, when one matches; otherwise as written)."""
    chosen: list[Chosen]
    problems: list[dict]
    params: list[dict]

    @property
    def key(self) -> str | None:
        return self.problems[0]["problem"] if self.problems else None


def _value(value, text) -> bool:
    """A value of an option against what the model wrote: the value itself, as written, or the same number."""
    if isinstance(text, (dict, list)):
        return False
    if type(value) is type(text) and value == text:
        return True
    if str(value) == str(text) and isinstance(text, str):
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)) or isinstance(text, bool):
        return False
    try:
        return float(text) == float(value)
    except (TypeError, ValueError):
        return False


def _fits(params: dict, given: dict) -> bool:
    """The parameters of an option against those written (file 13, row 12): every value read as the option's own; a
    pair of groups in either order."""
    if set(params) != set(given):
        return False
    for k in params:
        if k in LISTS:
            if not isinstance(given[k], list) or not any(
                    len(params[k]) == len(order) and all(map(_value, params[k], order))
                    for order in permutations(given[k])):
                return False
        elif not _value(params[k], given[k]):
            return False
    return True


def given_params(action: dict) -> dict:
    """The parameters of an action as written, without its name, question and motive; an empty field ("", [], None)
    counts as not given (file 18, point 10)."""
    return {k: v for k, v in action.items() if k not in ("action", "question", "motive")
            and v is not None and v != "" and v != []}


def review(state: State, choices: list) -> Review:
    """One decision of the stage alone, or from one to five actions all in the menu with admitted parameters and
    distinct calculations; otherwise no part of the group (file 16 §5.1, §2). Every wrong action gets its own problem
    (file 18, point 11): not in the menu, a parameter not admitted with the alternatives, already done with the key of
    its result, covered by another action, ambiguous, repeated; a decision with actions is refused."""
    if not isinstance(choices, list) or not 1 <= len(choices) <= MAX_ACTIONS:
        return Review([], [{"problem": "count"}], [])
    if not all(isinstance(c, dict) and isinstance(c.get("action"), str) for c in choices):
        bad = [k for k, c in enumerate(choices, 1) if not (isinstance(c, dict) and isinstance(c.get("action"), str))]
        return Review([], [{"position": k, "action": None, "problem": "form"} for k in bad], [])
    params = [given_params(c) for c in choices]
    entries = {e.family: e for e in menu(state, exhausted=True)}
    if any(c["action"] in DECISIONS[state.stage] for c in choices):
        decision = choices[0]["action"]
        if len(choices) > 1 or params[0]:
            return Review([], [{"problem": "decision", "decision": next(c["action"] for c in choices
                                                                       if c["action"] in DECISIONS[state.stage]),
                                "actions given": len(choices)}], params)
        return (Review([Chosen(decision, {})], [], params) if decision in entries else
                Review([], [{"position": 1, "action": decision, "problem": "not_in_menu"}], params))
    chosen, problems, identities, recorded = [], [], [], []
    for k, (c, given) in enumerate(zip(choices, params), 1):
        name, entry = c["action"], entries.get(c["action"])
        found, problem = _match(state, name, entry, given, entries)
        recorded.append(dict(found.params) if found is not None else given)
        if problem is not None:
            problems.append({"position": k, "action": name, **problem})
            continue
        data = _with(state.data, found.added)
        ids = [identity(i, data, state.name) for i in leading(found.items)]
        twin = next((j for j, other in identities if set(other) & set(ids)), None)
        if twin is not None:
            problems.append({"position": k, "action": name, "problem": "repeated", "same calculation as": twin})
            continue
        identities.append((k, ids))
        chosen.append(Chosen(entry.family, dict(found.params), found.items, found.added, found.why))
    return Review([] if problems else chosen, problems, recorded)


def _match(state: State, name: str, entry: Entry | None, given: dict, entries: dict) -> tuple[Option | None, dict | None]:
    """The option of the menu an action names, or its problem (file 18, point 10)."""
    if entry is None or name not in PARAMETERS:
        return None, {"problem": "not_in_menu", "actions of this stage": [f for f, e in entries.items()
                                                                          if f in PARAMETERS and available(e)]}
    admitted = PARAMETERS[name]
    extra = [p for p in given if p not in admitted]
    if extra:
        return None, ({"problem": "parameters", "parameters not admitted": extra, "detail": T.PROBLEM["no_parameters"]}
                      if not admitted else {"problem": "parameters", "parameters not admitted": extra,
                                            "admitted": list(admitted)})
    if name == "distinguish":
        return _columns(state, entry, given)
    matches = [o for o in entry.options if _fits(o.params, given)]
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1:
        return None, {"problem": "ambiguous", "matching options": [o.params for o in matches]}
    finished = next(((p, k) for p, k in entry.done if _fits(p, given)), None)
    if finished is not None:
        return None, {"problem": "done", "result": finished[1]}
    covered = next(((p, f, k) for p, f, k in entry.covered if _fits(p, given)), None)
    if covered is not None:
        return None, {"problem": "covered", "covered by": covered[1], **({"result": covered[2]} if covered[2] else {})}
    same = [o.params for o in entry.options if "column" in given and _value(o.params.get("column"), given["column"])]
    return None, {"problem": "parameters", "admitted": same or [o.params for o in entry.options]}


def _columns(state: State, entry: Entry, given: dict) -> tuple[Option | None, dict | None]:
    """«Distinguish»: at least two distinct candidate columns, written as the candidates are."""
    names = given.get("columns")
    if (not isinstance(names, list) or len(names) < 2 or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names) or not set(names) <= set(entry.candidates)):
        return None, {"problem": "parameters", "admitted": {"columns": list(entry.candidates), "choose at least": 2}}
    finished = next((k for p, k in entry.done if set(p["columns"]) == set(names)), None)
    if finished is not None:
        return None, {"problem": "done", "result": finished}
    b = Builder(state.sheet, state.data)
    option = Option({"columns": list(names)}, tuple(b.multiple(list(names))), b.added, b.why)
    if not _fresh(option, state, done(state)):
        return None, {"problem": "done", "result": result_of(option, state)}
    return option, None


def check(state: State, choices: list) -> tuple[list[Chosen], str | None]:
    """`review` as a pair: the chosen actions, or the key of `texts.REFUSED` of the first problem."""
    found = review(state, choices)
    return found.chosen, found.key


def read(state: State, item: Item) -> Closed:
    """«Examine the diagnostics»: the reading of a result already computed, no new calculation."""
    source = next(c for c in state.closed if c.item.key == item.part and c.done)
    return Closed(item, True, result={"diagnostics": diagnostics(source)})
