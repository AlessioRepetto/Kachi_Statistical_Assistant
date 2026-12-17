"""The delivery (06 §6; 08 §5; file 17, step B «Consegna dal registro»): Python composes the lines from the register of
the cycle, one per closed action, written from the same fields the model receives (`facts`), in the order of 06 §6
with the points of file 17; the model writes only `answer` and `hypotheses`, Python checks them, and the Python lines
reach the person's language through `app_texts.localized`, the model's own texts kept as they are. Every line has a
stable identifier, used by the tests."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agent.app_texts import localized
from src.agent.conversation import with_known_language
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.run import (ALPHA, COUNTED, PARTIAL_ENDINGS, TESTED, Closed, Outcome, Project, coefficient,
                                      exploratory, metrics, no_direction, read_outcomes, rows, terms, tukey_pairs)
from src.agent.dmaic_auto.worklist import Builder, Item, p_samples
from src.agent.llm_factory import invoke_structured
from src.agent.manual_results import written_numbers

SHIELDED = re.compile(r"`[^`]+`|«[^»]+»")
BEYOND = "Point beyond control limits"  # the rule of the points beyond the limits in the charts' violations
CHARTS = ("time_chart", "second_chart")
CONFIDENCE = round(100 * (1 - ALPHA))  # the intervals of the tools, called with alpha 0.05: the «95%» of the lines
NO_INTERVAL = {"interval available": False}  # an estimate with no method for its interval here (06 §5.3)
CENTRAL_LIMIT = 30  # course 03a §2: from 30 values the mean of a count is read with the t interval


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    mechanism: str
    alternative: str
    observation: str


class ModelPart(BaseModel):
    """The two parts of the delivery the model writes."""
    model_config = ConfigDict(extra="forbid")

    answer: str
    hypotheses: list[Hypothesis]


@dataclass
class Delivery:
    lines: list[tuple[str, str]]  # (identifier, text): Python's in English, the model's in the person's language
    text: str = ""  # what the person reads, in their language
    log: list[str] = field(default_factory=list)


def num(x: Any) -> str:
    x = float(x)
    if x.is_integer() and abs(x) >= 1:
        return str(int(x))
    return f"{x:.1f}" if abs(x) >= 100 else f"{x:.2f}" if abs(x) >= 1 else f"{x:.3g}"


def points(x: float) -> str:
    return f"{100 * x:.2f}"


def pct(x: float) -> str:
    return f"{points(x)}%"


def pval(p: float) -> str:
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.2g}"


def thr(x: float) -> str:
    return f"{x:.2g}"


def cols(names) -> str:
    return ", ".join(f"`{n}`" for n in names)


def interval(f: dict, suffix: str = "", unit: str = "", missing: str = "") -> str:
    """The 95% interval of a line, from the same fields the model receives; `missing` when the fields say that no
    interval is available, empty when the item has none."""
    low, high = f.get(f"interval_low{suffix}"), f.get(f"interval_high{suffix}")
    if low is None:
        return missing if f.get("interval available") is False else ""
    return T.WHAT["interval"].format(lo=f"{low}{unit}", hi=f"{high}{unit}")


def p_text(value) -> str:
    """A p-value field (`_value`) as the lines write it, «p = 0.003» or «p < 0.0001»."""
    if value is None:
        return T.WHAT["p.none"]
    return f"p {value}" if str(value).startswith("<") else f"p = {value}"


def numeric_level(form: str, f: dict) -> str:
    """A level line of a numeric measure (the starting level, the level after), from the fields the model receives."""
    median = f["median"] + (" " + T.WHAT["no_interval.median"] if f.get("median interval available") is False else "")
    return form.format(y=f["column"], mean=f["mean"], median=median, std=f["standard_deviation"], n=f["values"],
                       interval=interval(f, missing=T.WHAT["no_interval.few_values"]))


def groups_text(groups: list[dict]) -> str:
    """The groups of an exploration as the fields give them (`groups_of`): shares with events and units, standard
    deviations or means with their counts."""
    if not groups:
        return ""
    if "share_percent" in groups[0]:
        return ", ".join(T.WHAT["share_group"].format(g=f"`{g['group']}`", share=f"{g['share_percent']}%",
                                                      x=g["events"], n=g["units"]) for g in groups)
    form, key = ((T.WHAT["std_group"], "standard_deviation") if "standard_deviation" in groups[0]
                 else (T.WHAT["location_group"], "mean"))
    return ", ".join(form.format(g=f"`{g['group']}`", v=g[key], n=g["values"]) for g in groups)


def outcome_of(f: dict) -> str:
    """The outcome of a test read from its fields (`test_fields`)."""
    return ("contradicted" if f.get("goes against the person's expectation") else
            "supported" if f.get("difference confirmed by the test") else "not_confirmed")


def test_line(project: Project, item: Item, f: dict) -> tuple[str, str]:
    """The line of a test, written from the fields the model receives (`facts`); an exploratory test says so (user
    decision 9 of file 16)."""
    s, tool = project.sheet, item.tool
    event, stat = f"`{s.measure_col}` = {s.event}", "median" if tool == "mann_whitney_test" else "mean"
    groups, ranks = f.get("groups", []), T.WHAT["no_interval.ranks"]
    difference = (T.WHAT["location_difference"].format(diff=f["difference"]) + interval(f, missing=ranks)
                  if "difference" in f else "")
    if "slope" in f:
        what = T.WHAT["regression"].format(y=s.measure_col, col=item.column, slope=f["slope"], interval=interval(f),
                                           r2=f["r_squared"])
    elif tool == "two_proportion_test_dataset":
        what = T.WHAT["share"].format(event=event, groups=", ".join(T.WHAT["share_group"].format(
            g=f"`{g['group']}`", share=f"{g['share_percent']}%", x=g["events"], n=g["units"]) for g in groups))
        what += T.WHAT["difference"].format(diff=f["difference_percentage_points"]) + interval(f, "_percentage_points")
    elif tool == "one_proportion_test_dataset":
        what = T.WHAT["share_reference"].format(event=event, share=f"{f['share_percent']}%", x=f["events"],
                                                n=f["units"], interval=interval(f, "_percent", "%"), diff=f[
                                                    "difference_percentage_points"], ref=f"{f['reference_percent']}%")
    elif tool == "one_sample_ttest":  # the interval of the mean (course 03a §4.2), next to the mean
        what = T.WHAT["reference"].format(y=s.measure_col, v=f["mean"], interval=interval(f), n=f["values"],
                                          ref=f["reference"], diff=f["difference"])
    elif tool == "paired_ttest":
        what = T.WHAT["pairs"].format(n=f["pairs"], before=s.pairs[0], after=s.pairs[1], mb=f["mean_before"],
                                      ma=f["mean_after"], diff=f["difference_after_minus_before"]) + interval(f)
    elif tool == "wilcoxon_test":
        what = T.WHAT["pairs_ranks"].format(n=f["pairs"], diff=f["median_difference_after_minus_before"]) + interval(
            f, missing=ranks)
    elif s.measure_type == "yes_no":
        what = T.WHAT["yes_no_x"].format(stat=stat, col=item.column, event=event, a=groups[0][stat], b=groups[1][stat],
                                         na=groups[0]["values"], nb=groups[1]["values"], diff=difference)
    else:
        what = T.WHAT["location"].format(stat=stat, y=s.measure_col, groups=", ".join(T.WHAT["location_group"].format(
            g=f"`{g['group']}`", v=g[stat], n=g["values"]) for g in groups)) + difference
    text = T.LINES["test"].format(col=item.column, what=what, test=T.TEST_NAME[tool], why=T.WHY[item.reason],
                                  p=p_text(f["p_value"]), thr="5%" if item.kind == "comparison" else f["threshold"],
                                  outcome=T.OUTCOME[outcome_of(f)])
    return ("compare" if item.kind == "comparison" else item.key), text + (
        " " + T.WHAT["exploratory"] if f.get("exploratory") else "")


def tukey_line(item: Item, f: dict) -> tuple[str, str]:
    """Decision 2: the pairs of groups of the ANOVA that differ at the threshold of the item, from its fields."""
    pairs = ", ".join(T.WHAT["tukey_pair"].format(a=r["group"], b=r["other_group"], diff=r["mean_other_minus_group"],
                                                  interval=interval(r), p=p_text(r["adjusted_p_value"]))
                      for r in f.get("pairs_that_differ", []))
    form = T.LINES["tukey"] if pairs else T.LINES["tukey.none"]
    return f"tukey:{item.column}", form.format(col=item.column, thr=f["threshold"], pairs=pairs)


def _mix(project: Project, sample_col: str) -> str:
    """06 §4.2: which strata each sample of the p chart puts together (group columns, more than one value in the
    typical sample)."""
    data, parts = project.data, []
    for name in project.sheet.role_columns("cause"):
        values = data[name].dropna()
        if values.nunique() > 10 or (pd.api.types.is_numeric_dtype(values) and values.nunique() > 2):
            continue
        typical = int(data.groupby(sample_col)[name].nunique().median())
        if typical > 1:
            parts.append(f"{typical} values of `{name}`")
    return ", ".join(parts)


def _not_possible(c: Closed, f: dict) -> str:
    """A test closed before the calculation (a rule of 06) or refused by the gates, with what the exploration of its
    column saw (the groups of its fields, `_untested`)."""
    text = (T.LINES["not_possible"].format(col=c.item.column, reason=T.NOT_POSSIBLE[c.item.not_possible])
            if c.item.not_possible else T.LINES["refused"].format(col=c.item.column, reason=c.reason))
    described = groups_text(f.get("groups") or [])
    return f"{text.rstrip('.')}; {described}." if described else text


def limits_text(sheet, fill=str.format, specs: tuple | None = None) -> str:
    """The specification limits with the column each was read from (decision 5); `fill` writes each fragment (the
    page passes its translations, `screen.say`); `specs`: the values of the fields of the capability (the delivery)."""
    return ", ".join(fill(T.WHAT[f"spec_{side}"], v=num(v)) + (" " + fill(T.WHAT["spec_from"], col=c) if c else "")
                     for side, v, c in zip(("lower", "upper"), specs or sheet.specs, sheet.spec_columns)
                     if v is not None)


def rejected(result: dict | None) -> bool | None:
    """The normality check (Anderson-Darling) at 5%, from its result."""
    return next((r["reject_normality"] for r in rows(result, "anderson_levels") if r["significance_level_pct"] == 5.0),
                None)


def stability(project: Project, charts) -> str:
    """02 §2: the stability the capability needs, as the charts over time of the measure found it (correction 3 of
    file 15), written as a line."""
    return T.LINES[f"stability.{stability_key(project, charts)}"]


def stability_key(project: Project, charts) -> str:
    """No order, no chart, signals, no signal («none»), or only some charts possible («partial»)."""
    if not project.sheet.order_col:
        return "no_order"
    charts = [c for c in charts if c.item.tool != "p_chart"]
    done = [c for c in charts if c.done]
    if not done:
        return "no_chart"
    if any(metrics(c.result).get("violations_total") for c in done):
        return "signals"
    return "none" if {c.item.column for c in done} == {c.item.column for c in charts} else "partial"


def date_columns(project: Project, columns: list[str]) -> list[str]:
    """The file's date columns, when none is confirmed as the time order (correction 3 of file 15)."""
    data = project.data
    return [c for c in columns if data is not None and c in data.columns
            and pd.api.types.is_datetime64_any_dtype(data[c])] if not project.sheet.order_col else []


def residuals(project: Project, names: list[str]) -> str:
    """What the residuals of each supported regression show, from the tool's own reading (correction 3 of file 15)."""
    out = []
    for o in project.outcomes:
        if o.column in names and o.tool == "simple_linear_regression":
            m = metrics(o.result)
            bend, fan = m.get("residual_bend"), m.get("residual_fan")
            key = ("unread" if bend is None or fan is None else "bend_fan" if bend and fan else "bend" if bend
                   else "fan" if fan else "fine")
            out.append(T.WHAT[f"residuals.{key}"].format(col=o.column))
    return "; ".join(out)


def toward(project: Project, o: Outcome) -> bool:
    """06 §5.2: goal «toward a value» with a group expected worse among the groups compared: «supported» says only
    that the groups differ (never with a reference or pairs, §34)."""
    return o.kind == "comparison" and o.outcome == "supported" and project.sheet.direction == "toward" \
        and project.sheet.worse_group is not None and o.column == project.sheet.comparison_col


def ranks_unread(project: Project, o: Outcome) -> bool:
    """06 §5.2: the person's comparison by a rank test whose medians show no direction, with an expectation on the
    direction: «supported» says only that the values differ, as with «toward a value»."""
    s = project.sheet
    expected = s.direction in ("lower", "higher") and (o.tool == "wilcoxon_test" or s.worse_group is not None)
    return (o.kind == "comparison" and o.outcome == "supported" and expected and no_direction(o.item, o.result)
            and not toward(project, o))


def direction_unsaid(project: Project, o: Outcome) -> bool:
    """06 §5.2: a group expected worse but no direction said by the person: «supported» says only that the groups
    differ, as with «toward a value»."""
    s = project.sheet
    return (o.kind == "comparison" and o.outcome == "supported" and s.direction == "unsaid"
            and s.worse_group is not None and o.column == s.comparison_col)


def direction_unread(project: Project, o: Outcome) -> bool:
    """The three cases where the test does not read which group is worse."""
    return toward(project, o) or ranks_unread(project, o) or direction_unsaid(project, o)


# --- the register read for the delivery (file 17, step B) -------------------------------------------------------------

def asked_comparison(sheet) -> bool:
    return bool(sheet.comparison_col or sheet.pairs or sheet.reference_value is not None)


def comparison_open(project: Project) -> bool:
    """The person asked a comparison and no action of the comparison closed: the work ended before it (file 16 §5.1
    §6, «chiusura fedele»). Not when Define or the measure stopped the work: their own lines say why."""
    return (asked_comparison(project.sheet) and not project.worklist.define_missing and not project.stop
            and not any(c.item.kind == "comparison" for c in project.closed))


def examined(project: Project, column: str) -> bool:
    """A closed action read the column: its exploration, a test of it or of a pair of its groups (also not possible),
    or the multiple regression with it among the candidates."""
    return any((c.item.kind in ("explore", "comparison", "cause") and c.item.column == column)
               or (c.item.kind == "multiple" and column in (c.item.column or "").split(",")) for c in project.closed)


def not_examined(project: Project) -> list[str]:
    """Decided by the user (file 16 §5.1 §7): the confirmed possible causes that no closed action read, so that «not
    examined» is never read as «no effect»."""
    if project.worklist.define_missing or project.stop:
        return []
    return [c for c in project.sheet.role_columns("cause") if not examined(project, c)]


def builder(project: Project) -> Builder | None:
    return None if project.worklist.define_missing else Builder(project.sheet, project.data)


def _tag(item: Item) -> str:
    """The column of a whole-column test, otherwise the item's key (a pair of groups, a pair of periods)."""
    return item.column if item.kind == "cause" and not item.part else item.key


def python_lines(project: Project, columns: list[str]) -> list[tuple[str, str]]:
    """The Python lines in the order of 06 §6 with the points of file 17, step B: every closed action with its line,
    results looked for by the identity of their calculation, then how the work went."""
    s, wl, out = project.sheet, project.worklist, []
    add = lambda key, text: out.append((key, text))  # noqa: E731
    solution = s.solution and " ".join((T.LINES["solution"].format(text=s.solution),
                                        T.LINES["solution.define" if wl.define_missing else "solution.verify"]))
    if wl.define_missing:
        add("head.define", T.HEAD["define"])
        out += [("solution", solution)] if solution else []
        for key in wl.define_missing:
            add(f"s:{key}", T.SUGGEST[key])
        return out + path_lines(project, counts=False)
    written = {id(c): line_of(project, c) for c in project.closed}
    lines = lambda c: written[id(c)]  # noqa: E731
    by = lambda *kinds: [c for c in project.closed if c.item.kind in kinds]  # noqa: E731
    outcomes = {o.item.key: o for o in project.outcomes}
    b, analyzed = builder(project), not project.stop
    compared = next(iter(by("comparison")), None)
    comparison = outcomes.get(compared.item.key) if compared is not None else None
    anova = comparison is not None and comparison.tool == "one_way_anova"
    counted = sorted((o for o in project.outcomes if o.kind in COUNTED), key=lambda o: o.p)
    not_done = [c for c in by("comparison", "cause", "period") if not c.done]
    charts = by(*CHARTS)
    # 1. the answer to the person's question
    add("head.answer", T.HEAD["answer"])
    if compared is not None:
        first, *rest = lines(compared)
        out.append(first)
        if comparison is not None:
            if comparison.tool in ("mann_whitney_test", "wilcoxon_test"):
                add("rank_note", T.LINES["rank_note"])
            if comparison.tool == "paired_ttest":
                add("app_method", T.LINES["app_method"])
            out += rest + ([("tukey_note", T.LINES["tukey_note"])] if anova else [])
            if toward(project, comparison):
                add("toward_value", T.LINES["toward_value"].format(col=comparison.column, group=s.worse_group))
            elif ranks_unread(project, comparison):
                add("ranks_direction", T.LINES["ranks_direction"].format(col=comparison.column))
            elif direction_unsaid(project, comparison):
                add("direction_unsaid", T.LINES["direction_unsaid"].format(col=comparison.column, group=s.worse_group))
    elif comparison_open(project):
        add("compare.open", T.LINES["compare.open"])
    if s.pairs and any(c.item.kind == "chart" and c.item.column == s.pairs[0] and c.done for c in project.closed):
        add("pairs.scatter", T.LINES["pairs.scatter"].format(before=s.pairs[0], after=s.pairs[1]))
    if analyzed and s.role_columns("cause") and not asked_comparison(s):
        add("no_comparison", T.LINES["no_comparison"])
    # 2. level and target
    add("head.level", T.HEAD["level"])
    for c in by("profile", "usability"):
        out += lines(c)
    if project.stop:
        add(f"stop.{project.stop}", T.LINES[f"stop.{project.stop}"].format(y=s.measure_col))
    found = [project.found(i) for i in b.level()] if b is not None else []
    if found and found[0] is not None:
        out += line_of(project, found[0])
    elif not project.stop:
        add("level.none", T.LINES["level.none"])
    if len(found) > 1 and found[1] is not None:  # for pairs, next to the starting level
        out += line_of(project, found[1])
    if s.pairs and found and found[0] is not None:
        before, after = (project.data[c].notna() for c in s.pairs)
        add("pairs.discarded", T.LINES["pairs.discarded"].format(n=facts(project, found[0])["values"],
                                                                 k=int((before ^ after).sum())))
    add("target", T.LINES["target"].format(target=s.target) if s.target else T.LINES["target.none"])
    if project.stop and solution:  # past Define but stopped in Measure: point 4 has only this line
        add("solution", solution)
    for c in by("shape"):
        out += lines(c)
    # 3. the possible causes: tests, pairs of groups, periods, not possible, explorations, the other analyses
    results = []
    if counted:
        results.append(("threshold", T.LINES["threshold"].format(k=len(counted), thr=thr(ALPHA / len(counted)))))
    of = {c.item.key: c for c in project.closed}
    first_supported = lambda tests: sorted(tests, key=lambda o: o.outcome != "supported")  # noqa: E731
    for o in first_supported([o for o in counted if o.kind == "cause" and not o.item.part]):
        results += lines(of[o.item.key])
    if not anova and any(o.tool == "one_way_anova" for o in counted):
        results.append(("tukey_note", T.LINES["tukey_note"]))
    between = list(dict.fromkeys(o.column for o in counted if o.threshold <= o.p < ALPHA))
    if between:
        results.append(("threshold.between", T.LINES["threshold.between"].format(
            cols=cols(between), k=len(counted), thr=thr(ALPHA / len(counted)))))
    for o in first_supported([o for o in counted if o.kind == "cause" and o.item.part]):
        results += lines(of[o.item.key])
    for o in first_supported([o for o in counted if o.kind == "period"]):
        results += lines(of[o.item.key])
    for c in by("cause", "period"):
        if not c.done or c.item.key not in outcomes:
            results += lines(c)
    for c in by("explore", "pareto", "time_line", "chart", "multiple", "diagnostics"):
        results += lines(c)
    missing = not_examined(project)
    if missing:
        results.append(("not_examined", T.LINES["not_examined"].format(cols=cols(missing))))
    if s.measure_type == "yes_no" and by("explore"):
        results.append(("share_limit", T.LINES["share_limit"]))
    if analyzed and results:
        out += [("head.results", T.HEAD["results"]), *results]
    if analyzed:
        # 4. the person's explanation and the fixed sentence on the cause
        add("head.cause", T.HEAD["cause"])
        if s.cause_text:
            add("cause.status", _explanation(project, not_done))
        if solution:
            add("solution", solution)
        add("fixed_cause", T.LINES["fixed_cause"])
    # 5. limits
    add("head.limits", T.HEAD["limits"])
    if s.reliability == "not_verified":
        add("unverified", T.LINES["unverified"])
    dates = date_columns(project, columns)
    if dates:
        add("order_unconfirmed", T.LINES["order_unconfirmed"].format(cols=cols(dates)))
    elif not s.order_col:
        add("no_order", T.LINES["no_order"])
    for c in sorted(charts, key=lambda c: c.item.tool != "p_chart"):
        out += lines(c)
    if any(c.done and c.item.tool == "c_chart" for c in charts):
        add("cchart.runs", T.LINES["cchart.runs"])
    for c in by("normality", "capability"):
        out += lines(c)
    capable = [facts(project, c) for c in by("capability") if c.done]
    nonnormal = any(f.get("normal distribution rejected at 5%") for f in capable)
    if s.pairs and analyzed and s.role_columns("cause"):
        add("pairs.causes", T.LINES["pairs.causes"].format(col=s.pairs[0]))
    if s.change:
        add("change", T.LINES["change"].format(text=s.change))
    # 6. the suggestion of every point touched
    add("head.suggestions", T.HEAD["suggestions"])
    out += suggestions(project, comparison, counted, not_done, charts, nonnormal, dates)
    if project.ending == "technical":
        add("s:technical", T.SUGGEST["technical"])
    # 7. columns not used and methods not available
    add("head.unused", T.HEAD["unused"])
    unused = [c for c in columns if s.columns.get(c) is None
              or s.columns[c].role in ("identifier", "not_used", "part_of_measure")]
    add("unused", T.LINES["unused"].format(k=len(unused), cols=cols(unused)) if unused else T.LINES["unused.none"])
    methods = list(dict.fromkeys(T.MISSING_METHOD[c.item.not_possible] for c in not_done + charts
                                 if c.item.not_possible in T.MISSING_METHOD))
    if s.reliability != "adequate" or s.inadequate_part:
        methods.append(T.METHOD["attribute_agreement" if s.measure_type == "yes_no" else "gage_rr"])
    if analyzed and s.measure_type == "yes_no" and len(s.role_columns("cause")) > 1:
        methods.append(T.METHOD["logistic"])
    if any(c.item.tool == "p_chart" and c.item.not_possible == "few_events" for c in charts):
        methods.append(T.METHOD["rare_events"])
    if any(c.done for c in charts):
        methods.append(T.METHOD["runs"])
    if nonnormal:
        methods.append(T.METHOD["transformation"])
    if methods:
        add("methods", T.LINES["methods"].format(methods="; ".join(methods)))
    if analyzed and len(s.role_columns("cause")) > 1:
        add("interaction", T.LINES["interaction"])
    # 8. how the work went
    return out + path_lines(project)


def _explanation(project: Project, not_done: list[Closed], partial: bool = False) -> str:
    """06 §5.3: the person's explanation always comes back, with what the data say on the column that records it, or
    why they say nothing (file 16 §5.1 §1). In a partial delivery (file 18, part 3) also when the measure stopped the
    work, or when the work stopped before the column was examined."""
    s = project.sheet
    if partial and project.stop:
        return T.LINES["cause.measure_stops"].format(text=s.cause_text)
    found = [o for o in project.outcomes if o.column == s.cause_col]
    o = next((o for o in found if not o.item.part), next(iter(found), None))
    refused = next((c for c in not_done if c.item.column == s.cause_col), None)
    if o is not None:
        return T.LINES["cause.status"].format(text=s.cause_text, col=o.column, status=T.OUTCOME[o.outcome])
    if refused is not None:  # the column is there: the reason of the results
        return T.LINES["cause.not_possible"].format(text=s.cause_text, col=s.cause_col, reason=T.NOT_POSSIBLE.get(
            refused.item.not_possible, refused.reason))
    if not s.cause_col:
        return T.LINES["cause.untestable"].format(text=s.cause_text)
    return T.LINES["cause.examined" if examined(project, s.cause_col) else "cause.stopped" if partial
                   else "cause.not_examined"].format(text=s.cause_text, col=s.cause_col)


def suggestions(project: Project, comparison, causes, not_possible, charts, nonnormal: bool,
                dates: list[str] = ()) -> list[tuple[str, str]]:
    """The tables «Fine del lavoro» of 06 §§3-5 and the small trial of 6.2, for every point touched."""
    s, out = project.sheet, []
    by = lambda outcome: list(dict.fromkeys(o.column for o in causes if o.outcome == outcome))  # noqa: E731
    supported = by("supported")
    if project.stop:
        text = (T.SUGGEST["inadequate_part"].format(text=s.inadequate_part) if project.stop == "inadequate"
                and s.inadequate_part else T.SUGGEST[project.stop])
        out.append((f"s:{project.stop}", text))
    else:
        if comparison is not None:
            out.append(("s:comparison", T.SUGGEST[comparison.outcome].format(cols=f"`{comparison.column}`")))
        regressions = list(dict.fromkeys(o.column for o in causes if o.outcome == "supported"
                                         and o.tool == "simple_linear_regression"))
        for key, names in (("supported", supported), ("regression", regressions), ("not_confirmed", by(
                "not_confirmed")), ("not_possible", list(dict.fromkeys(c.item.column for c in not_possible)))):
            if names:
                out.append((f"s:{key}", T.SUGGEST[key].format(cols=cols(names), residuals=residuals(project, names))))
        others = [c for c in supported if comparison is not None and c != comparison.column]
        if others and comparison.column == s.comparison_col and comparison.outcome != "not_confirmed":  # groups only
            out.append(("s:confounding", T.SUGGEST["confounding"].format(cols=cols(others))))
        lead = [comparison.column] if comparison is not None and comparison.outcome == "supported" else []
        for name in dict.fromkeys(lead + supported):
            if s.columns.get(name) is not None and s.columns[name].modifiable:
                out.append((f"trial:{name}", T.SUGGEST["trial"].format(col=name)))
        if any(c.item.kind == "pareto" and c.done for c in project.closed):
            out.append(("s:pareto", T.SUGGEST["pareto"]))
        if not s.role_columns("cause"):
            out.append(("s:no_causes", T.SUGGEST["no_causes"]))
        for key in ("few_events", "rare_counts"):
            if any(c.item.not_possible == key for c in charts):
                out.append((f"s:{key}", T.SUGGEST[key]))
        if nonnormal:
            out.append(("s:nonnormal", T.SUGGEST["nonnormal"]))
    if s.change:
        out.append(("s:change", T.SUGGEST["change"]))
    if s.reliability == "not_verified":
        out.append(("s:unverified", T.SUGGEST["unverified"]))
    if dates:
        out.append(("s:order_unconfirmed", T.SUGGEST["order_unconfirmed"].format(cols=cols(dates))))
    elif not s.order_col:
        out.append(("s:no_order", T.SUGGEST["no_order"]))
    if not s.target:
        out.append(("s:target_unknown", T.SUGGEST["target_unknown"]))
    return out


# --- how the work went (file 17, step B; decision 3 of §4) -------------------------------------------------------------

def _state(c: Closed) -> str:
    return "done" if c.done else "not_possible" if c.item.not_possible else "refused"


def _what(project: Project, k: int, choice) -> str:
    """What a choice call decided and what happened to each item of its actions."""
    if choice.refused == "unreadable":
        return T.PATH["unreadable"]
    if choice.refused:
        return T.PATH["refused"].format(reason=T.PATH_REFUSED[choice.refused])
    if choice.decision != "run":
        return T.PATH[f"decision.{choice.decision}"]
    items = ([(c.item, _state(c)) for c in project.closed if c.chosen_in == k]
             + [(i, "not_run") for i, chosen_in in project.pending if chosen_in == k])
    return T.PATH["run"].format(items="; ".join(T.PATH["item"].format(name=item_name(i), state=T.PATH[f"state.{st}"])
                                                for i, st in items))


def own_texts(choice) -> str:
    """The model's texts of a choice that passed the checks (`choice._checked`), in the person's language: never
    translated (file 13, rows 5-6, 14, 23)."""
    found = [t for a in choice.actions for t in (a.get("question"), a.get("motive"))] + [choice.reason]
    return " ".join(t.strip() for t in found if t and t.strip())


def path_lines(project: Project, counts: bool = True) -> list[tuple[str, str]]:
    """A line per choice call, the model's own texts of that choice as a paragraph of their own (identifier «model.»,
    like every text the model writes), how the work ended and the counts of the register (file 16 §5.1 §5)."""
    out = [("head.path", T.PATH["head"])]
    for k, choice in enumerate(project.choices):
        out.append((f"path:{k + 1}", T.PATH["choice"].format(k=k + 1, stage=STAGE[choice.stage],
                                                             what=_what(project, k, choice))))
        texts = own_texts(choice)
        if texts:
            out.append((f"model.path:{k + 1}", texts))
    if project.ending:
        out.append(("path.ending", T.PATH[f"ending.{project.ending}"].format(stage=STAGE[project.stage],
                                                                             budget=project.budget)))
    if counts:
        chosen = [c for c in project.closed if c.chosen_in is not None]
        out.append(("path.counts", T.PATH["counts"].format(
            used=project.used, budget=project.budget, actions=sum(c.done for c in chosen),
            calculations=sum(bool(c.item.tool) and not c.item.not_possible for c in project.closed))))
    return out


def _value(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.2g}"


def _figures(project: Project, o: Outcome) -> dict:
    """The numbers of a test as separate fields, without English sentences (08 §5; file 13, rows 1 and 4)."""
    s, m, tool = project.sheet, metrics(o.result), o.tool
    stat = "median" if tool == "mann_whitney_test" else "mean"
    if tool == "two_proportion_test_dataset":
        return {"groups": [{"group": r["group"], "share_percent": points(r["proportion"]),
                            "events": r["successes"], "units": r["nobs"]} for r in rows(o.result, "counts")],
                "difference_percentage_points": points(m["proportion_a"] - m["proportion_b"]),
                **bounds(m["ci_low"], m["ci_high"], points, "_percentage_points")}
    if tool == "simple_linear_regression":
        row = coefficient(o.item, o.result)
        return {"slope": num(row["coefficient"]), **bounds(row["ci_low"], row["ci_high"]),
                "r_squared": num(m["r_squared"])}
    if tool == "one_way_anova":  # the means and counts of the groups from the analysis of variance itself
        group = o.item.args["group_col"]
        return {"groups": [{"group": r[group], "mean": num(r["mean"]), "values": r["n"]}
                           for r in rows(o.result, "group_summary")],
                "pairs_that_differ": [{"group": r["group1"], "other_group": r["group2"],
                                       "mean_other_minus_group": num(r["meandiff"]), **bounds(r["lower"], r["upper"]),
                                       "adjusted_p_value": _value(r["p-adj"])}
                                      for r in tukey_pairs(o.result, o.threshold)]}
    if tool == "one_sample_ttest":
        return {"mean": num(m["sample_mean"]), "values": m["n"], "reference": num(m["target"]),
                "difference": num(m["difference"]), **bounds(m["ci_low"], m["ci_high"])}
    if tool == "one_proportion_test_dataset":
        return {"share_percent": points(m["observed_proportion"]), "events": m["successes"], "units": m["nobs"],
                "reference_percent": points(m["target_proportion"]),
                "difference_percentage_points": points(m["difference"]),
                **bounds(m["ci_low"], m["ci_high"], points, "_percent")}  # Wilson, of the observed share
    if tool == "paired_ttest":
        return {"pairs": m["n_pairs"], "mean_before": num(m["mean_before"]), "mean_after": num(m["mean_after"]),
                "difference_after_minus_before": num(m["mean_difference_after_minus_before"]),
                **bounds(m["ci_low"], m["ci_high"])}
    if tool == "wilcoxon_test":
        return {"pairs": m["n_pairs"],
                "median_difference_after_minus_before": num(m["median_difference_after_minus_before"]), **NO_INTERVAL}
    label = (lambda g: f"{s.measure_col} = {g}") if s.measure_type == "yes_no" else (lambda g: g)
    out = {"groups": [{"group": label(m[f"group_{k}"]), stat: num(m[f"{stat}_{k}"]), "values": m[f"n_{k}"]}
                      for k in ("a", "b")]}
    out["difference"] = num(m[f"{stat}_a"] - m[f"{stat}_b"])
    return out | (bounds(m["ci_low"], m["ci_high"]) if "ci_low" in m else NO_INTERVAL)  # Welch; ranks: none


def bounds(low: float, high: float, form=num, suffix: str = "") -> dict:
    """The ends of a 95% interval as separate fields for the model, with the confidence the line writes."""
    return {f"interval_low{suffix}": form(low), f"interval_high{suffix}": form(high),
            "interval_confidence_percent": CONFIDENCE}


def level_fields(project: Project, result: dict | None) -> dict:
    """The fields of a level's own result (the starting level or, for pairs, the level after; 08 §5), written in the
    level line and given to the model: the 95% interval of the mean (t, course 03a §4.2) or of the share (Wilson,
    from the application); a count has the interval of its mean from 30 values (03a §2), none below."""
    s, level = project.sheet, rows(result, "numeric_summary")
    if not level:
        return {}
    r, n = level[0], int(level[0]["count"])
    if s.measure_type == "yes_no":  # the event with the column's type, as a plain value (numpy's are not JSON)
        event = s.event.item() if hasattr(s.event, "item") else s.event
        out = {"column": s.measure_col, "event": event, "rows": n, "share_percent": points(r["mean"]),
               "events": int(round(r["mean"] * n))}
        low, high, form, suffix = r.get("share_ci_low"), r.get("share_ci_high"), points, "_percent"
    else:
        out = {"column": r["column"], "mean": num(r["mean"]), "median": num(r["median"]),
               "standard_deviation": num(r["std"]), "values": n,
               **({"median interval available": False} if s.magnitude == "median" else {})}  # 06 §4.2
        low, high, form, suffix = r.get("mean_ci_low"), r.get("mean_ci_high"), num, ""
    if s.measure_type == "count" and n < CENTRAL_LIMIT:
        out |= NO_INTERVAL
    elif low is not None and pd.notna(low):
        out |= bounds(low, high, form, suffix)
    return out


def test_fields(project: Project, o: Outcome) -> dict:
    """The fields of a test read (08 §5): the person's comparison with the direction against the expectation, or a
    test on a column, a pair of its groups or a pair of periods with the threshold over the tests run."""
    row = {"person's comparison": o.kind == "comparison", "column": o.column, "test": T.MODEL_TEST_NAME[o.tool],
           **_figures(project, o), "p_value": _value(o.p),
           "threshold": "0.05" if o.kind == "comparison" else thr(o.threshold),
           "difference confirmed by the test": o.outcome in ("supported", "contradicted")}
    return (row if o.kind != "comparison" else {**row, "goal is to stay at a value": True, "which group is "
            "worse is read by the test": False} if toward(project, o) else
            {**row, "which group is worse is read by the test": False} if direction_unread(project, o) else
            {**row, "goes against the person's expectation": o.outcome == "contradicted"})


def stop_fields(project: Project) -> dict:
    """Why the measure stops the work (06 §4.1, `worklist.stop_reason`), as the model reads it in the delivery's table
    and in every choice call (file 18, part 1)."""
    return {"work stopped after the data profile": True,
            "measure has fewer than two distinct usable values": project.stop == "no_values",
            "before and after on different rows": project.stop == "pairs_rows",
            "person judged the measure inadequate": project.stop == "inadequate"}


def model_table(project: Project) -> list[dict]:
    """One row per closed action with the fields the model received before every choice (`facts`, final readings),
    plus the rows of Define, of the measure that stops the work, of the target, of the person's comparison not done,
    of the possible causes not examined and of how the work ended (file 17, step B); without the internal
    key `result` of `facts` (only the choice calls name a result with it, for the diagnostics), which the
    model could copy into the answer."""
    s, table = project.sheet, []
    if project.worklist.define_missing:
        table.append({"stage": "Define", "effect in the person's words": s.quoted(s.effect),
                      "measure with its column": bool(s.measure_col), "solution proposed": bool(s.solution),
                      "calculations run": False})
    if project.stop:
        table.append({"stage": "Measure", **stop_fields(project)})
    table += [{k: v for k, v in facts(project, c).items() if k != "result"} for c in project.closed]
    table.append({"stage": "Define", "target known": True, "target in the person's words": s.target} if s.target
                 else {"stage": "Define", "target known": False})
    if comparison_open(project):
        table.append({"stage": "Analyze", "person's comparison": True, "done": False, "the work ended before it": True})
    missing = not_examined(project)
    if missing:
        table.append({"stage": "Analyze", "possible causes not examined": missing})
    if project.ending:
        table.append({"stage": STAGE[project.stage], "work ended": T.MODEL_ENDING[project.ending],
                      **({"budget of choices ended": True} if project.ending == "technical" else {})})
    return table


def _readings(text: str) -> list[list[tuple[float, float]]]:
    """The numbers of a text read with `manual_results.written_numbers` (any way of writing them; file 13, row 14);
    digits inside names between backticks or inside quotes do not count."""
    return [readings for _, _, readings in written_numbers(SHIELDED.sub(" ", text or ""))]


def sources(sheet) -> list[str]:
    """The definition fields of the sheet that are a source of numbers (08 §5): population (process, population,
    period), target, reference value, specifications. The person's claims (effect, cause, expected worse group,
    solution) are hypotheses, never a source."""
    return [str(x) for x in (sheet.population, sheet.target, sheet.reference_value, *(sheet.specs or ())) if x]


def answer_numbers_ok(answer: str, table: list[dict], definitions: list[str] = ()) -> bool:
    """Every number of `answer` comes from the table or a definition field, as written or rounded (8.1 from 8.10)."""
    known = json.dumps(table, ensure_ascii=False) + " " + " ".join(definitions)
    values = [abs(v) for found in _readings(known) for v, _ in found]
    return all(any(abs(abs(v) - t) <= unit / 2 * (1 + 1e-9) for v, unit in found for t in values)
               for found in _readings(answer))


def _strings(value) -> list[str]:
    """The values of the table as Python writes them in the lines: texts, and numbers (a group `1` or `2.5`)."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else [str(value)] if isinstance(value, (int, float)) and not isinstance(
        value, bool) else []


def names_ok(text: str, names: set[str]) -> bool:
    """Every text between backticks is a column of the person's table or a value of the table given to the model,
    never a key of that table or another internal name."""
    return all(name.strip() in names for name in re.findall(r"`([^`]+)`", text or ""))


def check_model_part(part: ModelPart, table: list[dict], supported: set[str], definitions: list[str] = (),
                     columns: list[str] = ()) -> tuple[str | None, list[Hypothesis], list[str]]:
    """08 §5: numbers of `answer` from the table or a definition field; names between backticks among the columns and
    the table's values; hypothesis columns among the supported; no empty field. A part that fails stays out, with its
    reason in the log; no new call."""
    log, answer, kept = [], part.answer.strip() or None, []
    names = set(map(str, columns)) | set(_strings(table))
    if answer is None:
        log.append("answer rejected: empty")
    elif not answer_numbers_ok(answer, table, definitions):
        log.append(f"answer rejected: a number has no known source: {answer!r}")
        answer = None
    elif not names_ok(answer, names):
        log.append(f"answer rejected: a name between backticks is not a column nor a value of the table: {answer!r}")
        answer = None
    for h in part.hypotheses:
        if not names_ok(" ".join((h.mechanism, h.alternative, h.observation)), names):
            log.append(f"hypothesis rejected: a name between backticks is not a column nor a value of the table "
                       f"for {h.column!r}")
        elif h.column not in supported:
            log.append(f"hypothesis rejected: column {h.column!r} is not among the supported differences")
        elif not all(t.strip() for t in (h.mechanism, h.alternative, h.observation)):
            log.append(f"hypothesis rejected: empty field for {h.column!r}")
        elif h.column in {k.column for k in kept}:
            log.append(f"hypothesis rejected: second hypothesis for {h.column!r}")
        else:
            kept.append(h)
    return answer, kept, log


def deliver(project: Project, model, columns: list[str], cache: dict | None = None,
            language: str | None = None) -> Delivery:
    """Python lines, one structured call for the model's two parts, one translation call for the Python lines; `cache`
    and `language` are the session's translations and known language (file 13, rows 3 and 6); the model's texts of
    the choices stay as they are."""
    s, lines, language = project.sheet, python_lines(project, columns), language or project.sheet.language
    table = model_table(project)
    p_of = {o.column: o.p for o in project.outcomes}
    supported = {o.column for o in project.outcomes if o.outcome in ("supported", "contradicted")}
    log, answer, hypotheses = list(project.log), None, []
    payload = json.dumps({"messages": list(s.messages), "table": table}, ensure_ascii=False, default=str)
    messages = with_known_language([SystemMessage(content=T.MODEL_INSTRUCTION), HumanMessage(content=payload)],
                                   language, None)  # the language line at the end (file 13, row 2)
    try:
        part = invoke_structured(model, ModelPart, messages)
        answer, hypotheses, problems = check_model_part(part, table, supported, sources(s), columns)
        log += problems
    except Exception as error:  # the delivery still holds every Python line
        log.append(f"model part not available: {type(error).__name__}")
    own = [own_texts(c) for c in project.choices]
    if answer:
        lines.insert(1, ("model.answer", answer))
        own.append(answer)
    after = ("compare", "toward_value", "ranks_direction", "direction_unsaid")  # the hypotheses go after these
    at = max((i for i, (k, _) in enumerate(lines) if k.startswith(("cause:", "tukey:", "period:")) or k in after),
             default=len(lines) - 1)
    for h in sorted(hypotheses, key=lambda h: p_of.get(h.column, 1.0), reverse=True):
        body = f"{h.mechanism.strip()} {h.alternative.strip()} {h.observation.strip()}"
        lines.insert(at + 1, (f"model.hyp:{h.column}", f"`{h.column}`: {body}"))
        own.append(body)
    trace: list[dict] = []
    text = localized(model, {} if cache is None else cache, language, "\n\n".join(t for _, t in lines), own, columns,
                     trace, protect=True)
    return Delivery(lines, text, log + [f"translation: {t['outcome']}" for t in trace])


# --- facts for the choices of the model (file 17, step A; corrections 8-11 of file 15) ------------------------------
# Separate fields like `_figures`, with the uncertainty rule of 06 §4.2: an estimate has its interval fields from the
# tool, or the single key "interval available": false; counts, positions, p-values, thresholds and true/false readings
# are excluded for the reasons of `UNCERTAINTY_EXCLUDED` (checked by the tests). The same fields write the lines of the
# delivery (`line_of`).

DRAWN = {"imr_chart": "values", "xbar_r_chart": "means of the subgroups", "p_chart": "share of each sample",
         "c_chart": "defects per unit", "line_chart": "values"}
UNCERTAINTY_EXCLUDED = {  # 06 §4.2, «esclusi, con la ragione»
    "points_before": "a count of points", "points_after": "a count of points", "values": "a count of values",
    "position in the chart": "a position", "x value": "a position on the order", "p_value": "a p-value",
    "p_value_alone": "a p-value", "p_value_in_model": "a p-value", "Levene p_value": "a p-value",
    "threshold": "a threshold", "residuals beyond 2 residual standard deviations": "a count of residuals",
    "residuals beyond 3 residual standard deviations": "a count of residuals", "adjusted_p_value": "a p-value",
    "vif": "a diagnostic index of the model, not an estimate of an effect", "spread ratio": "the ratio of the "
    "largest to the smallest standard deviation, a description of the groups (no method for its interval here)",
    # the fields of the closed actions (`facts`, file 17 step B)
    "rows": "a count of rows", "columns": "a count of columns", "duplicate rows": "a count of rows",
    "missing": "a count of missing values", "distinct values": "a count of values", "events": "a count of events",
    "units": "a count of units", "peaks": "a count of peaks of the histogram",
    "values below the outlier fence": "a count of values", "values above the outlier fence": "a count of values",
    "signals": "a count of signals of a chart", "points beyond the limits": "a count of points",
    "points": "a count of points", "number of samples": "a count of samples",
    "samples outside the limits": "a count of samples", "terms": "a count of terms of a model",
    "subgroups": "a count of subgroups",
    "count": "a count of a category in a Pareto order",
    "percentage": "the share of a category in a Pareto order, a description of the categories, not an estimate",
    "centre line (defects per unit)": "the centre line of the c chart, the mean count that sets its limits (no method "
    "for its interval here)",
    "average events per sample": "a description of the samples of the p chart, the reason they were chosen",
    "correlation with the measure": "a value of the exploration, a description; the test of the column gives the "
    "slope with its interval", "period split at": "a position on the order"}


def mean_changes(closed) -> list[dict]:
    """Correction 9 of file 15: the points where the mean changes into a segment with a different mean, from the
    `series_steps` tables the charts over time and the line over time already return (a description of the series,
    not a signal; the segments are those of the application's method). No interval method here."""
    out = []
    for c in closed:
        if not c.done or c.item.tool not in DRAWN:
            continue
        drawn = DRAWN[c.item.tool] if c.item.args.get("label_measure") is None else (
            f"{c.item.args['label_measure']} of the rows with the counted label")
        for r in rows(c.result, "series_steps"):
            point = {"x value": r["x_at"]} if c.item.tool == "line_chart" else {"position in the chart": r["x_at"]}
            out.append({"result": c.item.key, "column": c.item.column,
                        **({"group": r["group"]} if r.get("group") is not None else {}), **point,
                        "values drawn": drawn, "mean_before": num(r["mean_before"]), "mean_after": num(r["mean_after"]),
                        "difference": num(r["difference"]), "points_before": r["n_before"],
                        "points_after": r["n_after"], **NO_INTERVAL})
    return out


def diagnostics(c) -> dict:
    """Correction 10 of file 15: what the tool of a result already read about it and the delivery did not use: the
    curve and the fan of the residuals, the residuals far from the line, the spread of the groups (with the tool's
    Levene test where the tool runs it), the VIF of a multiple regression."""
    m, tool, out = metrics(c.result), c.item.tool, {"result": c.item.key}
    if tool in ("simple_linear_regression", "multiple_linear_regression", "one_way_anova"):
        out |= residual_reading(m)
        out |= {"residuals beyond 2 residual standard deviations": m.get("n_std_residual_above_2"),
                "residuals beyond 3 residual standard deviations": m.get("n_std_residual_above_3")}
    if tool == "multiple_linear_regression":
        out["vif"] = [{"term": r["variable"], "vif": None if r["vif"] is None else num(r["vif"])}
                      for r in rows(c.result, "vif")]
    if tool in ("two_sample_ttest", "mann_whitney_test", "one_way_anova"):
        out["groups"] = [{"group": r["group"], "standard_deviation": None if r.get("std") is None else num(r["std"]),
                          "values": r["n"], **NO_INTERVAL} for r in rows(c.result, "group_shape")]
        out["spread ratio"] = None if m.get("spread_ratio") is None else num(m["spread_ratio"])
    if m.get("levene_p_value") is not None:
        out |= {"Levene p_value": _value(m["levene_p_value"]),
                "spreads differ at 5% (Levene test of the tool)": m["levene_p_value"] < ALPHA}
    return out


def residual_reading(m: dict) -> dict:
    """The curve and the fan of the residuals, as the tool reads them (`residual_bend`, `residual_fan`)."""
    read = m.get("residual_bend") is not None and m.get("residual_fan") is not None
    return {"residuals read": read, **({"residuals bend": bool(m["residual_bend"]),
                                        "residuals fan out": bool(m["residual_fan"])} if read else {})}


def effect(project: Project, o: Outcome) -> dict:
    """Correction 11 of file 15: the effect of a test in the units of the measure, with its 95% interval from the same
    tool where it gives one (the fields of `_figures`), so that priorities can be read by size and not by p-value."""
    s, f, y = project.sheet, _figures(project, o), f"`{project.sheet.measure_col}`"
    keep = lambda *keys: {k: f[k] for k in keys if k in f}  # noqa: E731
    if "slope" in f:
        return {"effect": f["slope"], "effect is": f"change of {y} for each unit of `{o.column}`",
                **keep("interval_low", "interval_high", "interval_confidence_percent")}
    if "pairs_that_differ" in f:
        return {"effect is": f"difference of the means of {y} between the groups of `{o.column}`",
                "pairs": f["pairs_that_differ"]}
    if "difference_percentage_points" in f:
        return {"effect": f["difference_percentage_points"], "effect is": "difference of the share of the event, in "
                "percentage points", **{k: v for k, v in f.items() if k.startswith("interval")}}
    if "difference_after_minus_before" in f or "median_difference_after_minus_before" in f:
        key = "difference_after_minus_before" if "difference_after_minus_before" in f else \
            "median_difference_after_minus_before"
        return {"effect": f[key], "effect is": f"{key.replace('_', ' ')} of {y}",
                **{k: v for k, v in f.items() if k.startswith("interval")}}
    if "difference" in f:
        stat = "median" if o.tool == "mann_whitney_test" else "mean"
        what = (f"difference of the {stat} of `{o.column}` between the outcomes of {y} (in the units of "
                f"`{o.column}`)") if s.measure_type == "yes_no" else f"difference of the {stat} of {y}"
        return {"effect": f["difference"], "effect is": what,
                **{k: v for k, v in f.items() if k.startswith("interval")}}
    return NO_INTERVAL


def selection_fields(c) -> dict:
    """Correction 8 of file 15: the reading of every candidate column of a multiple regression (`run.select`), under
    its original name, with its coefficient and 95% interval in the final model, or the coefficient of each of its
    groups against the reference group; the p-values are those of the partial F test of the terms of each column. The
    criterion is provisional (file 17 §4)."""
    sel, out = c.selection, []
    source = lambda name: sel.get("sources", {}).get(name, name)  # noqa: E731
    for name in sel["candidates"]:
        r, found = sel["reading"][name], (terms(c.result, name) if name in sel["columns"] else [])
        row = {"column": source(name), **({"read by groups": True} if source(name) != name else {}),
               "terms": sel.get("terms", {}).get(name), "reading": r["reading"].replace("_", " "),
               **({"not separable from": [source(z) for z in r["from"]]} if "from" in r else {}),
               **({"refused because": r["reason"]} if r["reading"] == "not_estimable" else {}),
               **({"reason": r["reason"]} if r["reading"] in ("not_separable", "no_additional_evidence", "not_tested")
                  and r.get("reason") else {}),
               "p_value_alone": None if r["p_value_alone"] is None else _value(r["p_value_alone"])}
        if len(found) == 1:
            row |= {"coefficient": num(found[0]["coefficient"]), **bounds(found[0]["ci_low"], found[0]["ci_high"])}
        elif found:
            reference = next((e["reference_level"] for e in rows(c.result, "encoding") if e["variable"] == name), None)
            row["groups against the reference"] = [
                {"group": t["term"][len(name) + 1:], "reference group": reference, "coefficient": num(t["coefficient"]),
                 **bounds(t["ci_low"], t["ci_high"])} for t in found]
        if r.get("p_value_in_model") is not None:
            row["p_value_in_model"] = _value(r["p_value_in_model"])
        out.append(row)
    k, limit = len(sel["candidates"]), sel.get("column_limit")
    stopped = [source(n) for n in sel["candidates"] if n not in sel["columns"] and sel["reading"][n]["reading"] !=
               "not_estimable"] if sel.get("column_limit_reached") and len(sel["columns"]) >= (limit or k + 1) else []
    return {"method": "full model" if sel["method"] == "full" else "forward selection (provisional criterion)",
            "test": "partial F test of the terms of each column (method of the application, provisional criterion)",
            "threshold": thr(sel["threshold"]), "columns in the model": [source(n) for n in sel["columns"]],
            "columns": out, **({"residuals read": sel["residual_bend"] is not None} if "residual_bend" in sel else {}),
            **({"column limit": limit, "full model over the column limit": k > limit,
                "not tested beyond the column limit": stopped} if sel.get("column_limit_reached") else {})}


# --- the fields of every closed action (file 17, step B, «una sola fonte») ---------------------------------------------
# What the model receives about each closed action before every choice and in the delivery's table; the delivery line
# of the action is written from the same fields (`line_of`). Values: numbers written as in `_figures`, true/false,
# names of the file, the person's words; never rows of the file. Uncertainty rule of 06 §4.2 as above (class tests in
# `tests/test_dmaic_auto_facts.py` and `tests/test_dmaic_auto_delivery.py`).

STAGE = {"define": "Define", "measure": "Measure", "analyze": "Analyze"}


def facts(project: Project, closed: Closed) -> dict:
    """The fields of a closed action, by its kind. An action not done says so and, for a test, what the exploration of
    its column saw; never the reason, which Python writes under the answer (06 §5.3, correction of 29 November)."""
    item = closed.item
    head = {"result": item.key, "stage": STAGE[item.stage], "what": item_name(item), "done": closed.done}
    if not closed.done:
        return head | (_untested(project, item) if item.kind in TESTED else {})
    return head | WRITERS[item.kind](project, closed)


def _profile(project: Project, c: Closed) -> dict:
    m = metrics(c.result)
    return {"rows": m["row_count"], "columns": m["column_count"], "duplicate rows": m["duplicate_rows"],
            "columns with missing values": [{"column": r["column"], "missing": r["missing"]}
                                            for r in rows(c.result, "missing_values") if r["missing"]]}


def _usability(project: Project, c: Closed) -> dict:
    r = rows(c.result, c.item.tool)[0]
    return {"column": r["column"], "values": r["count"], "missing": r["missing"],
            **({"distinct values": r["n_unique"]} if "n_unique" in r else {})}


def _level(project: Project, c: Closed) -> dict:
    return {("level after" if c.item.kind == "level_after" else "starting level"): True,
            **level_fields(project, c.result)}


def _shape(project: Project, c: Closed) -> dict:
    """The histogram: its peaks and values beyond the outlier fences, and the dispersion (file 16 §5.1 §3: shape and
    dispersion; file 18, part 1), descriptions with no interval here."""
    m = metrics(c.result)
    return {"column": c.item.column, "values": m["n_values"], "peaks": m["n_peaks"],
            "values below the outlier fence": m["n_outliers_low"], "values above the outlier fence": m["n_outliers_high"],
            "standard_deviation": num(m["std"]), "first_quartile": num(m["q1"]), "third_quartile": num(m["q3"]),
            **NO_INTERVAL}


def _over_time(project: Project, c: Closed) -> dict:
    """A chart over time (06 §4.2): its points (or subgroups, or units) and signals and the changes of the mean; the c
    chart with its centre line and the points beyond the limits; the p chart with its samples (`worklist.p_samples`,
    recomputed on the project's data)."""
    m, tool = metrics(c.result), c.item.tool
    out = {"chart over time": True, "column": c.item.column, "chart": T.MODEL_CHART_NAME[tool]}
    if tool == "p_chart":
        chosen = p_samples(project.sheet, project.data)["chosen"] or {}
        return out | {"samples": chosen.get("label"), "sample column": chosen.get("column"),
                      "number of samples": m["n_samples"],
                      **({"average events per sample": num(chosen["events"])} if chosen else {}),
                      "samples outside the limits": m["violations_total"]}
    out["signals"] = m.get("violations_total")
    if tool == "c_chart":
        out |= {"units": m["n_units"], "centre line (defects per unit)": num(m["center"]),
                "points beyond the limits": sum(r.get("rule") == BEYOND for r in rows(c.result, "violations"))}
    else:
        out |= {"subgroups": m["n_subgroups"]} if tool == "xbar_r_chart" else {"points": m["n"]}
        out["changes of the mean"] = mean_changes([c])
    return out


def _normality(project: Project, c: Closed) -> dict:
    return {"column": c.item.column, "normal distribution rejected at 5%": bool(rejected(c.result))}


def _capability(project: Project, c: Closed) -> dict:
    """The capability with the normality check of the same column found by identity, and the stability the charts
    over time found (`stability_key`, 02 §2)."""
    s, m, col = project.sheet, metrics(c.result), c.item.args["value_col"]
    normality = project.found(Item("measure", "normality", col, "normality_anderson", {"column": col}))
    return {"capability": True, "column": col, "lower_limit": s.specs[0], "upper_limit": s.specs[1],
            "Ppk": num(m["ppk"]), "index computed with the overall standard deviation": True,
            "values_outside_limits": m["observed_outside_limits"], "values": m["n"],
            **({"normal distribution rejected at 5%": bool(rejected(normality.result))} if normality else {}),
            "stability": T.MODEL_STABILITY[stability_key(project, [x for x in project.closed
                                                                   if x.item.kind in CHARTS])], **NO_INTERVAL}


def groups_of(project: Project, c: Closed) -> list[dict]:
    """The groups of an exploration (06 §5.1): shares with events and units for a yes/no measure, otherwise means (or
    standard deviations, magnitude «variability») with their counts; descriptions with no interval here."""
    group = c.item.args["group_col"]
    if rows(c.result, "label_counts"):
        return [{"group": r[group], "share_percent": points(r["share of rows with the label"]),
                 "events": r["rows with the label"], "units": r["rows_with_value"], **NO_INTERVAL}
                for r in rows(c.result, "label_counts")]
    stat, key = ("std", "standard_deviation") if project.sheet.magnitude == "variability" else ("mean", "mean")
    return [{"group": r[group], key: num(r[stat]), "values": r["count"], **NO_INTERVAL}
            for r in rows(c.result, "grouped_summary")]


def _explore(project: Project, c: Closed) -> dict:
    if c.item.tool == "correlation_matrix":
        y, col = c.item.args["columns"]
        r = next(r for r in rows(c.result, "correlation") if r["variable"] == col)
        return {"column": col, "correlation with the measure": num(r[y]), "values": metrics(c.result)["n"]}
    return {"column": c.item.column, "groups": groups_of(project, c)}


def _pareto(project: Project, c: Closed) -> dict:
    return {"column": c.item.column, "categories": [{"category": r["category"], "count": num(r["count"]),
                                                     "percentage": num(r["percentage"])}
                                                    for r in rows(c.result, "pareto")[:10]]}


def _time_line(project: Project, c: Closed) -> dict:
    a = c.item.args
    return {"order column": a["x_col"], "measure": a.get("y_col") or a.get("label_col"),
            "points": metrics(c.result)["n_points"], "changes of the mean": mean_changes([c])}


def _test(project: Project, c: Closed) -> dict:
    """A test (06 §5.2): the fields of `test_fields` from its outcome, the groups or the split of the periods, the
    effect in the units of the measure, the residuals of a simple regression as the tool reads them (the other
    diagnostics come with the «diagnostics» action, user decision 7), the «exploratory» label and the provisional
    reading. Without an outcome (no p-value) the fields that do not need it."""
    item = c.item
    o = next((o for o in project.outcomes if o.item.key == item.key), None)
    out = (test_fields(project, o) if o is not None else
           {"person's comparison": item.kind == "comparison", "column": item.column,
            "test": T.MODEL_TEST_NAME[item.tool]})
    if "groups" in out:  # a group's own statistic has no interval from these tools
        out["groups"] = [g if any(k.startswith("interval") for k in g) else {**g, **NO_INTERVAL}
                         for g in out["groups"]]
    if item.kind == "cause" and item.part:
        out["groups compared"] = [item.args["group_a"], item.args["group_b"]]
    if item.kind == "period":
        out["period split at"] = item.part.split("|")[0]
    if o is not None:
        out["effect"] = effect(project, o)
    if item.tool == "simple_linear_regression":
        out |= residual_reading(metrics(c.result))
    if item.kind != "comparison":
        out["exploratory"] = o.exploratory if o is not None else exploratory(project, c)
    if o is not None and o.provisional:
        out["reading is provisional"] = True
    return out


def _untested(project: Project, item: Item) -> dict:
    """A test not done: «test possible» false and the groups of its column's exploration, found by identity."""
    explore = None
    if project.data is not None and item.column in project.sheet.role_columns("cause"):
        explore = project.found(Builder(project.sheet, project.data).explore(item.column)[0])
    return {"person's comparison": item.kind == "comparison", "column": item.column, "test possible": False,
            **({"groups": groups_of(project, explore)} if explore is not None and explore.item.tool !=
               "correlation_matrix" else {})}


def _chart(project: Project, c: Closed) -> dict:
    return {"chart": T.MODEL_CHART_NAME[c.item.tool], "column": c.item.column}


def _multiple(project: Project, c: Closed) -> dict:
    return selection_fields(c) | {"exploratory": exploratory(project, c)}


def _diagnostics(project: Project, c: Closed) -> dict:
    found = c.result["diagnostics"]
    return {"result read": found["result"], **{k: v for k, v in found.items() if k != "result"}}


# The outputs of the tool each writer of `facts` reads, by kind of item, tool and variant (`outputs_of`), in the names
# of `capability_returns.returns_of` («table.column» for a column of a table, «label_counts.…» from
# `with_counted_label`); a test checks that every name exists for its tool. «diagnostics» reads the result of another
# tool (file 18, part 1, point 2).
_TEST = ("p_value",)
_TWO = ("group_a", "group_b", "n_a", "n_b")
_RESIDUALS = ("residual_bend", "residual_fan", "n_std_residual_above_2", "n_std_residual_above_3")
_SPREAD = ("group_shape.group", "group_shape.n", "group_shape.std", "spread_ratio")
OUTPUTS = {
    ("profile", "data_quality_profile", None): ("row_count", "column_count", "duplicate_rows",
                                                 "missing_values.column", "missing_values.missing"),
    ("usability", "numeric_summary", None): ("numeric_summary.column", "numeric_summary.count",
                                             "numeric_summary.missing"),
    ("usability", "categorical_summary", None): ("categorical_summary.column", "categorical_summary.count",
                                                 "categorical_summary.missing", "categorical_summary.n_unique"),
    ("level", "numeric_summary", None): ("numeric_summary.column", "numeric_summary.count", "numeric_summary.mean",
                                         "numeric_summary.median", "numeric_summary.std", "numeric_summary.mean_ci_low",
                                         "numeric_summary.mean_ci_high"),
    ("level", "numeric_summary", "share"): ("numeric_summary.count", "numeric_summary.mean",
                                            "numeric_summary.share_ci_low", "numeric_summary.share_ci_high"),
    ("shape", "histogram_chart", None): ("n_values", "n_peaks", "n_outliers_low", "n_outliers_high", "std", "q1", "q3"),
    ("time_chart", "imr_chart", None): ("n", "violations_total", "series_steps"),
    ("time_chart", "xbar_r_chart", None): ("n_subgroups", "violations_total", "series_steps"),
    ("time_chart", "p_chart", None): ("n_samples", "violations_total"),
    ("time_chart", "c_chart", None): ("n_units", "center", "violations_total", "violations"),
    ("normality", "normality_anderson", None): ("anderson_levels.significance_level_pct",
                                                "anderson_levels.reject_normality"),
    ("capability", "normal_capability", None): ("ppk", "observed_outside_limits", "n"),
    ("explore", "grouped_numeric_summary", None): ("grouped_summary.<group_col>", "grouped_summary.count",
                                                   "grouped_summary.mean"),
    ("explore", "grouped_numeric_summary", "variability"): ("grouped_summary.<group_col>", "grouped_summary.count",
                                                            "grouped_summary.std"),
    ("explore", "grouped_numeric_summary", "label"): ("label_counts.<group_col>", "label_counts.rows_with_value",
                                                      "label_counts.rows with the label",
                                                      "label_counts.share of rows with the label"),
    ("explore", "correlation_matrix", None): ("n", "correlation.variable", "correlation.<columns>"),
    ("pareto", "pareto_analysis", None): ("pareto.category", "pareto.count", "pareto.percentage"),
    ("time_line", "line_chart", None): ("n_points", "series_steps"),
    ("test", "two_proportion_test_dataset", None): ("counts.group", "counts.successes", "counts.nobs",
                                                    "counts.proportion", "proportion_a", "proportion_b", "ci_low",
                                                    "ci_high", *_TEST),
    ("test", "two_sample_ttest", None): (*_TWO, "mean_a", "mean_b", "ci_low", "ci_high", *_TEST),
    ("test", "mann_whitney_test", None): (*_TWO, "median_a", "median_b", *_TEST),
    ("test", "one_way_anova", None): ("group_summary.<group_col>", "group_summary.n", "group_summary.mean",
                                      "tukey_table.group1", "tukey_table.group2", "tukey_table.meandiff",
                                      "tukey_table.p-adj", "tukey_table.lower", "tukey_table.upper", *_TEST),
    ("test", "one_sample_ttest", None): ("sample_mean", "n", "target", "difference", "ci_low", "ci_high", *_TEST),
    ("test", "one_proportion_test_dataset", None): ("observed_proportion", "successes", "nobs", "target_proportion",
                                                    "difference", "ci_low", "ci_high", *_TEST),
    ("test", "paired_ttest", None): ("n_pairs", "mean_before", "mean_after", "mean_difference_after_minus_before",
                                     "ci_low", "ci_high", *_TEST),
    ("test", "wilcoxon_test", None): ("n_pairs", "median_difference_after_minus_before", *_TEST),
    ("test", "simple_linear_regression", None): ("coefficients.term", "coefficients.coefficient",
                                                 "coefficients.ci_low", "coefficients.ci_high", "coefficients.p_value",
                                                 "r_squared", "residual_bend", "residual_fan"),
    ("multiple", "multiple_linear_regression", None): ("n", "n_predictors_after_encoding", "r_squared",
                                                       "coefficients.term", "coefficients.coefficient",
                                                       "coefficients.ci_low", "coefficients.ci_high",
                                                       "encoding.variable", "encoding.reference_level",
                                                       "encoding.encoded_columns", "residual_bend", "residual_fan"),
    ("chart", "boxplot_chart", None): (), ("chart", "scatter_chart", None): (),  # the chart itself, drawn
    ("diagnostics", "simple_linear_regression", None): _RESIDUALS,
    ("diagnostics", "multiple_linear_regression", None): (*_RESIDUALS, "vif.variable", "vif.vif"),
    ("diagnostics", "one_way_anova", None): (*_RESIDUALS, *_SPREAD),
    ("diagnostics", "two_sample_ttest", None): (*_SPREAD, "levene_p_value"),
    ("diagnostics", "mann_whitney_test", None): _SPREAD}
OUTPUT_KIND = {"level_after": "level", "second_chart": "time_chart", "comparison": "test", "cause": "test",
               "period": "test"}  # kinds written by the same writer as another


def output_key(item: Item, sheet, tool: str | None = None) -> tuple | None:
    """The key of `OUTPUTS` (and of `texts.GIVES`) of an item (`tool`: the tool of the result a diagnostics item
    reads), in the variant of a yes/no measure («share»), of a counted label («label»), of the magnitude
    «variability», or the plain one; None when the item reads none."""
    kind, tool = OUTPUT_KIND.get(item.kind, item.kind), tool or item.tool
    variants = ("share" if sheet.measure_type == "yes_no" else None, "label" if item.args.get("label_col") else None,
                "variability" if sheet.magnitude == "variability" else None, None)
    return next(((kind, tool, v) for v in variants if (kind, tool, v) in OUTPUTS), None)


def outputs_of(item: Item, sheet, tool: str | None = None) -> list[str]:
    """The outputs of `OUTPUTS` an item reads (`output_key`)."""
    key = output_key(item, sheet, tool)
    return list(OUTPUTS[key]) if key else []


WRITERS = {"profile": _profile, "usability": _usability, "level": _level, "level_after": _level, "shape": _shape,
           "time_chart": _over_time, "second_chart": _over_time, "normality": _normality, "capability": _capability,
           "explore": _explore, "pareto": _pareto, "time_line": _time_line, "comparison": _test, "cause": _test,
           "period": _test, "chart": _chart, "multiple": _multiple, "diagnostics": _diagnostics}


# --- the line of every closed action, from its fields (file 17, step B: «same fields to the model and in the line») --
# Each writer reads the numbers of its lines only from `fields` (`facts`), never from the tool's result again.

def _profile_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    missing = ", ".join(T.WHAT["missing"].format(col=r["column"], n=r["missing"])
                        for r in f["columns with missing values"]) or T.WHAT["missing.none"]
    return [("profile", T.LINES["profile"].format(rows=f["rows"], cols=f["columns"], dup=f["duplicate rows"],
                                                  missing=missing))]


def _usability_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    distinct = T.WHAT["distinct"].format(k=f["distinct values"]) if "distinct values" in f else ""
    return [(f"usability:{f['column']}", T.LINES["usability"].format(col=f["column"], n=f["values"],
                                                                     missing=f["missing"], distinct=distinct))]


def _level_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    if c.item.kind == "level_after":
        return [("level.after", numeric_level(T.LINES["level.after"], f))]
    if project.sheet.measure_type != "yes_no":
        return [("level", numeric_level(T.LINES["level.numeric"], f))]
    line = T.LINES["level.share"].format(event=f"`{f['column']}` = {f['event']}", share=f"{f['share_percent']}%",
                                         x=f["events"], n=f["rows"], interval=interval(f, "_percent", "%"))
    return [("level", line)] + ([("share_method", T.LINES["share_method"])] if "interval_low_percent" in f else [])


def _shape_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    return [(f"shape:{f['column']}", T.LINES["shape"].format(
        col=f["column"], n=f["values"], peaks=f["peaks"], low=f["values below the outlier fence"],
        high=f["values above the outlier fence"]))]


def _changes(item: Item, f: dict) -> list[tuple[str, str]]:
    """Correction 9 of file 15: the changes of the mean a chart or the line over time found, with the sentence that no
    interval is computed here for their means (the fields carry «interval available» false)."""
    found = f.get("changes of the mean") or []
    if not found:
        return []
    parts = "; ".join(T.WHAT["change"].format(
        where=T.WHAT["change.group"].format(g=r["group"]) if "group" in r else "",
        at=T.WHAT["point"].format(at=r["position in the chart"]) if "position in the chart" in r else r["x value"],
        before=r["mean_before"], after=r["mean_after"], diff=r["difference"], nb=r["points_before"],
        na=r["points_after"]) for r in found)
    return [(f"changes:{item.key}", T.LINES["changes"].format(name=item_name(item), changes=parts) + " "
             + T.WHAT["no_interval.changes"])]


def _p_chart_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    s, out = project.sheet, []
    for r in project.worklist.p_samples.get("discarded", []):
        out.append(("pchart.discarded", T.LINES["pchart.discarded"].format(label=r["label"], col=r["column"],
                                                                           ev=num(r["events"]), n=r["samples"])))
    if c.done:
        out.append(("pchart", T.LINES["pchart"].format(label=f["samples"], order=s.order_col, n=f["number of samples"],
                                                       ev=f["average events per sample"],
                                                       viol=f["samples outside the limits"])))
        mix = _mix(project, c.item.args["order_col"])
        return out + ([("pchart.mix", T.LINES["pchart.mix"].format(mix=mix))] if mix else [])
    if c.item.not_possible:
        return out + [("pchart.none", T.LINES["pchart.none"])]
    return out + [("time_refused", T.LINES["time_refused"].format(col=s.measure_col, reason=c.reason))]


def _chart_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    """A chart over time of the measure (06 §4.2): done with its signals and changes of the mean, closed by a rule, or
    refused by the gates."""
    item, col = c.item, c.item.column
    if item.tool == "p_chart":
        return _p_chart_lines(project, c, f)
    if not c.done:
        if item.not_possible:
            return [(f"time_np:{col}", T.LINES["chart.np"].format(col=col, reason=T.NOT_POSSIBLE[item.not_possible]))]
        return [(f"time_refused:{col}", T.LINES["time_refused"].format(col=col, reason=c.reason))]
    if item.tool == "c_chart":
        return [(f"time:{col}", T.LINES["cchart"].format(col=col, n=f["units"], c=f["centre line (defects per unit)"],
                                                         k=f["points beyond the limits"]))]
    form, n = (T.LINES["xbar"], f["subgroups"]) if item.tool == "xbar_r_chart" else (T.LINES["imr"], f["points"])
    return [(f"{item.kind}:{col}", form.format(col=col, n=n, viol=f["signals"]))] + _changes(item, f)


def _normality_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    return [("normality", T.LINES["normal.no" if f["normal distribution rejected at 5%"] else "normal.yes"])]


def _capability_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    key = {v: k for k, v in T.MODEL_STABILITY.items()}[f["stability"]]
    line = T.LINES["capability"].format(limits=limits_text(project.sheet, specs=(f["lower_limit"], f["upper_limit"])),
                                        ppk=f["Ppk"], out=f["values_outside_limits"], n=f["values"])
    return [("capability", f"{line} {T.WHAT['no_interval.capability']}"), ("stability", T.LINES[f"stability.{key}"])]


def _explore_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    a, col = c.item.args, f["column"]
    if "correlation with the measure" in f:
        return [(f"explore:{col}", T.LINES["explore.correlation"].format(col=col, y=a["columns"][0],
                                                                         r=f["correlation with the measure"],
                                                                         n=f["values"]))]
    groups = groups_text(f["groups"])
    if a.get("label_col"):
        line = T.LINES["explore.share"].format(col=col, event=f"`{a['label_col']}` = {a['counted_label']}",
                                               groups=groups)
    elif a.get("numeric_col") == col:  # a numeric column between the outcomes of a yes/no measure (decision 15)
        line = T.LINES["explore.outcomes"].format(col=col, y=a["group_col"], groups=groups)
    else:
        form = T.LINES["explore.std" if f["groups"] and "standard_deviation" in f["groups"][0] else "explore.mean"]
        line = form.format(col=col, y=a["numeric_col"], groups=groups)
    return [(f"explore:{col}", f"{line} {T.WHAT['no_interval.groups']}")]


def _pareto_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    top = ", ".join(f"`{r['category']}` {r['count']}" for r in f["categories"])
    form = T.LINES["pareto" if project.sheet.measure_type == "yes_no" else "pareto.defects"]
    return [(f"pareto:{f['column']}", form.format(col=f["column"], top=top))]


def _time_line_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    return [(f"time_line:{c.item.column}", T.LINES["time_line"].format(y=f["measure"], x=f["order column"],
                                                                       n=f["points"]))] + _changes(c.item, f)


def _test_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    """A test: closed not possible or refused (with what the exploration saw), or its line, the Tukey pairs of an
    analysis of variance, and for a pair of periods first where the split is."""
    item = c.item
    if not c.done:
        key = (("compare.np" if item.not_possible else "compare.refused") if item.kind == "comparison"
               else f"np:{_tag(item)}")
        return [(key, _not_possible(c, f))]
    if "p_value" not in f:
        return [(item.key, T.PARTIAL["done"].format(name=item_name(item)))]
    out = []
    if item.kind == "period":
        at, _, group = item.part.partition("|")
        out.append((f"split:{item.key}", T.LINES["period.split"].format(
            col=item.column, order=project.sheet.order_col, at=f["period split at"],
            group=T.WHAT["period.group"].format(g=group) if group else "")))
    out.append(test_line(project, item, f))
    return out + ([tukey_line(item, f)] if item.tool == "one_way_anova" else [])


def _drawn_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    return [(c.item.key, T.LINES["chart"].format(name=item_name(c.item)))]


def _coefficient(r: dict) -> str:
    if "coefficient" in r:
        return T.WHAT["coefficient"].format(c=r["coefficient"], interval=interval(r))
    found = r.get("groups against the reference") or []
    if not found:
        return ""
    return T.WHAT["against"].format(ref=found[0]["reference group"], groups="; ".join(
        T.WHAT["against_group"].format(g=g["group"], c=g["coefficient"], interval=interval(g)) for g in found))


def _multiple_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    """User decision 8 of file 17: the method, its own provisional threshold, not counted among the tests of the
    causes; the reading of every candidate column with its coefficient and 95% interval (or its groups against the
    reference); the limits of the method (06 §5.4)."""
    method = T.WHAT["method.full" if f["method"].startswith("full") else "method.forward"]
    head = T.LINES["multiple"].format(cols=cols(r["column"] for r in f["columns"]), method=method, thr=f["threshold"])
    out = [(f"multiple:{c.item.column}", head + (" " + T.WHAT["exploratory"] if f.get("exploratory") else ""))]
    for r in f["columns"]:
        alone, in_model, coef = p_text(r["p_value_alone"]), r.get("p_value_in_model"), _coefficient(r)
        why = f" ({r['reason']})" if r.get("reason") else ""
        if r["reading"] == "holds":
            text = T.LINES["multiple.holds"].format(col=r["column"], pa=alone, pm=p_text(in_model), coef=coef)
        elif r["reading"] == "not separable":  # with the reason the tool recorded (the VIF limit and its value)
            text = T.LINES["multiple.not_separable"].format(col=r["column"], others=cols(r["not separable from"]),
                                                            pa=alone, coef=coef, reason=why)
        elif r["reading"] == "no additional evidence":  # never said as «does not hold»: a different reading
            text = T.LINES["multiple.no_additional_evidence"].format(col=r["column"], pa=alone, coef=coef, reason=why)
        elif r["reading"] == "not tested":
            text = T.LINES["multiple.not_tested"].format(col=r["column"], reason=why)
        elif r["reading"] == "not estimable":
            text = T.LINES["multiple.not_estimable"].format(col=r["column"], reason=r["refused because"])
        else:
            text = T.LINES["multiple.does_not_hold"].format(col=r["column"], pa=alone, coef=coef, pm=T.WHAT[
                "in_model"].format(p=p_text(in_model)) if in_model is not None else "")
        out.append((f"multiple.column:{r['column']}", text))
    if f.get("full model over the column limit"):
        out.append(("multiple.limit_full", T.LINES["multiple.limit_full"].format(limit=f["column limit"],
                                                                                 k=len(f["columns"]))))
    if f.get("not tested beyond the column limit"):
        out.append(("multiple.limit_stopped", T.LINES["multiple.limit_stopped"].format(
            limit=f["column limit"], cols=cols(f["not tested beyond the column limit"]))))
    return out + [("multiple.limits", T.LINES["multiple.limits"])]


def _diagnostics_lines(project: Project, c: Closed, f: dict) -> list[tuple[str, str]]:
    """«Examine the diagnostics» (decision 7 of file 17): what the tool read about a result, from its fields."""
    parts = []
    if "residuals read" in f:
        key = ("unread" if not f["residuals read"] else "bend_fan" if f["residuals bend"] and f["residuals fan out"]
               else "bend" if f["residuals bend"] else "fan" if f["residuals fan out"] else "fine")
        parts.append(T.DIAG[f"residuals.{key}"])
    far = (f.get("residuals beyond 2 residual standard deviations"), f.get("residuals beyond 3 residual standard "
                                                                           "deviations"))
    if None not in far:
        parts.append(T.DIAG["far"].format(n2=far[0], n3=far[1]))
    if f.get("vif"):
        parts.append(T.DIAG["vif"].format(terms=", ".join(f"`{v['term']}` {v['vif']}" for v in f["vif"]
                                                          if v["vif"] is not None)))
    spread = [g for g in f.get("groups") or [] if g["standard_deviation"] is not None]
    if spread:
        parts.append(T.DIAG["groups"].format(groups=groups_text(spread)))
    if f.get("spread ratio") is not None:
        parts.append(T.DIAG["ratio"].format(ratio=f["spread ratio"]))
    if "Levene p_value" in f:
        parts.append(T.DIAG["levene.yes" if f["spreads differ at 5% (Levene test of the tool)"] else "levene.no"]
                     .format(p=p_text(f["Levene p_value"])))
    source = next((x.item for x in project.closed if x.item.key == f["result read"]), None)
    name = item_name(source) if source is not None else f["result read"]
    return [(f"diagnostics:{c.item.part}", T.LINES["diagnostics"].format(name=name, parts="; ".join(parts)))]


LINE_WRITERS = {"profile": _profile_lines, "usability": _usability_lines, "level": _level_lines,
                "level_after": _level_lines, "shape": _shape_lines, "time_chart": _chart_lines,
                "second_chart": _chart_lines, "normality": _normality_lines, "capability": _capability_lines,
                "explore": _explore_lines, "pareto": _pareto_lines, "time_line": _time_line_lines,
                "comparison": _test_lines, "cause": _test_lines, "period": _test_lines, "chart": _drawn_lines,
                "multiple": _multiple_lines, "diagnostics": _diagnostics_lines}
OWN_NOT_DONE = ("comparison", "cause", "period", "time_chart", "second_chart")  # writers with their own «not done»


def line_of(project: Project, closed: Closed, fields: dict | None = None) -> list[tuple[str, str]]:
    """The lines of a closed action, written only from `fields` (by default its `facts`, the fields the model
    receives), so that the model and the delivery read the same numbers by construction. An action refused by the
    gates without a line of its own says so with the gates' message."""
    f = facts(project, closed) if fields is None else fields
    if not closed.done and closed.item.kind not in OWN_NOT_DONE:
        return [(f"np:{closed.item.key}", T.LINES["action.refused"].format(name=item_name(closed.item),
                                                                          reason=closed.reason.rstrip(".")))]
    return LINE_WRITERS[closed.item.kind](project, closed, f)


# --- the partial delivery (06 §6.1 as changed by decision 4 of file 17 §4): Python lines only --------------------------

def item_name(item) -> str:
    """The readable name of an item, never a tool code: the progress line, the partial delivery and the facts."""
    key = ((item.tool or "time_chart") if item.kind in ("time_chart", "second_chart", "chart") else
           "pair" if item.kind == "cause" and item.part else item.kind)
    return T.ITEM[key].format(col=cols(item.column.split(",")) if item.kind == "multiple" else item.column)


def partial_lines(project: Project, columns: list[str]) -> list[tuple[str, str]]:
    """06 §6.1 with decision 4 of file 17 §4: why the work stopped; every closed action with the same lines as the
    full delivery, the tests read at the threshold of the tests run (definitive, the work being over) with
    «exploratory»; the items not done and the person's comparison still open; how the work went. No conclusion, no
    stage suggestion, no model part."""
    read_outcomes(project, final=True)
    ending = project.ending if project.ending in PARTIAL_ENDINGS else "stopped"
    out = [("head.stopped", T.PARTIAL[f"head.{ending}"]), ("stopped", T.PARTIAL[f"intro.{ending}"]),
           ("head.done", T.PARTIAL["done.head"])]
    counted = [o for o in project.outcomes if o.kind in COUNTED]
    if counted:
        out.append(("threshold", T.LINES["threshold"].format(k=len(counted), thr=thr(ALPHA / len(counted)))))
    if project.stop:  # 06 §4.1: why the measure stops the work, as in the full delivery
        out.append((f"stop.{project.stop}", T.LINES[f"stop.{project.stop}"].format(y=project.sheet.measure_col)))
    for c in project.closed:
        out += line_of(project, c)
    if project.pending:
        out += [("head.not_done", T.PARTIAL["not_done.head"]),
                ("not_done", "; ".join(item_name(i) for i, _ in project.pending) + ".")]
    if comparison_open(project):
        out.append(("compare.open", T.LINES["compare.open"]))
    if project.sheet.cause_text and not project.worklist.define_missing:  # the person's explanation (06 §5.3)
        not_done = [c for c in project.closed if c.item.kind in TESTED and not c.done]
        out.append(("cause.status", _explanation(project, not_done, partial=True)))
    return out + path_lines(project) + [("reset", T.PARTIAL["reset"])]


def partial(project: Project, model, columns: list[str], cache: dict, language: str | None) -> Delivery:
    """The partial delivery: no model part, only the translation of the Python lines (one call); the model's texts of
    the choices stay as they are."""
    lines, trace = partial_lines(project, columns), []
    text = localized(model, cache, language or project.sheet.language, "\n\n".join(t for _, t in lines),
                     [own_texts(c) for c in project.choices], columns, trace, protect=True)
    return Delivery(lines, text, [f"translation: {t['outcome']}" for t in trace])
