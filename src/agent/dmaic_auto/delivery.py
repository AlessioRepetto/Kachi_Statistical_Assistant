"""The delivery (06 §6; 08 §5): Python composes the lines in the fixed order, the model writes only `answer` and
`hypotheses`, Python checks them, and the Python lines reach the person's language through `app_texts.localized`.
Every line has a stable identifier, used by the tests."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agent.app_texts import localized
from src.agent.conversation import with_known_language
from src.agent.dmaic_auto import texts as T
from src.agent.dmaic_auto.run import (ALPHA, Outcome, Project, coefficient, metrics, no_direction, read_outcomes, rows,
                                      tukey_pairs)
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


def numeric_level(form: str, f: dict) -> str:
    """A level line of a numeric measure (the starting level, the level after), from the fields the model receives."""
    median = f["median"] + (" " + T.WHAT["no_interval.median"] if f.get("median interval available") is False else "")
    return form.format(y=f["column"], mean=f["mean"], median=median, std=f["standard_deviation"], n=f["values"],
                       interval=interval(f, missing=T.WHAT["no_interval.few_values"]))


def explored(project: Project, column: str) -> str:
    """The groups of a column from its exploration: shares, standard deviations or means, with counts."""
    result, s = project.result("explore", column), project.sheet
    if s.measure_type == "yes_no":
        return ", ".join(T.WHAT["share_group"].format(g=f"`{r[column]}`", share=pct(r["share of rows with the label"]),
                                                      x=r["rows with the label"], n=r["rows_with_value"])
                         for r in rows(result, "label_counts"))
    form, stat = (T.WHAT["std_group"], "std") if s.magnitude == "variability" else (T.WHAT["location_group"], "mean")
    return ", ".join(form.format(g=f"`{r[column]}`", v=num(r[stat]), n=r["count"])
                     for r in rows(result, "grouped_summary"))


def test_line(project: Project, o: Outcome) -> tuple[str, str]:
    """The line of a test, written from the same fields the model receives (`_figures`)."""
    s, f, tool = project.sheet, _figures(project, o), o.tool
    event, stat = f"`{s.measure_col}` = {s.event}", "median" if tool == "mann_whitney_test" else "mean"
    groups, ranks = f.get("groups", []), T.WHAT["no_interval.ranks"]
    difference = (T.WHAT["location_difference"].format(diff=f["difference"]) + interval(f, missing=ranks)
                  if "difference" in f else "")
    if "slope" in f:
        what = T.WHAT["regression"].format(y=s.measure_col, col=o.column, slope=f["slope"], interval=interval(f),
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
        what = T.WHAT["yes_no_x"].format(stat=stat, col=o.column, event=event, a=groups[0][stat], b=groups[1][stat],
                                         na=groups[0]["values"], nb=groups[1]["values"], diff=difference)
    else:
        what = T.WHAT["location"].format(stat=stat, y=s.measure_col, groups=", ".join(T.WHAT["location_group"].format(
            g=f"`{g['group']}`", v=g[stat], n=g["values"]) for g in groups)) + difference
    text = T.LINES["test"].format(col=o.column, what=what, test=T.TEST_NAME[tool], why=T.WHY[o.item.reason],
                                  p=pval(o.p), thr=thr(o.threshold) if o.kind == "cause" else "5%",
                                  outcome=T.OUTCOME[o.outcome])
    return ("compare" if o.kind == "comparison" else f"cause:{o.column}"), text


def tukey_line(o: Outcome) -> tuple[str, str]:
    """Decision 2: the pairs of groups of the ANOVA that differ at the threshold of the item."""
    pairs = ", ".join(T.WHAT["tukey_pair"].format(a=r["group1"], b=r["group2"], diff=num(r["meandiff"]),
                                                  interval=interval(bounds(r["lower"], r["upper"])),
                                                  p=pval(r["p-adj"])) for r in tukey_pairs(o.result, o.threshold))
    form = T.LINES["tukey"] if pairs else T.LINES["tukey.none"]
    return f"tukey:{o.column}", form.format(col=o.column, thr=thr(o.threshold), pairs=pairs)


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


def _not_possible(project: Project, c) -> str:
    """A test closed before the calculation (a rule of 06) or refused by the gates, with what the exploration saw."""
    text = (T.LINES["not_possible"].format(col=c.item.column, reason=T.NOT_POSSIBLE[c.item.not_possible])
            if c.item.not_possible else T.LINES["refused"].format(col=c.item.column, reason=c.reason))
    described = explored(project, c.item.column) if project.result("explore", c.item.column) else ""
    return f"{text.rstrip('.')}; {described}." if described else text


def limits_text(sheet, fill=str.format) -> str:
    """The specification limits with the column each was read from (decision 5); `fill` writes each fragment (the
    page passes its translations, `screen.say`)."""
    return ", ".join(fill(T.WHAT[f"spec_{side}"], v=num(v)) + (" " + fill(T.WHAT["spec_from"], col=c) if c else "")
                     for side, v, c in zip(("lower", "upper"), sheet.specs, sheet.spec_columns) if v is not None)


def normality_rejected(project: Project) -> bool | None:
    return next((r["reject_normality"] for r in rows(project.result("normality"), "anderson_levels")
                 if r["significance_level_pct"] == 5.0), None)


def chart_line(c) -> tuple[str, str]:
    """A chart over time of a numeric or count measure (06 §4.2): done, closed by a rule, or refused by the gates."""
    col, m = c.item.column, metrics(c.result)
    if c.done and c.item.tool == "c_chart":
        beyond = sum(r.get("rule") == BEYOND for r in rows(c.result, "violations"))
        return f"time:{col}", T.LINES["cchart"].format(col=col, n=m["n_units"], c=num(m["center"]), k=beyond)
    if c.done:
        form, n = (T.LINES["xbar"], m["n_subgroups"]) if c.item.tool == "xbar_r_chart" else (T.LINES["imr"], m["n"])
        return f"{c.item.kind}:{col}", form.format(col=col, n=n, viol=m["violations_total"])
    if c.item.not_possible:
        return f"time_np:{col}", T.LINES["chart.np"].format(col=col, reason=T.NOT_POSSIBLE[c.item.not_possible])
    return f"time_refused:{col}", T.LINES["time_refused"].format(col=col, reason=c.reason)


def stability(project: Project, charts) -> str:
    """02 §2: the stability the capability needs, as the charts over time of the measure found it (correction 3 of
    file 15): no order, no chart, signals, no signal, or only some charts possible."""
    if not project.sheet.order_col:
        return T.LINES["stability.no_order"]
    charts = [c for c in charts if c.item.tool != "p_chart"]
    done = [c for c in charts if c.done]
    if not done:
        return T.LINES["stability.no_chart"]
    if any(metrics(c.result).get("violations_total") for c in done):
        return T.LINES["stability.signals"]
    whole = {c.item.column for c in done} == {c.item.column for c in charts}
    return T.LINES["stability.none" if whole else "stability.partial"]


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


def python_lines(project: Project, columns: list[str]) -> list[tuple[str, str]]:
    """The Python lines in the fixed order of 06 §6, with every point the case touches."""
    s, wl, out = project.sheet, project.worklist, []
    add = lambda key, text: out.append((key, text))  # noqa: E731
    solution = s.solution and " ".join((T.LINES["solution"].format(text=s.solution),
                                        T.LINES["solution.define" if wl.define_missing else "solution.verify"]))
    if wl.define_missing:
        add("head.define", T.HEAD["define"])
        out += [("solution", solution)] if solution else []
        for key in wl.define_missing:
            add(f"s:{key}", T.SUGGEST[key])
        return out
    outcomes = sorted(project.outcomes, key=lambda o: o.p)
    comparison = next((o for o in outcomes if o.kind == "comparison"), None)
    causes = [o for o in outcomes if o.kind == "cause"]
    not_possible = [c for c in project.closed if c.item.kind == "cause" and not c.done]
    compare_np = [c for c in project.closed if c.item.kind == "comparison" and not c.done]
    charts = [c for c in project.closed if c.item.kind in CHARTS]
    pchart = next((c for c in charts if c.item.tool == "p_chart"), None)
    analyzed = not project.stop
    anova = comparison is not None and comparison.tool == "one_way_anova"
    # 1. the answer to the person's question
    add("head.answer", T.HEAD["answer"])
    if comparison is not None:
        add(*test_line(project, comparison))
        if comparison.tool in ("mann_whitney_test", "wilcoxon_test"):
            add("rank_note", T.LINES["rank_note"])
        if comparison.tool == "paired_ttest":
            add("app_method", T.LINES["app_method"])
        if anova:
            out += [tukey_line(comparison), ("tukey_note", T.LINES["tukey_note"])]
        if toward(project, comparison):
            add("toward_value", T.LINES["toward_value"].format(col=comparison.column, group=s.worse_group))
        elif ranks_unread(project, comparison):
            add("ranks_direction", T.LINES["ranks_direction"].format(col=comparison.column))
        elif direction_unsaid(project, comparison):
            add("direction_unsaid", T.LINES["direction_unsaid"].format(col=comparison.column, group=s.worse_group))
    for c in compare_np:
        add("compare.np" if c.item.not_possible else "compare.refused", _not_possible(project, c))
    if s.pairs and any(c.item.kind == "chart" and c.item.column == s.pairs[0] and c.done for c in project.closed):
        add("pairs.scatter", T.LINES["pairs.scatter"].format(before=s.pairs[0], after=s.pairs[1]))
    if analyzed and s.role_columns("cause") and not (s.comparison_col or s.pairs or s.reference_value is not None):
        add("no_comparison", T.LINES["no_comparison"])
    # 2. level and target
    add("head.level", T.HEAD["level"])
    level = level_figures(project)
    if project.stop:
        add(f"stop.{project.stop}", T.LINES[f"stop.{project.stop}"].format(y=s.measure_col))
    elif level and s.measure_type == "yes_no":
        add("level", T.LINES["level.share"].format(event=f"`{s.measure_col}` = {s.event}",
                                                   share=f"{level['share_percent']}%", x=level["events"],
                                                   n=level["rows"], interval=interval(level, "_percent", "%")))
        if "interval_low_percent" in level:
            add("share_method", T.LINES["share_method"])
    elif level:
        add("level", numeric_level(T.LINES["level.numeric"], level))
    level_after = level_figures(project, "level_after")  # for pairs, next to the starting level
    if level_after:
        add("level.after", numeric_level(T.LINES["level.after"], level_after))
    if s.pairs and level:
        before, after = (project.data[c].notna() for c in s.pairs)
        add("pairs.discarded", T.LINES["pairs.discarded"].format(n=level["values"], k=int((before ^ after).sum())))
    add("target", T.LINES["target"].format(target=s.target) if s.target else T.LINES["target.none"])
    if project.stop and solution:  # past Define but stopped in Measure: point 4 has only this line
        add("solution", solution)
    # 3. supported, then observed not confirmed, then not possible
    if analyzed and (causes or not_possible):
        add("head.results", T.HEAD["results"])
        k = len(causes)
        if k:
            add("threshold", T.LINES["threshold"].format(k=k, thr=thr(0.05 / k)))
        for o in sorted(causes, key=lambda o: o.outcome != "supported"):
            add(*test_line(project, o))
            if o.tool == "one_way_anova":
                add(*tukey_line(o))
        if not anova and any(o.tool == "one_way_anova" for o in causes):
            add("tukey_note", T.LINES["tukey_note"])
        between = [o.column for o in causes if o.threshold <= o.p < 0.05]
        if between:
            add("threshold.between", T.LINES["threshold.between"].format(cols=cols(between), k=k, thr=thr(0.05 / k)))
        for c in not_possible:
            add(f"np:{c.item.column}", _not_possible(project, c))
    if analyzed:
        for c in project.closed:
            if c.item.kind == "pareto" and c.done:
                top = ", ".join(f"`{r['category']}` {num(r['count'])}" for r in rows(c.result, "pareto"))
                form = T.LINES["pareto" if s.measure_type == "yes_no" else "pareto.defects"]
                add(f"pareto:{c.item.column}", form.format(col=c.item.column, top=top))
        if s.measure_type == "yes_no" and any(c.item.kind == "explore" for c in project.closed):
            add("share_limit", T.LINES["share_limit"])
        # 4. the person's explanation and the fixed sentence on the cause
        add("head.cause", T.HEAD["cause"])
        if s.cause_text:
            o = next((o for o in outcomes if o.column == s.cause_col), None)
            refused = next((c for c in not_possible + compare_np if c.item.column == s.cause_col), None)
            text = (T.LINES["cause.status"].format(text=s.cause_text, col=o.column, status=T.OUTCOME[o.outcome]) if o
                    else T.LINES["cause.not_possible"].format(  # the column is there: the reason of the results
                        text=s.cause_text, col=s.cause_col,
                        reason=T.NOT_POSSIBLE.get(refused.item.not_possible, refused.reason)) if refused
                    else T.LINES["cause.untestable"].format(text=s.cause_text))
            add("cause.status", text)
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
    if pchart is not None:
        for r in wl.p_samples.get("discarded", []):
            add("pchart.discarded", T.LINES["pchart.discarded"].format(label=r["label"], col=r["column"],
                                                                       ev=num(r["events"]), n=r["samples"]))
        if pchart.done:
            m = metrics(pchart.result)
            add("pchart", T.LINES["pchart"].format(label=wl.p_samples["chosen"]["label"], order=s.order_col,
                                                   n=m["n_samples"], ev=num(wl.p_samples["chosen"]["events"]),
                                                   viol=m["violations_total"]))
            mix = _mix(project, pchart.item.args["order_col"])
            if mix:
                add("pchart.mix", T.LINES["pchart.mix"].format(mix=mix))
        elif pchart.item.not_possible:
            add("pchart.none", T.LINES["pchart.none"])
        else:
            add("time_refused", T.LINES["time_refused"].format(col=s.measure_col, reason=pchart.reason))
    for c in charts:
        if c is not pchart:
            add(*chart_line(c))
    if any(c.done and c.item.tool == "c_chart" for c in charts):
        add("cchart.runs", T.LINES["cchart.runs"])
    capability, rejected = project.result("capability"), normality_rejected(project)
    if rejected is not None:
        add("normality", T.LINES["normal.no" if rejected else "normal.yes"])
    if capability:
        m = metrics(capability)
        add("capability", T.LINES["capability"].format(limits=limits_text(s), ppk=num(m["ppk"]),
                                                       out=m["observed_outside_limits"], n=m["n"])
            + " " + T.WHAT["no_interval.capability"])
        add("stability", stability(project, charts))
    if s.pairs and analyzed and s.role_columns("cause"):
        add("pairs.causes", T.LINES["pairs.causes"].format(col=s.pairs[0]))
    if s.change:
        add("change", T.LINES["change"].format(text=s.change))
    # 6. the suggestion of every point touched
    add("head.suggestions", T.HEAD["suggestions"])
    out += suggestions(project, comparison, causes, not_possible + compare_np, charts, bool(rejected and capability),
                       date_columns(project, columns))
    # 7. columns not used and methods not available
    add("head.unused", T.HEAD["unused"])
    unused = [c for c in columns if s.columns.get(c) is None
              or s.columns[c].role in ("identifier", "not_used", "part_of_measure")]
    add("unused", T.LINES["unused"].format(k=len(unused), cols=cols(unused)) if unused else T.LINES["unused.none"])
    methods = list(dict.fromkeys(T.MISSING_METHOD[c.item.not_possible] for c in not_possible + compare_np + charts
                                 if c.item.not_possible in T.MISSING_METHOD))
    if s.reliability != "adequate" or s.inadequate_part:
        methods.append(T.METHOD["attribute_agreement" if s.measure_type == "yes_no" else "gage_rr"])
    if analyzed and s.measure_type == "yes_no" and len(s.role_columns("cause")) > 1:
        methods.append(T.METHOD["logistic"])
    if pchart is not None and pchart.item.not_possible == "few_events":
        methods.append(T.METHOD["rare_events"])
    if any(c.done for c in charts):
        methods.append(T.METHOD["runs"])
    if rejected and capability:
        methods.append(T.METHOD["transformation"])
    if methods:
        add("methods", T.LINES["methods"].format(methods="; ".join(methods)))
    if analyzed and len(s.role_columns("cause")) > 1:
        add("interaction", T.LINES["interaction"])
    return out


def suggestions(project: Project, comparison, causes, not_possible, charts, nonnormal: bool,
                dates: list[str] = ()) -> list[tuple[str, str]]:
    """The tables «Fine del lavoro» of 06 §§3-5 and the small trial of 6.2, for every point touched."""
    s, out = project.sheet, []
    by = lambda outcome: [o.column for o in causes if o.outcome == outcome]  # noqa: E731
    supported = by("supported")
    if project.stop:
        text = (T.SUGGEST["inadequate_part"].format(text=s.inadequate_part) if project.stop == "inadequate"
                and s.inadequate_part else T.SUGGEST[project.stop])
        out.append((f"s:{project.stop}", text))
    else:
        if comparison is not None:
            out.append(("s:comparison", T.SUGGEST[comparison.outcome].format(cols=f"`{comparison.column}`")))
        regressions = [o.column for o in causes if o.outcome == "supported" and o.tool == "simple_linear_regression"]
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
    if tool == "one_way_anova":
        return {"groups": [{"group": r[o.column], "mean": num(r["mean"]), "values": r["count"]}
                           for r in rows(project.result("explore", o.column), "grouped_summary")],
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


def level_figures(project: Project, kind: str = "level") -> dict:
    """The starting level (or, for pairs, the level after: `kind` «level_after») as separate fields (08 §5), written
    in the level line and given to the model: the 95% interval of the mean (t, course 03a §4.2) or of the share
    (Wilson, from the application); a count has the interval of its mean from 30 values (03a §2), none below."""
    s, level = project.sheet, rows(project.result(kind), "numeric_summary")
    if not level:
        return {}
    r, n = level[0], int(level[0]["count"])
    if s.measure_type == "yes_no":
        out = {"column": s.measure_col, "event": s.event, "rows": n, "share_percent": points(r["mean"]),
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


def model_table(project: Project) -> list[dict]:
    """One row per item in separate fields (08 §5): numbers, true/false, names, the person's words."""
    s, table = project.sheet, []
    if project.worklist.define_missing:
        table.append({"stage": "Define", "effect in the person's words": s.quoted(s.effect),
                      "measure with its column": bool(s.measure_col), "solution proposed": bool(s.solution),
                      "calculations run": False})
    if project.stop:
        table.append({"stage": "Measure", "work stopped after the data profile": True,
                      "measure has the same value in every row": project.stop == "no_values",
                      "before and after on different rows": project.stop == "pairs_rows",
                      "person judged the measure inadequate": project.stop == "inadequate"})
    for kind, name in (("level", "starting level"), ("level_after", "level after")):
        level = level_figures(project, kind)
        if level:
            table.append({"stage": "Measure", name: True, **level})
    if project.result("capability"):
        m = metrics(project.result("capability"))
        table.append({"stage": "Measure", "capability": True, "lower_limit": s.specs[0], "upper_limit": s.specs[1],
                      "Ppk": num(m["ppk"]), "index computed with the overall standard deviation": True,
                      "values_outside_limits": m["observed_outside_limits"],
                      "normal distribution rejected at 5%": bool(normality_rejected(project)), **NO_INTERVAL})
    for c in project.closed:
        if c.item.kind in CHARTS and c.item.tool != "p_chart":
            table.append({"stage": "Measure", "chart over time": True, "column": c.item.column, "chart done": c.done,
                          **({"signals": metrics(c.result).get("violations_total")} if c.done else {})})
    table.append({"stage": "Define", "target known": True, "target in the person's words": s.target} if s.target
                 else {"stage": "Define", "target known": False})
    for o in sorted(project.outcomes, key=lambda o: o.p):
        row = {"stage": "Analyze", "person's comparison": o.kind == "comparison", "column": o.column,
               "test": T.MODEL_TEST_NAME[o.tool], **_figures(project, o), "p_value": _value(o.p),
               "threshold": thr(o.threshold) if o.kind == "cause" else "0.05",
               "difference confirmed by the test": o.outcome in ("supported", "contradicted")}
        table.append(row if o.kind != "comparison" else {**row, "goal is to stay at a value": True, "which group is "
                     "worse is read by the test": False} if toward(project, o) else
                     {**row, "which group is worse is read by the test": False} if direction_unread(project, o) else
                     {**row, "goes against the person's expectation": o.outcome == "contradicted"})
    stat = "std" if s.magnitude == "variability" else "mean"
    return table + [{"stage": "Analyze", "person's comparison": c.item.kind == "comparison", "column": c.item.column,
                     "test possible": False,  # the reason: Python line only
                     **({"groups": [{"group": r[c.item.column], "standard_deviation" if stat == "std" else "mean":
                                     num(r[stat]), "values": r["count"]}
                                    for r in rows(project.result("explore", c.item.column), "grouped_summary")]}
                        if project.result("explore", c.item.column) and s.measure_type != "yes_no" else {})}
                    for c in project.closed if c.item.kind in ("comparison", "cause") and not c.done]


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
    and `language` are the session's translations and known language (file 13, rows 3 and 6)."""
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
    own = []
    if answer:
        lines.insert(1, ("model.answer", answer))
        own.append(answer)
    after = ("compare", "toward_value", "ranks_direction", "direction_unsaid")  # the hypotheses go after these
    at = max((i for i, (k, _) in enumerate(lines) if k.startswith(("cause:", "tukey:")) or k in after),
             default=len(lines) - 1)
    for h in sorted(hypotheses, key=lambda h: p_of.get(h.column, 1.0), reverse=True):
        body = f"{h.mechanism.strip()} {h.alternative.strip()} {h.observation.strip()}"
        lines.insert(at + 1, (f"model.hyp:{h.column}", f"`{h.column}`: {body}"))
        own.append(body)
    trace: list[dict] = []
    text = localized(model, {} if cache is None else cache, language, "\n\n".join(t for _, t in lines), own, columns,
                     trace, protect=True)
    return Delivery(lines, text, log + [f"translation: {t['outcome']}" for t in trace])


# --- the page (10): the partial delivery after Stop, Python lines only (06 §6.1) -------------------------------------

def item_name(item) -> str:
    """The readable name of an item, never a tool code: the progress line and the partial delivery."""
    return T.ITEM[item.tool if item.kind in ("time_chart", "second_chart", "chart") else item.kind].format(
        col=item.column)


def partial_lines(project: Project, columns: list[str]) -> list[tuple[str, str]]:
    """06 §6.1: the items done with their main numbers, the person's comparison read at 5% (decided before the data),
    the cause tests with their p-value and no outcome, the items not done; no conclusion, no stage suggestion."""
    s, out = project.sheet, [("head.stopped", T.PARTIAL["head"]), ("stopped", T.PARTIAL["intro"]),
                             ("head.done", T.PARTIAL["done.head"])]
    project.outcomes = []
    read_outcomes(project)
    outcomes, tests = {o.item.key: o for o in project.outcomes}, []
    full = dict(python_lines(replace(project, outcomes=[]), columns))  # the level and p chart lines, as written there
    for c in project.closed:
        key, name = c.item.key, item_name(c.item)
        if not c.done:
            text = (T.PARTIAL["not_possible"].format(name=name, reason=T.NOT_POSSIBLE[c.item.not_possible])
                    if c.item.not_possible else T.PARTIAL["refused"].format(name=name, reason=c.reason.rstrip(".")))
            out.append((f"np:{key}", text))
        elif key in outcomes and (c.item.kind == "comparison" or project.read):  # every test done: full threshold
            out.append(test_line(project, outcomes[key]))
        elif c.item.kind == "cause" and key in outcomes:
            tests.append((f"cause:{c.item.column}", T.PARTIAL["cause_test"].format(
                col=c.item.column, test=T.TEST_NAME[c.item.tool], p=pval(outcomes[key].p))))
        else:
            line = (chart_line(c)[1] if c.item.kind in CHARTS and c.item.tool != "p_chart" else
                    full.get({"level": "level", "level_after": "level.after", "time_chart": "pchart"}.get(
                        c.item.kind, "")))
            out.append((f"done:{key}", line or T.PARTIAL["done"].format(name=name)))
    if tests:
        out += [("tests_not_read", T.PARTIAL["tests_not_read"]), *tests]
    if project.queue:
        out += [("head.not_done", T.PARTIAL["not_done.head"]),
                ("not_done", "; ".join(item_name(i) for i in project.queue) + ".")]
    return out + [("reset", T.PARTIAL["reset"])]


def partial(project: Project, model, columns: list[str], cache: dict, language: str | None) -> Delivery:
    """The partial delivery: no model part, only the translation of the Python lines (one call)."""
    lines, trace = partial_lines(project, columns), []
    text = localized(model, cache, language or project.sheet.language, "\n\n".join(t for _, t in lines), [], columns,
                     trace, protect=True)
    return Delivery(lines, text, [f"translation: {t['outcome']}" for t in trace])
