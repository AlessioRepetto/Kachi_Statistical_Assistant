"""The work list due for a sheet and its data (06 §§3-5; 08 §4): a pure function, rules as plain tables. Every
item has stage, tool and complete arguments; the model never touches the list. `not_possible` closes an item
before any calculation; `when_supported` and `when_refused` mark the charts of 06 §5.1 and the second ways
of 06 §4.2."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.agent.dmaic_auto.sheet import Sheet, check

MAX_GROUPS = 10  # 06 §5: a column with more groups is not tested
MIN_PER_GROUP = 30  # 06 §5.2: means with at least 30 values per group, otherwise ranks
P_SAMPLE_EVENTS, P_SAMPLE_COUNT = 5, 20  # 06 §4.2: samples of the p chart
TEST = {"alpha": 0.05, "alternative": "two-sided"}


@dataclass(frozen=True)
class Item:
    stage: str  # "measure" or "analyze"
    kind: str  # profile, level, level_after, shape, time_chart, second_chart, normality, capability, explore, pareto,
    # time_line, comparison, cause, chart
    column: str | None
    tool: str | None
    args: dict[str, Any] = field(default_factory=dict)
    not_possible: str | None = None  # key of texts.NOT_POSSIBLE
    when_supported: str | None = None  # key of the test item this chart depends on
    reason: str = ""  # why this test (06 §5.2: the delivery always says which test and why)
    when_refused: str | None = None  # key of the chart this one replaces when the gates refuse it

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.column}"


@dataclass(frozen=True)
class WorkList:
    define_missing: tuple[str, ...]  # suggestion keys of Define (empty: Define closed)
    items: tuple[Item, ...] = ()
    added: dict[str, pd.Series] = field(default_factory=dict)  # columns Python adds to the person's table
    p_samples: dict[str, Any] = field(default_factory=dict)  # the p chart sample choice, for the delivery
    why: dict[str, tuple[str, dict]] = field(default_factory=dict)  # per added column: text key of the chat line, slots


def define_missing(sheet: Sheet, data: pd.DataFrame) -> tuple[str, ...]:
    """06 §3: effect and population need a quote of the person; Define is closed only with the measure too. The
    keys are those of `texts.SUGGEST` (delivery) and of the box's line `why.<key>` (`screen.stop_line`)."""
    effect = sheet.quoted(sheet.effect)
    measure = bool(sheet.measure_col) and sheet.measure_col in data.columns
    missing = []
    if not effect:
        missing.append("vague_effect")
    if not measure:
        missing.append("vague_effect" if effect else "how_to_measure")
    elif effect and not sheet.quoted(sheet.population):
        missing.append("missing_population")
    return tuple(dict.fromkeys(missing))


def reading(sheet: Sheet, data: pd.DataFrame, name: str) -> str:
    """06 §5: two values -> two groups; text -> categories; numeric with at most 10 values -> as the person chose."""
    values = data[name].dropna()
    distinct = values.nunique()
    if distinct == 2:
        return "two_groups"
    if not pd.api.types.is_numeric_dtype(values):
        return "categories"
    if distinct <= MAX_GROUPS:
        choice = sheet.columns[name].reading
        if choice not in ("groups", "numeric"):
            raise ValueError(f"Column {name} has at most 10 values: the sheet must say 'groups' or 'numeric'.")
        return "categories" if choice == "groups" else "numeric"
    return "numeric"


def _day_column(data: pd.DataFrame, order: str) -> str | None:
    if order not in data.columns or not pd.api.types.is_datetime64_any_dtype(data[order]):
        return None
    stamps = data[order].dropna()
    return order if (stamps == stamps.dt.normalize()).all() else f"{order}_date"


def p_samples(sheet: Sheet, data: pd.DataFrame) -> dict[str, Any]:
    """06 §4.2: subgroups, then days, weeks, months; the first with 5 events and 5 non-events, 20 samples."""
    event = data[sheet.measure_col] == sheet.event
    used = data[sheet.measure_col].notna()
    day = _day_column(data, sheet.order_col) if sheet.order_col else None
    candidates = [(name, "subgroups") for name in sheet.role_columns("subgroup")]
    if day:
        candidates += [(day, "days"), (f"{sheet.order_col}_week_start", "weeks"),
                       (f"{sheet.order_col}_month_start", "months")]
    tried = []
    for name, label in candidates:
        if name not in data.columns:
            continue
        groups = data.loc[used, name]
        count = int(groups.nunique())
        events = float(event[used].groupby(groups).sum().mean()) if count else 0.0
        others = float((~event[used]).groupby(groups).sum().mean()) if count else 0.0
        row = {"column": name, "label": label, "samples": count, "events": events, "others": others}
        if events >= P_SAMPLE_EVENTS and others >= P_SAMPLE_EVENTS and count >= P_SAMPLE_COUNT:
            return {"chosen": row, "discarded": tried}
        tried.append(row)
    return {"chosen": None, "discarded": tried}


def _numbered(data: pd.DataFrame, name: str, order: str | None) -> pd.Series:
    """A text subgroup code numbered in time order (first observation), only in the project copy (06 §4.2)."""
    first = data.groupby(name)[order].min() if order else pd.Series(range(data[name].nunique()),
                                                                     index=data[name].dropna().unique())
    rank = {code: number for number, code in enumerate(first.sort_values(kind="stable").index, 1)}
    return data[name].map(rank)


def streams(sheet: Sheet, data: pd.DataFrame) -> tuple[list, bool]:
    """Decision 6: the values of the stream column, and whether no instant of the order repeats within a value."""
    if not sheet.stream_col or not sheet.order_col:
        return [], True
    pairs = data[[sheet.stream_col, sheet.order_col]].dropna()
    return [_plain(v) for v in sorted(pairs[sheet.stream_col].unique(), key=str)], not pairs.duplicated().any()


def is_count(series: pd.Series) -> bool:
    """A count of defects per unit: non-negative whole numbers."""
    values = series.dropna()
    return (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and len(values) > 0
            and bool((values >= 0).all() and (values % 1 == 0).all()))


ASKED = {"mean": ("two_sample_ttest", "mean_asked"), "median": ("mann_whitney_test", "median_asked")}


def _two_group_test(sheet: Sheet, sizes: list[int]) -> tuple[str, str]:
    """06 §5.2 «Medie o ranghi»: the magnitude asked by the person holds for every column; with a yes/no measure the
    magnitude is the share and the rule of 30 values holds for each of the two outcomes."""
    if sheet.magnitude in ASKED:
        return ASKED[sheet.magnitude]
    kind = "outcomes" if sheet.measure_type == "yes_no" else "groups"
    return ("two_sample_ttest", f"{kind}_30") if min(sizes) >= MIN_PER_GROUP else ("mann_whitney_test",
                                                                                   f"{kind}_under_30")


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def stop_reason(sheet: Sheet, data: pd.DataFrame) -> str | None:
    """06 §4.1, after the profile: a measure with one value, pairs on different rows, an inadequate measure."""
    if any(data[c].dropna().nunique() < 2 for c in (sheet.pairs or (sheet.measure_col,))):
        return "no_values"
    if sheet.long_pairs:
        return "pairs_rows"
    return "inadequate" if sheet.reliability == "inadequate" or sheet.inadequate_part else None


def build(sheet: Sheet, data: pd.DataFrame) -> WorkList:
    """The list of the work due (06 §2): Define from the sheet; Measure and Analyze from the tables of 06."""
    check(sheet)
    missing = define_missing(sheet, data)
    if missing:
        return WorkList(define_missing=missing)
    yes_no, counts, event = sheet.measure_type == "yes_no", sheet.measure_type == "count", sheet.event
    added, why, samples = {}, {}, {}
    y = sheet.measure_col
    if sheet.pairs and not stop_reason(sheet, data):  # 06 §4.2: levels and exploration on the complete pairs
        before, after = sheet.pairs
        y = f"{before}_paired"
        for source, other in ((before, after), (after, before)):
            added[f"{source}_paired"] = data[source].where(data[other].notna())
            why[f"{source}_paired"] = ("paired", {"source": source, "other": other})
    count = {"label_col": y, "counted_label": event}
    level = y
    if yes_no and not stop_reason(sheet, data):  # 06 §4.2: the share of the person's event, whatever the column type
        level = f"{y}_event"
        added[level] = (data[y] == event).astype(int).where(data[y].notna())  # empty rows count neither way
        why[level] = ("event_flag", {"source": y, "event": event})
    items = [Item("measure", "profile", None, "data_quality_profile"),
             Item("measure", "level", level, "numeric_summary", {"columns": [level]})]
    if stop_reason(sheet, data):  # 06 §4.1: the work stops after the profile, nothing else is due
        return WorkList((), tuple(items))
    measure = lambda *a, **k: items.append(Item("measure", *a, **k))  # noqa: E731
    add = lambda *a, **k: items.append(Item("analyze", *a, **k))  # noqa: E731
    if sheet.pairs:  # 06 §4.2: the level after, on the same complete pairs and with the same tool as the level
        measure("level_after", f"{after}_paired", "numeric_summary", {"columns": [f"{after}_paired"]})
    order, values, form = sheet.order_col, *streams(sheet, data)

    def numbered(name: str | None) -> str | None:
        """06 §4.2: a text subgroup code numbered in time order, added to the person's table."""
        if name is None or pd.api.types.is_numeric_dtype(data[name]):
            return name
        added[f"{name}_n"], why[f"{name}_n"] = _numbered(data, name, order), ("numbered", {"source": name})
        return f"{name}_n"

    def two_groups(kind: str, name: str, value: str, group: str, a: Any, b: Any) -> None:
        """A test between two groups (06 §5.2) and, for a measure by groups, the boxplot of the table of charts."""
        if yes_no and value == y:
            add(kind, name, "two_proportion_test_dataset", {"outcome_col": y, "success_value": event,
                                                           "group_col": group, "group_a": a, "group_b": b, **TEST},
                reason="share_two_groups")
            return
        tool, why_test = _two_group_test(sheet, [int(data.loc[data[group] == g, value].notna().sum()) for g in (a, b)])
        args = {"value_col": value, "group_col": group, "group_a": a, "group_b": b, **TEST}
        add(kind, name, tool, {**args, "equal_var": False} if tool == "two_sample_ttest" else args, reason=why_test)
        add("chart", name, "boxplot_chart", {"column": value, "group_col": group},
            when_supported=None if kind == "comparison" else f"cause:{name}")

    def groups_test(kind: str, name: str, values: list) -> None:
        """06 §5.2: a column by groups, whole or a pair of its groups; what is not available closes «not possible»."""
        rule = ("count_groups" if counts else "variability" if sheet.magnitude == "variability" else
                "too_many_groups" if len(values) > MAX_GROUPS else None)
        if rule is None and len(values) > 2:
            rule = ("share_3_groups" if yes_no else "median_3_groups" if sheet.magnitude == "median" else
                    "ranks_3_groups" if sheet.magnitude == "unsaid" and min(
                        int(data.loc[data[name] == v, y].notna().sum()) for v in values) < MIN_PER_GROUP else None)
        if rule:
            add(kind, name, None, not_possible=rule)
        elif len(values) == 2:
            two_groups(kind, name, y, name, *values)
        else:  # mean asked, or not said with every group of at least 30 values (06 §5.2, 27 November)
            add(kind, name, "one_way_anova", {"response_col": y, "group_col": name, "alpha": 0.05},
                reason="three_groups")
            add("chart", name, "boxplot_chart", {"column": y, "group_col": name},
                when_supported=None if kind == "comparison" else f"cause:{name}")

    # level, shape, time, specifications (06 §4.2)
    if not yes_no and not counts:
        measure("shape", y, "histogram_chart", {"column": y})
    if yes_no and (order or sheet.role_columns("subgroup")):
        samples = p_samples(sheet, data)
        chosen = samples["chosen"]
        if chosen is None:
            measure("time_chart", y, "p_chart", not_possible="few_events")
        else:
            column = numbered(chosen["column"]) if chosen["label"] == "subgroups" else chosen["column"]
            measure("time_chart", y, "p_chart", {"input_mode": "bernoulli", "defective_col": y, "counted_label": event,
                                                 "order_mode": "column", "order_col": column})
    elif order and counts and not sheet.exposure_constant:
        measure("time_chart", y, "c_chart", not_possible="exposure")
    elif order and not form:
        measure("time_chart", y, None, not_possible="stream_ties")
    elif order:
        targets = [y] if not values else [f"{y}_{v}" for v in values]
        for column, value in zip(targets, values):
            added[column] = data[y].where(data[sheet.stream_col] == value)
            why[column] = ("stream", {"source": y, "stream": sheet.stream_col})
        subgroup = numbered(next(iter(sheet.role_columns("subgroup")), None))
        timed = {"order_mode": "column", "order_col": order}
        for column in targets:
            series = added.get(column, data[y]).dropna()
            centre = float(series.mean()) if len(series) else 0.0
            if counts and centre + 3 * math.sqrt(centre) < 1:  # one defect beyond the upper limit by construction
                measure("time_chart", column, "c_chart", not_possible="rare_counts")
            elif counts:
                measure("time_chart", column, "c_chart", {"count_col": column, "constant_opportunity_confirmed": True,
                                                          **timed})
            elif subgroup:
                measure("time_chart", column, "xbar_r_chart", {"value_col": column, "subgroup_col": subgroup,
                                                               "rational_subgroups_confirmed": True, **timed})
                measure("second_chart", column, "imr_chart", {"value_col": column, **timed},
                        when_refused=f"time_chart:{column}")
            else:
                measure("time_chart", column, "imr_chart", {"value_col": column, **timed})
    if sheet.specs and sheet.measure_type == "numeric":
        limits = {k: v for k, v in zip(("lsl", "usl"), sheet.specs) if v is not None}
        measure("normality", y, "normality_anderson", {"column": y})
        measure("capability", y, "normal_capability", {"value_col": y, **limits})
    # exploration (06 §5.1)
    causes = sheet.role_columns("cause")
    readings = {name: reading(sheet, data, name) for name in causes}
    for name in causes:
        if readings[name] != "numeric":
            add("explore", name, "grouped_numeric_summary",
                {"group_col": name, **count} if yes_no else {"numeric_col": y, "group_col": name})
        elif yes_no:
            add("explore", name, "grouped_numeric_summary", {"numeric_col": name, "group_col": y})
        else:
            add("explore", name, "correlation_matrix", {"columns": [y, name]})
    for name in sheet.role_columns("defect_type"):
        if yes_no:
            add("pareto", name, "pareto_analysis", {"category_col": name, **count})
        elif counts:  # categories with no defect have a zero count and vanish
            add("pareto", name, "pareto_analysis", {"category_col": name, "count_col": y})
        else:  # decision 4: the rows with a defect, without the person's «no defect» value
            none = sheet.no_defect[1] if sheet.no_defect and sheet.no_defect[0] == name else None
            flag = f"{name}_defect"
            added[flag] = (data[name].notna() & (data[name] != none)).astype(int)
            why[flag] = ("defect", {"source": name})
            add("pareto", name, "pareto_analysis", {"category_col": name, "count_col": flag})
    if order and causes:  # 07 case 14: without possible causes the work stops before the exploration
        add("time_line", y, "line_chart", {"x_col": _day_column(data, order), **count, "label_measure": "share"}
            if yes_no else {"x_col": order, "y_col": y, **({"group_col": sheet.stream_col} if values and form else {})})
    # verification (06 §5.2)
    if sheet.pairs:
        n = int(added[y].notna().sum())
        tool, reason = {"mean": ("paired_ttest", "mean_asked"), "median": ("wilcoxon_test", "median_asked")}.get(
            sheet.magnitude) or (("paired_ttest", "pairs_30") if n >= MIN_PER_GROUP else ("wilcoxon_test",
                                                                                          "pairs_under_30"))
        rule = "variability" if sheet.magnitude == "variability" else None
        add("comparison", before, None if rule else tool, {} if rule else {"before_col": before, "after_col": after,
                                                                           "rows_are_pairs": True, **TEST},
            not_possible=rule, reason=reason)
        add("chart", before, "scatter_chart", {"x_col": before, "y_col": after})
    elif sheet.reference_value is not None:
        n, ref = int(data[y].notna().sum()), sheet.reference_value
        if yes_no:
            add("comparison", y, "one_proportion_test_dataset", {"outcome_col": y, "success_value": event,
                                                                 "target_prop": ref, **TEST}, reason="share_reference")
        elif counts or sheet.magnitude in ("median", "variability") or (sheet.magnitude == "unsaid"
                                                                        and n < MIN_PER_GROUP):
            add("comparison", y, None, not_possible="count_reference" if counts else "variability" if
                sheet.magnitude == "variability" else "median_reference" if sheet.magnitude == "median" else
                "ranks_reference")
        else:
            add("comparison", y, "one_sample_ttest", {"column": y, "target": ref, **TEST},
                reason="mean_asked" if sheet.magnitude == "mean" else "reference_30")
    elif sheet.comparison_col:
        col = sheet.comparison_col
        groups = ([sheet.worse_group, sheet.other_group] if sheet.other_group is not None else
                  [_plain(v) for v in sorted(data[col].dropna().unique(), key=str)])
        if sheet.other_group is None and len(groups) == 2:  # a pair: the expected worse group first, if any
            groups.sort(key=lambda g: g != sheet.worse_group)
        groups_test("comparison", col, groups)
    compared = None if sheet.pairs or sheet.reference_value is not None else sheet.comparison_col  # the item above
    for name in causes:
        values = [_plain(v) for v in sorted(data[name].dropna().unique(), key=str)]
        if name == compared and (sheet.other_group is None or set(values) == {sheet.worse_group, sheet.other_group}):
            continue  # same groups as the person's comparison: no second item (06 §5.2)
        if sheet.pairs or sheet.magnitude == "variability" or (counts and readings[name] == "numeric"):
            add("cause", name, None, not_possible="pairs_difference" if sheet.pairs else "variability_causes" if
                sheet.magnitude == "variability" else "count_numeric")
        elif readings[name] == "numeric" and yes_no:  # the column between the two outcomes (decision 15)
            other = next(_plain(v) for v in data[y].dropna().unique() if v != event)
            two_groups("cause", name, name, y, event, other)
        elif readings[name] == "numeric":
            add("cause", name, "simple_linear_regression", {"y_col": y, "x_col": name, "alpha": 0.05},
                reason="regression_median" if sheet.magnitude == "median" else "regression")
            add("chart", name, "scatter_chart", {"x_col": name, "y_col": y}, when_supported=f"cause:{name}")
        else:
            groups_test("cause", name, values)
    return WorkList(define_missing=(), items=tuple(items), added=added, p_samples=samples, why=why)
