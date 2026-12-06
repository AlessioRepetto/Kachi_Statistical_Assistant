"""The builders of the work (06 §§3-5; 08 §4; file 17, step A): for an action and its parameters, the complete items
with the rules of file 06 (means or ranks, 30 values, the p chart and its samples, the c chart, «not possible» with
its reason). Every item has stage, tool and complete arguments; the model never touches them. `not_possible` closes an
item before any calculation; `when_supported` and `when_refused` mark the charts of 06 §5.1 and the second ways of
06 §4.2. `build`, made of the same builders in the order of 06, gives the columns added at the confirmation, the
samples of the p chart and the reference of the tests of the builders; the page runs the cycle of `choice.py`."""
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
BEFORE, AFTER = "before", "after"  # the two values of the column of a pair of periods
PERIOD_PARTS = ("date", "week_start", "month_start")  # the period columns of a date the session adds (`{order}_{part}`)


@dataclass(frozen=True)
class Item:
    stage: str  # "measure" or "analyze"
    kind: str  # profile, level, level_after, shape, time_chart, second_chart, normality, capability, explore, pareto,
    # time_line, comparison, cause, chart; from the menu also usability, multiple, period, diagnostics
    column: str | None
    tool: str | None
    args: dict[str, Any] = field(default_factory=dict)
    not_possible: str | None = None  # key of texts.NOT_POSSIBLE
    when_supported: str | None = None  # key of the test item this chart depends on
    reason: str = ""  # why this test (06 §5.2: the delivery always says which test and why)
    when_refused: str | None = None  # key of the chart this one replaces when the gates refuse it
    part: str | None = None  # a pair of groups, a change of the mean, a result read: the same column, another item

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.column}" + (f":{self.part}" if self.part else "")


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


def _group_text(value: Any) -> str:
    """A value of a numeric column written as a group, as the column writes it: `1`, not `1.0`, for a whole number."""
    value = _plain(value)
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def values_of(data: pd.DataFrame, name: str) -> list:
    """The values of a column with their type, in the order the list uses (as text)."""
    return [_plain(v) for v in sorted(data[name].dropna().unique(), key=str)]


def stop_reason(sheet: Sheet, data: pd.DataFrame) -> str | None:
    """06 §4.1, after the profile: a measure with one value, pairs on different rows, an inadequate measure."""
    if any(data[c].dropna().nunique() < 2 for c in (sheet.pairs or (sheet.measure_col,))):
        return "no_values"
    if sheet.long_pairs:
        return "pairs_rows"
    return "inadequate" if sheet.reliability == "inadequate" or sheet.inadequate_part else None


class Builder:
    """The builders of the items for one sheet and its data (file 17, step A). Each method returns the items of an
    action with its parameters; the columns an action needs in the person's table are collected in `added` (with
    the text key of their chat line in `why`), in the order of the fixed list. Only for a sheet past Define."""

    def __init__(self, sheet: Sheet, data: pd.DataFrame):
        check(sheet)
        s = self.sheet = sheet
        self.data, self.added, self.why, self.samples = data, {}, {}, {}
        self.stop = stop_reason(sheet, data)
        self.yes_no, self.counts, self.event = s.measure_type == "yes_no", s.measure_type == "count", s.event
        y = s.measure_col
        if s.pairs and not self.stop:  # 06 §4.2: levels and exploration on the complete pairs
            before, after = s.pairs
            y = f"{before}_paired"
            for source, other in ((before, after), (after, before)):
                self.added[f"{source}_paired"] = data[source].where(data[other].notna())
                self.why[f"{source}_paired"] = ("paired", {"source": source, "other": other})
        self.y, self.level_col = y, y
        self.count = {"label_col": y, "counted_label": self.event}
        if self.yes_no and not self.stop:  # 06 §4.2: the share of the person's event, whatever the column type
            self.level_col = f"{y}_event"
            self.added[self.level_col] = (data[y] == self.event).astype(int).where(data[y].notna())  # empty: neither
            self.why[self.level_col] = ("event_flag", {"source": y, "event": self.event})
        self.order = s.order_col
        self.values, self.form = streams(s, data)
        self.causes = s.role_columns("cause")
        self._readings: dict[str, str] | None = None

    @property
    def readings(self) -> dict[str, str]:
        """06 §5: how each possible cause is read (two groups, categories, numeric)."""
        if self._readings is None:
            self._readings = {name: reading(self.sheet, self.data, name) for name in self.causes}
        return self._readings

    @property
    def compared(self) -> str | None:
        """The column of the person's comparison between groups (never with pairs or a reference, §34)."""
        s = self.sheet
        return None if s.pairs or s.reference_value is not None else s.comparison_col

    def same_as_comparison(self, name: str, groups: list) -> bool:
        """06 §5.2: a cause test with the same groups as the person's comparison is not a second item."""
        s = self.sheet
        return name == self.compared and (s.other_group is None or set(groups) == {s.worse_group, s.other_group})

    def numbered(self, name: str | None) -> str | None:
        """06 §4.2: a text subgroup code numbered in time order, added to the person's table."""
        if name is None or pd.api.types.is_numeric_dtype(self.data[name]):
            return name
        self.added[f"{name}_n"], self.why[f"{name}_n"] = _numbered(self.data, name, self.order), ("numbered",
                                                                                                    {"source": name})
        return f"{name}_n"

    # --- Measure (06 §4) ------------------------------------------------------------------------------------------

    def profile(self) -> list[Item]:
        """The data profile: the only fixed item, run before the first choice (file 16 §5.1, §7)."""
        return [Item("measure", "profile", None, "data_quality_profile")]

    def level(self) -> list[Item]:
        """06 §4.2: the starting level; for pairs also the level after, on the same complete pairs and tool."""
        items = [Item("measure", "level", self.level_col, "numeric_summary", {"columns": [self.level_col]})]
        if self.sheet.pairs and not self.stop:
            after = f"{self.sheet.pairs[1]}_paired"
            items.append(Item("measure", "level_after", after, "numeric_summary", {"columns": [after]}))
        return items

    def shape(self) -> list[Item]:
        """06 §4.2: the histogram of a numeric measure (not due for a yes/no measure or a count)."""
        if self.yes_no or self.counts:
            return []
        return [Item("measure", "shape", self.y, "histogram_chart", {"column": self.y})]

    def time(self) -> list[Item]:
        """06 §4.2: the chart over time of the measure (p chart and its samples, c chart, subgroups with the second
        way, individuals; a chart per parallel process), or «not possible» with its reason."""
        s, y, order, items = self.sheet, self.y, self.order, []
        measure = lambda *a, **k: items.append(Item("measure", *a, **k))  # noqa: E731
        if self.yes_no and (order or s.role_columns("subgroup")):
            self.samples = p_samples(s, self.data)
            chosen = self.samples["chosen"]
            if chosen is None:
                measure("time_chart", y, "p_chart", not_possible="few_events")
            else:
                column = self.numbered(chosen["column"]) if chosen["label"] == "subgroups" else chosen["column"]
                measure("time_chart", y, "p_chart", {"input_mode": "bernoulli", "defective_col": y,
                                                     "counted_label": self.event, "order_mode": "column",
                                                     "order_col": column})
        elif order and self.counts and not s.exposure_constant:
            measure("time_chart", y, "c_chart", not_possible="exposure")
        elif order and not self.form:
            measure("time_chart", y, None, not_possible="stream_ties")
        elif order:
            targets = [y] if not self.values else [f"{y}_{v}" for v in self.values]
            for column, value in zip(targets, self.values):
                self.added[column] = self.data[y].where(self.data[s.stream_col] == value)
                self.why[column] = ("stream", {"source": y, "stream": s.stream_col})
            subgroup = self.numbered(next(iter(s.role_columns("subgroup")), None))
            timed = {"order_mode": "column", "order_col": order}
            for column in targets:
                series = (self.added[column] if column in self.added else self.added[y] if y in self.added
                          else self.data[y]).dropna()  # for pairs `y` is the column Python added (06 §4.2)
                centre = float(series.mean()) if len(series) else 0.0
                if self.counts and centre + 3 * math.sqrt(centre) < 1:  # one defect beyond the upper limit
                    measure("time_chart", column, "c_chart", not_possible="rare_counts")
                elif self.counts:
                    measure("time_chart", column, "c_chart", {"count_col": column,
                                                              "constant_opportunity_confirmed": True, **timed})
                elif subgroup:
                    measure("time_chart", column, "xbar_r_chart", {"value_col": column, "subgroup_col": subgroup,
                                                                   "rational_subgroups_confirmed": True, **timed})
                    measure("second_chart", column, "imr_chart", {"value_col": column, **timed},
                            when_refused=f"time_chart:{column}")
                else:
                    measure("time_chart", column, "imr_chart", {"value_col": column, **timed})
        return items

    def capability(self) -> list[Item]:
        """06 §4.2: with the person's specification limits and a numeric measure, normality, then capability."""
        s = self.sheet
        if not (s.specs and s.measure_type == "numeric"):
            return []
        limits = {k: v for k, v in zip(("lsl", "usl"), s.specs) if v is not None}
        return [Item("measure", "normality", self.y, "normality_anderson", {"column": self.y}),
                Item("measure", "capability", self.y, "normal_capability", {"value_col": self.y, **limits})]

    def usability(self, name: str) -> list[Item]:
        """«Verifica l'utilizzabilità dei dati» on a column pertinent to the question: count and missing values of a
        numeric column, or of a column of text, categories or dates (file 16 §5.1, §3)."""
        numeric = pd.api.types.is_numeric_dtype(self.data[name]) and not pd.api.types.is_bool_dtype(self.data[name])
        return [Item("measure", "usability", name, "numeric_summary" if numeric else "categorical_summary",
                     {"columns": [name]})]

    # --- Analyze (06 §5) ------------------------------------------------------------------------------------------

    def explore(self, name: str) -> list[Item]:
        """06 §5.1: where the problem is concentrated, for a possible cause."""
        y = self.y
        if self.readings[name] != "numeric":
            args = {"group_col": name, **self.count} if self.yes_no else {"numeric_col": y, "group_col": name}
            return [Item("analyze", "explore", name, "grouped_numeric_summary", args)]
        if self.yes_no:
            return [Item("analyze", "explore", name, "grouped_numeric_summary", {"numeric_col": name, "group_col": y})]
        return [Item("analyze", "explore", name, "correlation_matrix", {"columns": [y, name]})]

    def pareto(self, name: str) -> list[Item]:
        """06 §5.1: the Pareto analysis of a defect type column."""
        y = self.y
        if self.yes_no:
            return [Item("analyze", "pareto", name, "pareto_analysis", {"category_col": name, **self.count})]
        if self.counts:  # categories with no defect have a zero count and vanish
            return [Item("analyze", "pareto", name, "pareto_analysis", {"category_col": name, "count_col": y})]
        none = self.sheet.no_defect[1] if self.sheet.no_defect and self.sheet.no_defect[0] == name else None
        flag = f"{name}_defect"  # decision 4: the rows with a defect, without the person's «no defect» value
        self.added[flag] = (self.data[name].notna() & (self.data[name] != none)).astype(int)
        self.why[flag] = ("defect", {"source": name})
        return [Item("analyze", "pareto", name, "pareto_analysis", {"category_col": name, "count_col": flag})]

    def time_line(self) -> list[Item]:
        """06 §5.1: the line over time, by the parallel processes if any (only with a confirmed order)."""
        if not self.order:
            return []
        args = ({"x_col": _day_column(self.data, self.order), **self.count, "label_measure": "share"} if self.yes_no
                else {"x_col": self.order, "y_col": self.y,
                      **({"group_col": self.sheet.stream_col} if self.values and self.form else {})})
        return [Item("analyze", "time_line", self.y, "line_chart", args)]

    def _two_groups(self, items: list, kind: str, name: str, value: str, group: str, a: Any, b: Any,
                    part: str | None = None) -> None:
        """A test between two groups (06 §5.2) and, for a measure by groups, the boxplot of the table of charts."""
        add = lambda *x, **k: items.append(Item("analyze", *x, part=part, **k))  # noqa: E731
        if self.yes_no and value == self.y:
            add(kind, name, "two_proportion_test_dataset", {"outcome_col": self.y, "success_value": self.event,
                                                           "group_col": group, "group_a": a, "group_b": b, **TEST},
                reason="share_two_groups")
            return
        data = self.data if group in self.data.columns else self.data.assign(**{group: self.added[group]})
        tool, why = _two_group_test(self.sheet, [int(data.loc[data[group] == g, value].notna().sum()) for g in (a, b)])
        args = {"value_col": value, "group_col": group, "group_a": a, "group_b": b, **TEST}
        add(kind, name, tool, {**args, "equal_var": False} if tool == "two_sample_ttest" else args, reason=why)
        add("chart", name, "boxplot_chart", {"column": value, "group_col": group},
            when_supported=None if kind == "comparison" else f"{kind}:{name}" + (f":{part}" if part else ""))

    def _groups_test(self, items: list, kind: str, name: str, values: list) -> None:
        """06 §5.2: a column by groups, whole or a pair of its groups; what is not available closes «not possible»."""
        s, y = self.sheet, self.y
        rule = ("count_groups" if self.counts else "variability" if s.magnitude == "variability" else
                "too_many_groups" if len(values) > MAX_GROUPS else None)
        if rule is None and len(values) > 2:
            rule = ("share_3_groups" if self.yes_no else "median_3_groups" if s.magnitude == "median" else
                    "ranks_3_groups" if s.magnitude == "unsaid" and min(
                        int(self.data.loc[self.data[name] == v, y].notna().sum()) for v in values) < MIN_PER_GROUP
                    else None)
        if rule:
            items.append(Item("analyze", kind, name, None, not_possible=rule))
        elif len(values) == 2:
            self._two_groups(items, kind, name, y, name, *values)
        else:  # mean asked, or not said with every group of at least 30 values (06 §5.2, 27 November)
            items.append(Item("analyze", kind, name, "one_way_anova", {"response_col": y, "group_col": name,
                                                                       "alpha": 0.05}, reason="three_groups"))
            items.append(Item("analyze", "chart", name, "boxplot_chart", {"column": y, "group_col": name},
                              when_supported=None if kind == "comparison" else f"cause:{name}"))

    def comparison(self) -> list[Item]:
        """06 §5.2: the person's comparison: pairs, a reference value, or the groups of a column."""
        s, y, event, items = self.sheet, self.y, self.event, []
        add = lambda *a, **k: items.append(Item("analyze", *a, **k))  # noqa: E731
        if s.pairs:
            before, after = s.pairs
            n = int(self.added[y].notna().sum())
            tool, reason = {"mean": ("paired_ttest", "mean_asked"), "median": ("wilcoxon_test", "median_asked")}.get(
                s.magnitude) or (("paired_ttest", "pairs_30") if n >= MIN_PER_GROUP else ("wilcoxon_test",
                                                                                          "pairs_under_30"))
            rule = "variability" if s.magnitude == "variability" else None
            add("comparison", before, None if rule else tool, {} if rule else {
                "before_col": before, "after_col": after, "rows_are_pairs": True, **TEST}, not_possible=rule,
                reason=reason)
            add("chart", before, "scatter_chart", {"x_col": before, "y_col": after})
        elif s.reference_value is not None:
            n, ref = int(self.data[y].notna().sum()), s.reference_value
            if self.yes_no:
                add("comparison", y, "one_proportion_test_dataset", {"outcome_col": y, "success_value": event,
                                                                     "target_prop": ref, **TEST},
                    reason="share_reference")
            elif self.counts or s.magnitude in ("median", "variability") or (s.magnitude == "unsaid"
                                                                             and n < MIN_PER_GROUP):
                add("comparison", y, None, not_possible="count_reference" if self.counts else "variability" if
                    s.magnitude == "variability" else "median_reference" if s.magnitude == "median" else
                    "ranks_reference")
            else:
                add("comparison", y, "one_sample_ttest", {"column": y, "target": ref, **TEST},
                    reason="mean_asked" if s.magnitude == "mean" else "reference_30")
        elif s.comparison_col:
            col = s.comparison_col
            groups = ([s.worse_group, s.other_group] if s.other_group is not None else values_of(self.data, col))
            if s.other_group is None and len(groups) == 2:  # a pair: the expected worse group first, if any
                groups.sort(key=lambda g: g != s.worse_group)
            self._groups_test(items, "comparison", col, groups)
        return items

    def cause(self, name: str) -> list[Item]:
        """06 §5.2: the test of a possible cause, whole column (pairs of Tukey with three or more groups)."""
        s, y, items = self.sheet, self.y, []
        if s.pairs or s.magnitude == "variability" or (self.counts and self.readings[name] == "numeric"):
            return [Item("analyze", "cause", name, None, not_possible="pairs_difference" if s.pairs else
                         "variability_causes" if s.magnitude == "variability" else "count_numeric")]
        if self.readings[name] == "numeric" and self.yes_no:  # the column between the two outcomes (decision 15)
            other = next(_plain(v) for v in self.data[y].dropna().unique() if v != self.event)
            self._two_groups(items, "cause", name, name, y, self.event, other)
        elif self.readings[name] == "numeric":
            items.append(Item("analyze", "cause", name, "simple_linear_regression", {"y_col": y, "x_col": name,
                                                                                     "alpha": 0.05},
                              reason="regression_median" if s.magnitude == "median" else "regression"))
            items.append(Item("analyze", "chart", name, "scatter_chart", {"x_col": name, "y_col": y},
                              when_supported=f"cause:{name}"))
        else:
            self._groups_test(items, "cause", name, values_of(self.data, name))
        return items

    def pair(self, name: str, a: Any, b: Any) -> list[Item]:
        """A pair of groups of a possible cause with more than a pair of groups (file 17, step A: «confronta i gruppi
        di una colonna ... oppure due gruppi»): the test of 06 §5.2 for a pair, with the same «not possible»."""
        s, items, part = self.sheet, [], f"{a}|{b}"
        rule = ("pairs_difference" if s.pairs else "variability_causes" if s.magnitude == "variability" else
                "count_groups" if self.counts else None)
        if rule:
            return [Item("analyze", "cause", name, None, not_possible=rule, part=part)]
        self._two_groups(items, "cause", name, self.y, name, a, b, part=part)
        return items

    def multiple(self, columns: list[str]) -> list[Item]:
        """«Distingui spiegazioni concorrenti» (correction 8 of file 15): the candidate columns of a multiple regression,
        run by `run.select` with the formal method of file 17 (full model, otherwise forward selection). A numeric
        column the person reads by groups goes in as a text copy `<column>_groups`, added to the person's table: the
        tool would read the column as a number (user decision of 2 December 2026). `Item.column` keeps the original
        names, in the order of `x_cols`."""
        names = sorted(columns, key=list(self.data.columns).index)
        x_cols = [self._as_groups(c) if self.readings.get(c) == "categories"
                  and pd.api.types.is_numeric_dtype(self.data[c]) else c for c in names]
        return [Item("analyze", "multiple", ",".join(names), "multiple_linear_regression",
                     {"y_col": self.y, "x_cols": x_cols, "alpha": 0.05})]

    def _as_groups(self, name: str) -> str:
        copy = f"{name}_groups"
        self.added[copy] = self.data[name].map(_group_text, na_action="ignore")
        self.why[copy] = ("groups", {"source": name})
        return copy

    def period(self, order: str, split: Any, group: Any = None) -> list[Item]:
        """«Confronta due periodi» after a change of the mean found by a chart (correction 9 of file 15): a column of
        the person's table with «before» and «after» the first point of the new segment (empty without an order, and
        outside the process of the change when the line is by process), then the test of 06 §5.2 for a pair."""
        data, s, items = self.data, self.sheet, []
        stamp = pd.Timestamp(split) if pd.api.types.is_datetime64_any_dtype(data[order]) else float(split)
        label = str(split)[:19].replace(":", "").replace(" ", "_").replace("-", "")
        name = f"{self.y}_period_{label}" + (f"_{group}" if group is not None else "")
        periods = pd.Series(pd.NA, index=data.index, dtype=object)
        inside = data[order].notna() & (data[s.stream_col] == group if group is not None else True)
        periods[inside & (data[order] < stamp)] = BEFORE
        periods[inside & (data[order] >= stamp)] = AFTER
        self.added[name], self.why[name] = periods, ("period", {"source": order, "at": str(split)})
        part = str(split) + (f"|{group}" if group is not None else "")
        rule = ("count_groups" if self.counts else "variability" if s.magnitude == "variability" else
                "pairs_difference" if s.pairs else None)
        if rule:
            return [Item("analyze", "period", name, None, not_possible=rule, part=part)]
        self._two_groups(items, "period", name, self.y, name, BEFORE, AFTER, part=part)
        return items

    def diagnostics(self, key: str, column: str | None) -> list[Item]:
        """«Esamina la diagnostica» of a result already computed: a reading of what its tool returned, no new
        calculation (file 16 §5.1, §3)."""
        return [Item("analyze", "diagnostics", column, None, part=key)]


def build(sheet: Sheet, data: pd.DataFrame) -> WorkList:
    """Define from the sheet; Measure and Analyze from the builders, in the order of the tables of 06 (the fixed list
    of before file 17): the columns the confirmation adds (`added`, `why`), the samples of the p chart, and the
    reference of the tests of the builders. No longer the work the page runs (`choice.py`, file 17 step B)."""
    check(sheet)
    missing = define_missing(sheet, data)
    if missing:
        return WorkList(define_missing=missing)
    b = Builder(sheet, data)
    items = b.profile() + b.level()[:1]
    if b.stop:  # 06 §4.1: the work stops after the profile, nothing else is due
        return WorkList((), tuple(items))
    items += b.level()[1:] + b.shape() + b.time() + b.capability()
    b.readings  # noqa: B018  06 §5: an unresolved reading stops the list here, as before
    items += [i for name in b.causes for i in b.explore(name)]
    items += [i for name in sheet.role_columns("defect_type") for i in b.pareto(name)]
    if b.causes:  # 07 case 14: without possible causes the work stops before the exploration
        items += b.time_line()
    items += b.comparison()
    for name in b.causes:
        if b.same_as_comparison(name, values_of(data, name)):
            continue  # same groups as the person's comparison: no second item (06 §5.2)
        items += b.cause(name)
    return WorkList(define_missing=(), items=tuple(items), added=b.added, p_samples=b.samples, why=b.why)
