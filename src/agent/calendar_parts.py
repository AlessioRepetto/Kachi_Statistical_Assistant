"""Repeating calendar parts (day of the month, week number, month without the year…) used as group, factor or order.

A derived part is recognised only by the marks the application wrote when it created it (`dates.repeating_use`),
never by a name or by its values. Every column parameter of every registered tool has a role here, kept complete by a
test: a group gets a fixed warning in its result when a value joins different cycles; the order or the subgroups of a
control chart are refused when the order would not follow time. A P chart of 0/1 rows ordered by a date with clock
times is not refused (each exact time can be a lot inspected together) but its result says what its samples are."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import Issue, IssueCode
from src.data.dates import RepeatingUse, period_part, repeating_use

MARK = "a calendar part, not a period"
INSTANT_MARK = "samples by exact time, not by period"
# part -> (what it is, its cycles, the period a person usually means). No «one … per» and no «of the day»: translations
# wrote them as the digit 1 (Japanese, live 2026-11-05), and a translation that adds a number is not kept.
PART_WORDS = {
    "quarter": ("quarter number", "years", "year and quarter"),
    "month": ("month number", "years", "year and month"),
    "iso_week": ("ISO week number", "years", "year and week"),
    "day": ("day of the month", "months", "calendar date"),
    "weekday": ("day of the week", "weeks", "calendar date"),
    "hour": ("clock hour", "days", "date and hour"),
    "minute": ("clock minute", "hours", "date, hour and minute"),
}

GROUP, SEQUENCE, CHART_ORDER, CHART_SUBGROUP = "group", "sequence", "chart_order", "chart_subgroup"
_DOE = ("doe_main_effects", "doe_two_factor_interactions", "doe_linear_model", "doe_response_optimization")
ROLES: dict[str, dict[str, str]] = {
    "grouped_numeric_summary": {"group_col": GROUP, "group_col_2": GROUP},
    "two_sample_ttest": {"group_col": GROUP},
    "mann_whitney_test": {"group_col": GROUP},
    "two_proportion_test_dataset": {"group_col": GROUP},
    "chi_square_test_dataset": {"row_col": GROUP, "col_col": GROUP},
    "one_way_anova": {"group_col": GROUP},
    "two_way_anova": {"factor_a": GROUP, "factor_b": GROUP},
    "pareto_analysis": {"category_col": GROUP},
    **{capability_id: {"factor_cols": GROUP} for capability_id in _DOE},
    "histogram_chart": {"group_col": GROUP},
    "boxplot_chart": {"group_col": GROUP},
    "bar_chart": {"column": GROUP},
    "scatter_chart": {"group_col": GROUP},
    "line_chart": {"x_col": SEQUENCE, "group_col": GROUP},
    "imr_chart": {"order_col": CHART_ORDER},
    "xbar_r_chart": {"subgroup_col": CHART_SUBGROUP, "order_col": CHART_ORDER},
    "p_chart": {"order_col": CHART_ORDER},
    "c_chart": {"order_col": CHART_ORDER},
    "multiple_regression_selection": {"group_cols": GROUP},
    "logistic_regression_selection": {"group_cols": GROUP},
}
# Column parameters read as measured values (numbers, outcomes, counts): a calendar part there is a number, not a group.
VALUES: dict[str, tuple[str, ...]] = {
    "grouped_numeric_summary": ("numeric_col", "label_col"), "normality_shapiro": ("column",),
    "normality_anderson": ("column",),
    "one_sample_ttest": ("column",), "two_sample_ttest": ("value_col",), "mann_whitney_test": ("value_col",),
    "paired_ttest": ("before_col", "after_col"), "wilcoxon_test": ("before_col", "after_col"),
    "one_proportion_test_dataset": ("outcome_col",), "two_proportion_test_dataset": ("outcome_col",),
    "one_way_anova": ("response_col",), "two_way_anova": ("response_col",), "correlation_matrix": ("columns",),
    "simple_linear_regression": ("y_col", "x_col"), "multiple_linear_regression": ("y_col", "x_cols"),
    "multiple_regression_selection": ("y_col", "x_cols"),
    "logistic_regression": ("y_col", "x_cols"), "logistic_regression_selection": ("y_col", "x_cols"),
    "pareto_analysis": ("count_col", "label_col"), "imr_chart": ("value_col",), "xbar_r_chart": ("value_col",),
    "p_chart": ("defective_col", "sample_size_col"), "c_chart": ("count_col", "label_col"),
    "normal_capability": ("value_col",),
    **{capability_id: ("response_col",) for capability_id in _DOE},
    "histogram_chart": ("column",), "boxplot_chart": ("column",), "scatter_chart": ("x_col", "y_col"),
    "line_chart": ("y_col", "label_col"), "correlation_heatmap": ("columns",),
}
NOUNS = {"bar_chart": "bar", "pareto_analysis": "category", "two_way_anova": "level",
         **{capability_id: "level" for capability_id in _DOE}}
TWO_LEVELS = {"two_sample_ttest", "mann_whitney_test", "two_proportion_test_dataset"}


def _columns(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return [item for item in items if isinstance(item, str)]


def _rows(capability_id: str, data: pd.DataFrame, arguments: dict[str, Any]) -> pd.Series | None:
    """Only the two levels compared, for the tests between two groups."""
    if capability_id not in TWO_LEVELS or arguments.get("group_col") not in data.columns:
        return None
    return data[arguments["group_col"]].isin([arguments.get("group_a"), arguments.get("group_b")])


def _uses(capability_id: str, data: pd.DataFrame | None, arguments: dict[str, Any]):
    if not isinstance(data, pd.DataFrame):
        return
    rows = _rows(capability_id, data, arguments)
    for parameter, role in ROLES.get(capability_id, {}).items():
        for column in _columns(arguments.get(parameter)):
            if column in data.columns:
                found = repeating_use(data, column, rows)
                if found is not None:
                    yield parameter, role, found


def _group_text(use: RepeatingUse, noun: str) -> str:
    label, cycles, period = PART_WORDS[use.part]
    return (f"'{use.column}' is the {label} of '{use.source}' ({MARK}): the rows used cover {use.cycles} different "
            f"{cycles}, and each {noun} joins the same {label} of different {cycles}. This is right for comparing the "
            f"values of the {label}; grouping by {period} needs a column with the {period}.")


def _sequence_text(use: RepeatingUse) -> str:
    label, cycles, _ = PART_WORDS[use.part]
    return (f"'{use.column}' is the {label} of '{use.source}' ({MARK}) and the rows used cover {use.cycles} different "
            f"{cycles}: along X the same {label} of different {cycles} falls at the same place, so the line does not "
            "follow time. A line over time needs an X that follows time.")


# tool -> (its order column, its counted column, the word for a sample or a point); the P chart counts 0/1 rows in
# bernoulli mode, the C chart and the line chart only when they count a label (otherwise every row is a point).
INSTANT_ROLES = {"p_chart": ("order_col", "defective_col", "sample"), "c_chart": ("order_col", "label_col", "point"),
                 "line_chart": ("x_col", "label_col", "point")}


def _instant_text(capability_id: str, data: pd.DataFrame | None, arguments: dict[str, Any]) -> str | None:
    """A count by the values of a date with clock times makes a sample or a point of the rows of each exact time."""
    if capability_id not in INSTANT_ROLES or not isinstance(data, pd.DataFrame):
        return None
    order, counted, noun = INSTANT_ROLES[capability_id]
    column = arguments.get(order)
    if capability_id == "p_chart" and arguments.get("input_mode") != "bernoulli":
        return None
    if (capability_id != "line_chart" and arguments.get("order_mode") != "column") or column not in data.columns:
        return None
    if (arguments.get(counted) not in data.columns or not pd.api.types.is_datetime64_any_dtype(data[column])
            or period_part(data, column) is not None):
        return None  # a period column made by the application (its hours with their dates) is not an exact time
    stamps = data[column][data[arguments[counted]].notna()].dropna()
    if stamps.empty or (stamps == stamps.dt.normalize()).all():
        return None
    sizes = stamps.value_counts()
    rows = f"{sizes.min()} rows" if sizes.min() == sizes.max() else f"{sizes.min()} to {sizes.max()} rows"
    what = "chart" if noun == "sample" else ("line" if capability_id == "line_chart" else "chart")
    return (f"'{column}' holds dates with clock times ({INSTANT_MARK}): each {noun} joins only the rows with the same "
            f"date and the same clock time, so the {what} has {len(sizes)} {noun}s, each with {rows}. These are not "
            f"{noun}s by calendar date or by shift; {noun}s by calendar date or by shift need a column with the "
            "calendar date or the shift.")


def result_warnings(capability_id: str, data: pd.DataFrame | None, arguments: dict[str, Any]) -> list[str]:
    """Fixed English warnings appended to the result of a calculation that ran."""
    warnings = []
    for _, role, use in _uses(capability_id, data, arguments):
        if role == GROUP and use.joined:
            warnings.append(_group_text(use, NOUNS.get(capability_id, "group")))
        elif role == SEQUENCE and use.cycles > 1:
            warnings.append(_sequence_text(use))
    instant = _instant_text(capability_id, data, arguments)
    if instant:
        warnings.append(instant)
    return list(dict.fromkeys(warnings))


def order_errors(capability_id: str, data: pd.DataFrame | None, arguments: dict[str, Any]) -> list[Issue]:
    """Refusals before a control chart: its order or its subgroups would not follow time."""
    errors = []
    for parameter, role, use in _uses(capability_id, data, arguments):
        label, cycles, _ = PART_WORDS[use.part]
        details = {"calendar_part": use.part, "column": use.column, "source": use.source}
        if role == CHART_ORDER and use.cycles > 1:
            message = (f"'{use.column}' is the {label} of '{use.source}' ({MARK}) and the rows used cover "
                       f"{use.cycles} different {cycles}: ordered by it, the points of the chart would not be in time "
                       "order. A control chart needs an order column that follows time.")
        elif role == CHART_SUBGROUP and use.joined:
            message = (f"'{use.column}' is the {label} of '{use.source}' ({MARK}): in the rows used the same value "
                       f"comes from different {cycles} ({use.cycles} in all), so the subgroups would join "
                       "measurements far apart in time. A control chart needs subgroups that follow time.")
        else:
            continue
        errors.append(Issue(code=IssueCode.INVALID_PARAMETER, field=parameter, message=message, details=details))
    return errors


def is_calendar_warning(text: str) -> bool:
    return f"({MARK})" in text
