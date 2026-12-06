"""The label that counts (DATA_AGGREGATION_PLAN.md section 4.5): P chart, C chart, line chart, Pareto and grouped summary
count the rows of a column whose value is the label the person names (0/1, true/false or categories, also more than
two). The application never chooses the label, not even for 0/1 or true/false: a call without it gets a question,
answered with one button per value when the column has at most `MAX_BUTTONS` values. Rows without a value in the column
are left out and counted; the result says which label was counted, on how many rows, and which values were not it."""
from __future__ import annotations

import functools
from typing import Any

import pandas as pd

from src.agent.schemas import Issue, IssueCode, ValidationResult

LABEL = "counted_label"
LABEL_COL = "label_col"
MAX_BUTTONS = 10
MAX_LISTED = 10
QUESTION = "Which value of the column is the one to count?"


def levels(series: pd.Series, limit: int = MAX_BUTTONS + 1) -> list[Any]:
    """The distinct values of a column with their own type, sorted as text; one more than the buttons tells if too many."""
    found = [value.item() if hasattr(value, "item") else value for value in series.dropna().unique()]
    return sorted(found, key=lambda value: (str(type(value)), str(value)))[:limit]


def missing_label(data: pd.DataFrame, column: str, field: str = LABEL) -> Issue:
    """The question for a label the person did not give, with the values of the column (never a chosen one)."""
    series = data[column]
    return Issue(code=IssueCode.MISSING_PARAMETER, field=field, message=QUESTION,
                 details={"available_levels": [str(value) for value in levels(series, 20)], "column": column,
                          "levels": levels(series)})


def indicator(series: pd.Series, label: Any) -> pd.Series:
    """1.0 where the value is the label (exact type, as the proportion tests), 0.0 for another value, NaN without one."""
    present = series.notna()
    marks = pd.Series(float("nan"), index=series.index)
    marks[present] = (series[present] == label).astype(float)
    return marks


def counted_rows(series: pd.Series, label: Any) -> dict[str, Any]:
    marks = indicator(series, label)
    others = [value for value in levels(series, MAX_LISTED + 1) if not _same(value, label)]
    return {"counted_label": label, "label_rows": int(marks.sum()), "label_rows_used": int(marks.notna().sum()),
            "label_rows_without_value": int(marks.isna().sum()), "others": others}


def _same(value: Any, label: Any) -> bool:
    return type(value) is type(label) and value == label


def _shown(value: Any) -> str:
    return f"'{value}'"


def label_sentence(column: str, counts: dict[str, Any]) -> str:
    """Fixed English sentence on what was counted; only the computed numbers (no «one … per», no «a given»)."""
    label, others = counts["counted_label"], counts["others"]
    listed = ", ".join(_shown(value) for value in others[:MAX_LISTED]) + (" and others" if len(others) > MAX_LISTED else "")
    text = (f"Counted label {_shown(label)} of '{column}': {counts['label_rows']} of {counts['label_rows_used']} rows "
            "with a value")
    if counts["label_rows_without_value"]:
        text += f"; {counts['label_rows_without_value']} rows without a value were left out"
    text += "."
    if listed:
        text += f" Counted as not {_shown(label)}: {listed}."
    return text


def label_metrics(counts: dict[str, Any]) -> dict[str, Any]:
    return {key: counts[key] for key in ("counted_label", "label_rows", "label_rows_used", "label_rows_without_value")}


# ---- the five tools -------------------------------------------------------------------------------------------------
# tool -> the parameter whose numbers the counted rows replace
VALUE_PARAMETER = {"p_chart": "defective_col", "c_chart": "count_col", "line_chart": "y_col",
                   "pareto_analysis": "count_col", "grouped_numeric_summary": "numeric_col"}
QUESTIONS = {"c_chart": "Which column contains the defect counts?",
             "line_chart": "Which numeric column goes on the Y axis?",
             "pareto_analysis": None,
             "grouped_numeric_summary": "Which numeric column do you want to summarize?"}
# the C chart and the line chart count the rows with the label for each value of these columns
BY = {"c_chart": ("order_col",), "line_chart": ("x_col", "group_col")}
# the columns of the table of the counts added to the result
SHOWN_BY = {"c_chart": ("order_col",), "line_chart": ("x_col", "group_col"), "pareto_analysis": ("category_col",),
            "grouped_numeric_summary": ("group_col", "group_col_2"), "p_chart": ("order_col",)}
COUNT_NAME = "rows with the label"
SHARE_NAME = "share of rows with the label"


def label_column(capability_id: str, arguments: dict[str, Any]) -> str | None:
    """The column whose rows are counted, or None when the call counts nothing (a numeric column, the counts mode)."""
    if capability_id == "p_chart":
        return arguments.get("defective_col") if arguments.get("input_mode") == "bernoulli" else None
    return arguments.get(LABEL_COL)


def label_errors(capability_id: str, data: pd.DataFrame, arguments: dict[str, Any]) -> list[Issue]:
    """The checks shared by the five tools before their own: one source of values, the label given, a sample column."""
    value, column, label = VALUE_PARAMETER[capability_id], label_column(capability_id, arguments), arguments.get(LABEL)
    if capability_id == "p_chart":
        if column is None:
            return [] if label is None else [Issue(code=IssueCode.INVALID_PARAMETER, field=LABEL, message=(
                "The value to count is used only in bernoulli mode; in counts mode the column holds the defectives."))]
    elif arguments.get(LABEL_COL) is not None and arguments.get(value) is not None:
        return [Issue(code=IssueCode.INVALID_PARAMETER, field=LABEL_COL, message=(
            f"Give either '{value}' or label_col with the value to count, not both."))]
    elif arguments.get(LABEL_COL) is None:
        if label is not None:
            return [Issue(code=IssueCode.INVALID_PARAMETER, field=LABEL, message=(
                "The value to count needs label_col, the column that holds it."))]
        if arguments.get(value) is None and QUESTIONS[capability_id]:
            return [Issue(code=IssueCode.MISSING_PARAMETER, field=value, message=QUESTIONS[capability_id])]
        return []
    others = [arguments.get(name) for name in ("x_col", "group_col", "group_col_2", "order_col", "category_col")]
    if column in others:
        return [Issue(code=IssueCode.INVALID_PARAMETER, field=LABEL_COL, message=(
            "The column of the value to count must be different from the other columns of the call."))]
    if label is None:
        return [missing_label(data, column)]
    if capability_id == "c_chart" and (arguments.get("order_mode") != "column" or not arguments.get("order_col")):
        return [Issue(code=IssueCode.MISSING_PARAMETER, field="order_col", message=(
            "Counting the rows with a value needs the order column whose values are the units or periods (for "
            "example a calendar date). Which column is it?"))]
    return []


def counts_by(data: pd.DataFrame, column: str, label: Any, by: list[str]) -> pd.DataFrame:
    """For each combination of the `by` columns: all its rows, those with a value in `column`, those with the label and
    their share. Rows without a value in a `by` column are left out, as by the charts."""
    frame = data[by].copy()
    frame["_mark"] = indicator(data[column], label)
    frame = frame.dropna(subset=by)
    grouped = frame.groupby(by, sort=True)["_mark"]
    table = pd.DataFrame({"rows": grouped.size(), "rows_with_value": grouped.count(),
                          COUNT_NAME: grouped.sum()}).reset_index()
    table[COUNT_NAME] = table[COUNT_NAME].astype(int)
    table[SHARE_NAME] = table[COUNT_NAME] / table["rows_with_value"].where(table["rows_with_value"] > 0)
    return table


def counted_call(capability_id: str, data: pd.DataFrame, arguments: dict[str, Any]
                 ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The data and arguments the tool and its own checks run on: the rows of the label as 0/1 values (NaN without a
    value) or, for the C chart and the line chart, the number of those rows for each value of their order or axis."""
    column, label = label_column(capability_id, arguments), arguments[LABEL]
    args = {key: value for key, value in arguments.items() if key not in (LABEL, LABEL_COL, "label_measure")}
    if capability_id in BY:
        by = [arguments[name] for name in BY[capability_id] if arguments.get(name)]
        table = counts_by(data, column, label, by)
        measure = SHARE_NAME if arguments.get("label_measure") == "share" else COUNT_NAME
        args[VALUE_PARAMETER[capability_id]] = measure
        return table.drop(columns=[SHARE_NAME if measure == COUNT_NAME else COUNT_NAME]), args
    frame = data.copy()
    frame[column] = indicator(data[column], label)
    args[VALUE_PARAMETER[capability_id]] = column
    return frame, args


def exposure_warning(capability_id: str, data: pd.DataFrame, arguments: dict[str, Any]) -> list[Issue]:
    """A C chart that counts the rows with a label compares counts: say so when its units or periods have different
    numbers of rows (the exposure can still be the same, a day of production for a log of defects: no block)."""
    if capability_id != "c_chart":
        return []
    table = counts_by(data, label_column(capability_id, arguments), arguments[LABEL], [arguments["order_col"]])
    low, high = int(table["rows"].min()), int(table["rows"].max())
    if low == high:
        return []
    return [Issue(code=IssueCode.DATA_QUALITY, field="order_col", message=(
        f"The values of '{arguments['order_col']}' have from {low} to {high} rows: the C chart compares the counts as if "
        "every unit or period had the same exposure. If the exposure is the number of rows, it changes, and the share "
        "of the rows with the value (P chart) is the measure that can be compared."))]


def _plain(value: Any) -> Any:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value.item() if hasattr(value, "item") else value


def label_result(capability_id: str, data: pd.DataFrame, arguments: dict[str, Any], result):
    """The result of the tool run on the counted rows, with what was counted: metrics, a fixed sentence first in the
    interpretation and the table of the counts by the columns of the call."""
    column, label = label_column(capability_id, arguments), arguments[LABEL]
    counts = counted_rows(data[column], label)
    tables = dict(result.tables_as_records)
    names = [arguments[name] for name in SHOWN_BY[capability_id] if arguments.get(name)]
    if names:
        table = counts_by(data, column, label, names)
        tables["label_counts"] = [{str(key): _plain(value) for key, value in row.items()}
                                  for row in table.to_dict("records")]
    metrics = {key: _plain(value) for key, value in label_metrics(counts).items()}
    return result.model_copy(update={
        "key_metrics": {**result.key_metrics, **metrics},
        "tables_as_records": tables,
        "deterministic_interpretation": f"{label_sentence(column, counts)} {result.deterministic_interpretation}"})


def labelled_checks(capability_id: str, checks):
    """The parameter checks of a tool, run on the counted rows when the call counts a label."""
    @functools.wraps(checks)
    def run(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
        problems = label_errors(capability_id, data, arguments)
        if problems:
            return ValidationResult(errors=problems)
        if label_column(capability_id, arguments) is None:
            return checks(data, arguments)
        frame, args = counted_call(capability_id, data, arguments)
        base = checks(frame, args)
        if base.errors:
            return base
        return ValidationResult(errors=[], warnings=[*base.warnings, *exposure_warning(capability_id, data, arguments)])
    return run


def labelled_tool(capability_id: str, tool):
    """The executor of a tool, run on the counted rows when the call counts a label; the result says what it counted."""
    @functools.wraps(tool)
    def run(data: pd.DataFrame, arguments: dict[str, Any]):
        if label_column(capability_id, arguments) is None:
            return tool(data, arguments)
        frame, args = counted_call(capability_id, data, arguments)
        return label_result(capability_id, data, arguments, tool(frame, args))
    return run
