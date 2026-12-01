"""Checks for the exploratory chart capabilities: explicit columns, usable values, readable structure."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.checks_basic import converted_pairs, error, result
from src.agent.schemas import Issue, IssueCode, ValidationResult
from src.agent.validation import numeric_values


MAX_BAR_CATEGORIES = 100
MAX_GROUP_LEVELS = 30


def _group_checks(data: pd.DataFrame, arguments: dict[str, Any], *others: str) -> list[Issue]:
    group = arguments.get("group_col")
    if group is None:
        return []
    if group in [arguments.get(name) for name in others]:
        return [error(IssueCode.INVALID_PARAMETER, "group_col", "The group column must be different from the other columns of the chart.")]
    levels = data[group].nunique(dropna=True)
    if levels < 1:
        return [error(IssueCode.INSUFFICIENT_VALID_VALUES, "group_col", f"Group column '{group}' has no values.")]
    if levels > MAX_GROUP_LEVELS:
        return [error(IssueCode.NOT_ESTIMABLE, "group_col",
                      f"Group column '{group}' has {levels} levels (maximum {MAX_GROUP_LEVELS} for a readable chart).")]
    return []


def _excluded_values(data: pd.DataFrame, column: str) -> list[Issue]:
    excluded = len(data) - len(numeric_values(data, column))
    return [error(IssueCode.EXCLUDED_VALUES, column,
                  f"{excluded} missing, non-numeric or infinite values do not appear in the chart.")] if excluded else []


def _numeric_dtype_error(data: pd.DataFrame, column: str, field: str) -> list[Issue]:
    series = data[column]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return [error(IssueCode.WRONG_TYPE, field, f"Column '{column}' is not numeric: the chart requires a numeric one.")]
    return []


def distribution_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    column = arguments["column"]
    errors = _numeric_dtype_error(data, column, "column") + _group_checks(data, arguments, "column")
    return result(errors, [] if errors else _excluded_values(data, column))


def bar_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    column = arguments["column"]
    categories = data[column].nunique(dropna=False)
    if categories > MAX_BAR_CATEGORIES:
        return result([error(IssueCode.NOT_ESTIMABLE, "column",
                             f"Column '{column}' has {categories} distinct values (maximum {MAX_BAR_CATEGORIES} bars).")])
    warnings = []
    if data[column].isna().any():
        warnings.append(error(IssueCode.MISSING_VALUES, "column",
                              f"{int(data[column].isna().sum())} missing values appear as a separate category."))
    return result([], warnings)


def scatter_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    x_col, y_col = arguments["x_col"], arguments["y_col"]
    if x_col == y_col:
        return result([error(IssueCode.INVALID_PARAMETER, "y_col", "X and Y must be different columns.")])
    errors = (_numeric_dtype_error(data, x_col, "x_col") + _numeric_dtype_error(data, y_col, "y_col")
              + _group_checks(data, arguments, "x_col", "y_col"))
    if errors:
        return result(errors)
    pairs = converted_pairs(data, [x_col, y_col])
    if len(pairs) < 3 or pairs[x_col].nunique() < 2:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "x_col",
                             "At least 3 complete pairs with non-constant X are required for the trend line.")])
    group = arguments.get("group_col")
    if group is not None:
        failing = []
        for level, frame in data.loc[pairs.index].groupby(group):
            part = converted_pairs(frame, [x_col, y_col])
            if len(part) < 3 or part[x_col].nunique() < 2:
                failing.append(str(level))
        if failing:
            return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "group_col",
                                 "Each group requires at least 3 pairs with non-constant X for the trend line; "
                                 "insufficient: " + ", ".join(failing[:5]) + ".")])
    excluded = len(data) - len(pairs)
    warnings = [error(IssueCode.EXCLUDED_ROWS, "x_col", f"{excluded} rows with an incomplete pair do not appear in the chart.")] if excluded else []
    return result([], warnings)


def line_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    x_col, y_col = arguments["x_col"], arguments["y_col"]
    if x_col == y_col:
        return result([error(IssueCode.INVALID_PARAMETER, "y_col", "X and Y must be different columns.")])
    x = data[x_col]
    sortable = (pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)) or pd.api.types.is_datetime64_any_dtype(x)
    errors = _group_checks(data, arguments, "x_col", "y_col") + _numeric_dtype_error(data, y_col, "y_col")
    if not sortable:
        errors.append(error(IssueCode.WRONG_TYPE, "x_col",
                            f"X column '{x_col}' must be numeric or date/time: a text order would distort the chart."))
    if errors:
        return result(errors)
    warnings = []
    complete = int((x.notna() & pd.to_numeric(data[y_col], errors="coerce").notna()).sum())
    if complete < 2:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "y_col", "At least 2 complete points are required.")])
    if len(data) - complete:
        warnings.append(error(IssueCode.EXCLUDED_ROWS, "x_col", f"{len(data) - complete} incomplete rows do not appear in the chart."))
    if x.dropna().duplicated().any():
        warnings.append(error(IssueCode.DATA_QUALITY, "x_col", "There are repeated values in X: the points with the same X overlap."))
    return result([], warnings)


def heatmap_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    columns = arguments["columns"]
    nonnumeric = [column for column in columns
                  if not pd.api.types.is_numeric_dtype(data[column]) or pd.api.types.is_bool_dtype(data[column])]
    if nonnumeric:
        return result([error(IssueCode.WRONG_TYPE, "columns", "Non-numeric columns (they are not silently ignored): "
                             + ", ".join(nonnumeric) + ".")])
    numeric = data[columns].replace([np.inf, -np.inf], np.nan)
    constant = [column for column in columns if numeric[column].nunique() < 2]
    if constant:
        return result([error(IssueCode.CONSTANT_COLUMN, "columns",
                             "Correlation is not defined for constant or empty columns: " + ", ".join(constant) + ".")])
    complete = int(numeric.dropna().shape[0])
    warnings = []
    if complete < len(data):
        warnings.append(error(IssueCode.DATA_QUALITY, "columns",
                              f"Correlation is calculated pairwise on the available rows ({complete} complete rows out of "
                              f"{len(data)}): cells may have different sample sizes."))
    return result([], warnings)
