"""Capability-specific checks for descriptive and hypothesis-test capabilities (run before any executor)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.schemas import Issue, IssueCode, ValidationResult
from src.agent.validation import numeric_summary_checks, numeric_values


def error(code: IssueCode, field: str | None, message: str, **details: Any) -> Issue:
    return Issue(code=code, field=field, message=message, details=details)


def result(errors: list[Issue] | None = None, warnings: list[Issue] | None = None) -> ValidationResult:
    return ValidationResult(errors=errors or [], warnings=warnings or [])


def converted_pairs(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Rows complete and finite across all `columns` after numeric coercion (no value is modified in `data`)."""
    return data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def data_quality_checks(data: pd.DataFrame) -> ValidationResult:
    return result()


def categorical_dataset_checks(data: pd.DataFrame) -> ValidationResult:
    if data.select_dtypes(exclude=np.number).empty:
        return result([error(IssueCode.WRONG_TYPE, None, "The dataset contains no non-numeric columns to summarize.")])
    return result()


def iqr_dataset_checks(data: pd.DataFrame) -> ValidationResult:
    base = numeric_summary_checks(data)
    if not base.valid:
        return base
    numeric = data.select_dtypes(include=np.number)
    infinite = [str(column) for column in numeric.columns if np.isinf(numeric[column].to_numpy(dtype=float, na_value=np.nan)).any()]
    if infinite:
        return result([error(IssueCode.NON_FINITE, "columns",
                             "The IQR rule is not defined for columns with infinite values: " + ", ".join(infinite)
                             + ". Specify other columns or correct the data.")], base.warnings)
    return base


def grouped_summary_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    numeric_col, group_col, second = arguments["numeric_col"], arguments["group_col"], arguments.get("group_col_2")
    groups_by = [group_col] if second is None else [group_col, second]
    errors, warnings = [], []
    if numeric_col == group_col:
        errors.append(error(IssueCode.INVALID_PARAMETER, "group_col", "The group column must be different from the numeric column."))
    elif second in (numeric_col, group_col):
        errors.append(error(IssueCode.INVALID_PARAMETER, "group_col_2",
                            "The second group column must be different from the numeric column and from the first group column."))
    elif not pd.api.types.is_numeric_dtype(data[numeric_col]) or pd.api.types.is_bool_dtype(data[numeric_col]):
        errors.append(error(IssueCode.WRONG_TYPE, "numeric_col", f"Column '{numeric_col}' is not numeric."))
    else:
        used = data[[numeric_col, *groups_by]].dropna()
        if used.empty:
            errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "numeric_col",
                                "There are no rows with both values present."))
        else:
            if np.isinf(used[numeric_col].to_numpy(dtype=float)).any():
                errors.append(error(IssueCode.NON_FINITE, "numeric_col", f"Column '{numeric_col}' contains infinite values."))
            groups = len(used[groups_by].drop_duplicates())
            if groups > 50:
                warnings.append(error(IssueCode.DATA_QUALITY, "group_col",
                                      (f"The group column has {groups} levels: the summary will be long."
                                       if second is None else
                                       f"The two group columns have {groups} combinations: the summary will be long.")))
            excluded = len(data) - len(used)
            if excluded:
                warnings.append(error(IssueCode.EXCLUDED_ROWS, "numeric_col",
                                      f"{excluded} rows will be excluded because of a missing value in the numeric column or in the group."))
    return result(errors, warnings)


def anderson_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    values = numeric_values(data, arguments["column"])
    if values.nunique() < 2:
        return result([error(IssueCode.CONSTANT_COLUMN, "column",
                             f"Column '{arguments['column']}' is constant: the Anderson-Darling test is not defined.")])
    return result()
