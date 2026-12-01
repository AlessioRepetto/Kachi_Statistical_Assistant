"""Checks for control charts and process capability: declared structure/order, counts, specification limits."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.checks_basic import error, result
from src.agent.schemas import Issue, IssueCode, ValidationResult


def _finite_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def order_basis(arguments: dict[str, Any]) -> str:
    if arguments.get("order_mode") == "column":
        return f"column '{arguments['order_col']}'"
    return "row order declared by the user"


def check_order(data: pd.DataFrame, used: pd.Series, arguments: dict[str, Any], tie_signature: pd.Series | None,
                *, needs_column: bool = False) -> list[Issue]:
    """Validate the order declared by the user for the rows actually used by the chart.

    `used` is a boolean mask over `data`. `tie_signature` identifies what a tie would change: rows sharing an
    order value but with different signatures make the sequence ambiguous (the baseline sort is not stable)."""
    mode, column = arguments["order_mode"], arguments.get("order_col")
    if needs_column and mode != "column":
        return [error(IssueCode.CONFIRMATION_REQUIRED, "order_mode",
                      "In this mode a column that defines the samples/order is needed: specify it (order_mode 'column').")]
    if mode == "row_order":
        if column is not None:
            return [error(IssueCode.INVALID_PARAMETER, "order_col",
                          "With the declared row order an order column must not be specified.")]
        return []
    if column is None:
        return [error(IssueCode.MISSING_PARAMETER, "order_col", "Which column defines the order of the observations?")]
    series = data.loc[used, column]
    sortable = (pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)) \
        or pd.api.types.is_datetime64_any_dtype(series)
    if not sortable:
        return [error(IssueCode.WRONG_TYPE, "order_col",
                      f"Order column '{column}' must be numeric or date/time: a text order cannot be verified.")]
    errors: list[Issue] = []
    if series.isna().any():
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "order_col",
                            f"Order column '{column}' has {int(series.isna().sum())} missing values in the rows used."))
    elif pd.api.types.is_numeric_dtype(series) and np.isinf(series.to_numpy(dtype=float)).any():
        errors.append(error(IssueCode.NON_FINITE, "order_col", f"Order column '{column}' contains infinite values."))
    elif tie_signature is not None:
        frame = pd.DataFrame({"order": series, "signature": tie_signature.loc[used].astype(str)})
        if bool((frame.groupby("order")["signature"].nunique() > 1).any()):
            errors.append(error(IssueCode.ORDER_AMBIGUOUS, "order_col",
                                f"Order column '{column}' has ties that change the sequence: specify a column "
                                "without ties or a finer order."))
    return errors


def _declared_order_warning(arguments: dict[str, Any]) -> list[Issue]:
    if arguments["order_mode"] == "row_order":
        return [error(IssueCode.DATA_QUALITY, "order_mode",
                      "The row order is a declaration by the user: the assistant cannot verify it.")]
    return []


def _excluded(data: pd.DataFrame, used: pd.Series, label: str) -> list[Issue]:
    excluded = len(data) - int(used.sum())
    if excluded:
        return [error(IssueCode.EXCLUDED_ROWS, None, f"{excluded} rows will be excluded ({label}).")]
    return []


def _distinct_columns(arguments: dict[str, Any], *names: str) -> list[Issue]:
    columns = [arguments[name] for name in names if arguments.get(name) is not None]
    if len(columns) != len(set(columns)):
        return [error(IssueCode.INVALID_PARAMETER, names[0], "The specified columns must all be distinct.")]
    return []


def imr_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    errors = _distinct_columns(arguments, "value_col", "order_col")
    if errors:
        return result(errors)
    values = _finite_numeric(data[arguments["value_col"]])
    used = values.notna()
    if int(used.sum()) < 3:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "value_col",
                             f"At least 3 finite observations are required; available: {int(used.sum())}.")])
    errors = check_order(data, used, arguments, values)
    warnings = _excluded(data, used, "missing, non-numeric or infinite value") + _declared_order_warning(arguments)
    if values[used].nunique() < 2:
        warnings.append(error(IssueCode.DATA_QUALITY, "value_col", "All the measurements are equal: the control limits collapse."))
    return result(errors, warnings)


def xbar_r_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    value_col, subgroup_col = arguments["value_col"], arguments["subgroup_col"]
    errors = _distinct_columns(arguments, "value_col", "subgroup_col", "order_col")
    if errors:
        return result(errors)
    raw = pd.to_numeric(data[value_col], errors="coerce")
    if np.isinf(raw.to_numpy(dtype=float, na_value=np.nan)).any():
        return result([error(IssueCode.NON_FINITE, "value_col", f"Column '{value_col}' contains infinite values.")])
    values = raw
    used = values.notna() & data[subgroup_col].notna()
    sizes = data.loc[used].groupby(subgroup_col, sort=False).size()
    if len(sizes) < 2:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "subgroup_col", "At least 2 subgroups are required.")])
    if sizes.nunique() != 1:
        return result([error(IssueCode.NOT_ESTIMABLE, "subgroup_col",
                             "The X-bar R chart requires subgroups of constant size; sizes found: "
                             + ", ".join(str(int(size)) for size in sorted(sizes.unique()))
                             + ". The chart for subgroups of different sizes (X-bar S) is not available here.")])
    size = int(sizes.iloc[0])
    if not 2 <= size <= 10:
        return result([error(IssueCode.NOT_ESTIMABLE, "subgroup_col",
                             f"The subgroup size ({size}) must be between 2 and 10.")])
    errors = check_order(data, used, arguments, data[subgroup_col])
    warnings = _excluded(data, used, "missing measurement or subgroup") + _declared_order_warning(arguments)
    ranges = data.loc[used].groupby(subgroup_col, sort=False)[value_col].agg(lambda s: s.max() - s.min())
    if float(ranges.sum()) == 0:
        warnings.append(error(IssueCode.DATA_QUALITY, "value_col", "All the subgroup ranges are zero: the limits collapse."))
    return result(errors, warnings)


def _integer_like(values: pd.Series) -> bool:
    return bool(((values % 1) == 0).all())


def p_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    mode, defective_col, size_col = arguments["input_mode"], arguments["defective_col"], arguments.get("sample_size_col")
    errors = _distinct_columns(arguments, "defective_col", "sample_size_col", "order_col")
    if errors:
        return result(errors)
    defective = _finite_numeric(data[defective_col])
    if mode == "counts":
        if size_col is None:
            return result([error(IssueCode.MISSING_PARAMETER, "sample_size_col",
                                 "In counts mode the column with the total inspected per sample is needed.")])
        size = _finite_numeric(data[size_col])
        used = defective.notna() & size.notna()
        if int(used.sum()) < 2:
            return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "defective_col",
                                 "At least 2 complete samples (defectives and total inspected) are required.")])
        d, s = defective[used], size[used]
        if not (_integer_like(d) and _integer_like(s)):
            errors.append(error(IssueCode.INVALID_COUNTS, "defective_col", "Defectives and total inspected must be integers."))
        if (d < 0).any() or (s <= 0).any():
            errors.append(error(IssueCode.INVALID_COUNTS, "sample_size_col",
                                "Defectives must be non-negative and the total inspected positive."))
        if (d > s).any():
            errors.append(error(IssueCode.INVALID_COUNTS, "defective_col", "In some samples the defectives exceed the total inspected."))
        if errors:
            return result(errors)
        signature = defective.astype(str) + "/" + size.astype(str)
        errors = check_order(data, used, arguments, signature)
        pbar = float(d.sum() / s.sum())
    else:
        if size_col is not None:
            return result([error(IssueCode.INVALID_PARAMETER, "sample_size_col",
                                 "In Bernoulli mode a total inspected column must not be specified.")])
        used = defective.notna() & data[arguments["order_col"]].notna() if arguments.get("order_col") else defective.notna()
        outcome = defective[used]
        if not outcome.isin([0, 1]).all():
            return result([error(IssueCode.INVALID_COUNTS, "defective_col",
                                 "In Bernoulli mode the column must contain only 0/1 outcomes.")])
        errors = check_order(data, defective.notna(), arguments, None, needs_column=True)
        if not errors:
            sizes = data.loc[used].groupby(arguments["order_col"]).size()
            if len(sizes) < 2:
                errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "order_col",
                                    "At least 2 samples resulting from the aggregation are required."))
            elif sizes.max() < 2:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "order_col",
                                    f"Column '{arguments['order_col']}' does not aggregate the rows (each value appears only once): "
                                    "single-row samples produce a P chart that cannot signal."))
        pbar = float(outcome.mean()) if len(outcome) else float("nan")
    warnings = _excluded(data, used, "missing or non-numeric data") + _declared_order_warning(arguments)
    if mode == "bernoulli":
        warnings.append(error(IssueCode.DATA_QUALITY, "order_col",
                              f"The 0/1 outcomes will be aggregated by the values of '{arguments.get('order_col')}' "
                              "(one sample per value): the sample size is the number of rows per value."))
    if not errors and pbar in (0.0, 1.0):
        warnings.append(error(IssueCode.DATA_QUALITY, "defective_col", "The mean proportion is 0 or 1: the limits collapse."))
    return result(errors, warnings)


def c_chart_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    errors = _distinct_columns(arguments, "count_col", "order_col")
    if errors:
        return result(errors)
    counts = _finite_numeric(data[arguments["count_col"]])
    used = counts.notna()
    if int(used.sum()) < 2:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "count_col",
                             f"At least 2 units with a finite count are required; available: {int(used.sum())}.")])
    if (counts[used] < 0).any() or not _integer_like(counts[used]):
        return result([error(IssueCode.INVALID_COUNTS, "count_col", "Counts must be non-negative integers.")])
    errors = check_order(data, used, arguments, counts)
    warnings = _excluded(data, used, "missing or non-numeric count") + _declared_order_warning(arguments)
    if float(counts[used].mean()) == 0:
        warnings.append(error(IssueCode.DATA_QUALITY, "count_col", "All the counts are zero: the limits collapse."))
    return result(errors, warnings)


def capability_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    lsl, usl, target = arguments.get("lsl"), arguments.get("usl"), arguments.get("target")
    errors, warnings = [], []
    if lsl is None and usl is None:
        return result([error(IssueCode.MISSING_PARAMETER, "lsl", "Specify at least one specification limit: LSL or USL.")])
    if lsl is not None and usl is not None and not lsl < usl:
        errors.append(error(IssueCode.INVALID_PARAMETER, "usl", "The lower limit LSL must be less than USL."))
    values = _finite_numeric(data[arguments["value_col"]]).dropna()
    if len(values) < 5:
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "value_col",
                            f"At least 5 finite observations are required; available: {len(values)}."))
    elif float(values.std(ddof=1)) <= 0:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "value_col", "The standard deviation is zero: the indices are not defined."))
    if target is not None and ((lsl is not None and target < lsl) or (usl is not None and target > usl)):
        warnings.append(error(IssueCode.DATA_QUALITY, "target", "The target is outside the specification limits."))
    excluded = len(data) - len(values)
    if excluded:
        warnings.append(error(IssueCode.EXCLUDED_VALUES, "value_col",
                              f"{excluded} missing, non-numeric or infinite values will be excluded."))
    return result(errors, warnings)
