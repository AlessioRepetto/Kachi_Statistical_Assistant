"""Capability-specific checks for two-group, paired and proportion tests (run before any executor)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.checks_basic import converted_pairs, error, result
from src.agent.counts import outcome_counts
from src.agent.schemas import Issue, IssueCode, ValidationResult
from src.stats.hypothesis_tests import chi_square_counts


def _clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


def _two_groups(data: pd.DataFrame, arguments: dict[str, Any]) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    value_col, group_col = arguments["value_col"], arguments["group_col"]
    subset = data[[value_col, group_col]].dropna()
    x1 = _clean(subset.loc[subset[group_col] == arguments["group_a"], value_col])
    x2 = _clean(subset.loc[subset[group_col] == arguments["group_b"], value_col])
    return x1, x2, subset


def two_group_checks(min_each: int, parametric: bool):
    """Checks for two independent groups: distinct columns and levels, enough values, estimable statistic."""

    def checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
        errors, warnings = [], []
        if arguments["value_col"] == arguments["group_col"]:
            errors.append(error(IssueCode.INVALID_PARAMETER, "group_col",
                                "The group column must be different from the numeric column."))
        if str(arguments["group_a"]) == str(arguments["group_b"]):
            errors.append(error(IssueCode.INVALID_PARAMETER, "group_b", "The two groups to compare must be different."))
        if errors:
            return result(errors)
        x1, x2, subset = _two_groups(data, arguments)
        for label, values in (("A", x1), ("B", x2)):
            if len(values) < min_each:
                errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "value_col",
                                    f"Group {label} requires at least {min_each} finite numeric observations; "
                                    f"available: {len(values)}."))
        if not errors:
            if parametric and x1.std(ddof=1) == 0 and x2.std(ddof=1) == 0:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "value_col",
                                    "Both groups have zero variance: the t-test is not defined."))
            if not parametric and pd.concat([x1, x2]).nunique() < 2:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "value_col",
                                    "All the values of the two groups are equal: the test is not defined."))
        in_groups = int(subset[arguments["group_col"]].isin([arguments["group_a"], arguments["group_b"]]).sum())
        unused = len(data) - in_groups
        if unused:
            warnings.append(error(IssueCode.EXCLUDED_ROWS, "group_col",
                                  f"{unused} rows (missing values or other levels of the group) are not used by the comparison."))
        invalid = in_groups - len(x1) - len(x2)
        if invalid:
            warnings.append(error(IssueCode.EXCLUDED_VALUES, "value_col",
                                  f"{invalid} non-numeric or infinite values in the two groups will be excluded."))
        return result(errors, warnings)

    return checks


def paired_checks(min_pairs: int, parametric: bool):
    """Checks for paired measures: distinct columns, complete finite pairs on the same row, estimable differences."""

    def checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
        before, after = arguments["before_col"], arguments["after_col"]
        if before == after:
            return result([error(IssueCode.INVALID_PARAMETER, "after_col", "The before and after columns must be different.")])
        pairs = converted_pairs(data, [before, after])
        errors, warnings = [], []
        if len(pairs) < min_pairs:
            errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "before_col",
                                f"At least {min_pairs} complete and finite pairs are required; available: {len(pairs)}."))
        else:
            difference = pairs[after] - pairs[before]
            if parametric and difference.std(ddof=1) == 0:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "before_col",
                                    "All the differences are equal: the paired t-test is not defined."))
            if not parametric and (difference == 0).all():
                errors.append(error(IssueCode.NOT_ESTIMABLE, "before_col",
                                    "All the differences are zero: Wilcoxon is not applicable."))
            if not parametric and int((difference != 0).sum()) < 6:
                warnings.append(error(IssueCode.DATA_QUALITY, "before_col",
                                      "Fewer than 6 non-zero differences: the test has little power."))
        excluded = len(data) - len(pairs)
        if excluded:
            warnings.append(error(IssueCode.EXCLUDED_ROWS, "before_col",
                                  f"{excluded} rows with an incomplete, non-numeric or infinite pair will be excluded together "
                                  "(the two series are not cleaned separately)."))
        return result(errors, warnings)

    return checks


def _approximation_warnings(successes: int, nobs: int, label: str = "") -> list[Issue]:
    if min(successes, nobs - successes) < 5:
        return [error(IssueCode.DATA_QUALITY, None,
                      f"{label}Fewer than 5 successes or failures: the normal approximation of the z-test is unreliable.")]
    return []


def one_proportion_counts_checks(data: Any, arguments: dict[str, Any]) -> ValidationResult:
    successes, nobs, target = arguments["successes"], arguments["nobs"], arguments["target_prop"]
    if successes > nobs:
        return result([error(IssueCode.INVALID_COUNTS, "successes",
                             "Successes cannot exceed the number of observations.")])
    warnings = _approximation_warnings(successes, nobs)
    if min(nobs * target, nobs * (1 - target)) < 5:
        warnings.append(error(IssueCode.DATA_QUALITY, "target_prop",
                              "With this target and number of observations the expected counts are below 5: "
                              "the normal approximation is unreliable."))
    return result([], warnings)


def _pooled_degenerate(successes_a: int, nobs_a: int, successes_b: int, nobs_b: int) -> bool:
    return (successes_a + successes_b) / (nobs_a + nobs_b) in (0.0, 1.0)


def two_proportion_counts_checks(data: Any, arguments: dict[str, Any]) -> ValidationResult:
    sa, na, sb, nb = (arguments[key] for key in ("successes_a", "nobs_a", "successes_b", "nobs_b"))
    errors = []
    if sa > na:
        errors.append(error(IssueCode.INVALID_COUNTS, "successes_a",
                            "The successes of group A cannot exceed the observations."))
    if sb > nb:
        errors.append(error(IssueCode.INVALID_COUNTS, "successes_b",
                            "The successes of group B cannot exceed the observations."))
    if errors:
        return result(errors)
    if _pooled_degenerate(sa, na, sb, nb):
        return result([error(IssueCode.NOT_ESTIMABLE, "successes_a",
                             "The pooled proportion is 0 or 1: the z-test statistic is not defined.")])
    return result([], _approximation_warnings(sa, na, "Group A: ") + _approximation_warnings(sb, nb, "Group B: "))


def _missing_outcome_warning(frame: pd.DataFrame, outcome_col: str, label: str = "") -> list[Issue]:
    missing = int(frame[outcome_col].isna().sum())
    if missing:
        return [error(IssueCode.EXCLUDED_ROWS, outcome_col,
                      f"{label}{missing} rows with a missing outcome are excluded from the number of observations.")]
    return []


def one_proportion_dataset_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    outcome_col, event = arguments["outcome_col"], arguments["success_value"]
    successes, nobs = outcome_counts(data, outcome_col, event)
    if nobs < 1:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "outcome_col",
                             "The outcome column contains no valid observations.")])
    warnings = _missing_outcome_warning(data, outcome_col) + _approximation_warnings(successes, nobs)
    if data[outcome_col].nunique(dropna=True) > 2:
        warnings.append(error(IssueCode.DATA_QUALITY, outcome_col,
                              "The outcome column has more than two values: all the values other than the chosen event "
                              "are treated as non-events."))
    return result([], warnings)


def two_proportion_dataset_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    outcome_col, group_col, event = arguments["outcome_col"], arguments["group_col"], arguments["success_value"]
    errors = []
    if outcome_col == group_col:
        errors.append(error(IssueCode.INVALID_PARAMETER, "group_col",
                            "The group column must be different from the outcome column."))
    if str(arguments["group_a"]) == str(arguments["group_b"]):
        errors.append(error(IssueCode.INVALID_PARAMETER, "group_b", "The two groups to compare must be different."))
    if errors:
        return result(errors)
    sa, na = outcome_counts(data, outcome_col, event, group_col, arguments["group_a"])
    sb, nb = outcome_counts(data, outcome_col, event, group_col, arguments["group_b"])
    for label, count in (("A", na), ("B", nb)):
        if count < 1:
            errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "outcome_col", f"Group {label} has no valid outcomes."))
    if errors:
        return result(errors)
    if _pooled_degenerate(sa, na, sb, nb):
        return result([error(IssueCode.NOT_ESTIMABLE, "success_value",
                             "The pooled proportion is 0 or 1: the z-test statistic is not defined.")])
    group_a = data[data[group_col] == arguments["group_a"]]
    group_b = data[data[group_col] == arguments["group_b"]]
    warnings = (_missing_outcome_warning(group_a, outcome_col, "Group A: ")
                + _missing_outcome_warning(group_b, outcome_col, "Group B: ")
                + _approximation_warnings(sa, na, "Group A: ") + _approximation_warnings(sb, nb, "Group B: "))
    return result([], warnings)


def chi_square_dataset_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    from src.agent.checks_models import MAX_LEVELS

    try:
        chi_square_counts(data, arguments["row_col"], arguments["col_col"], MAX_LEVELS)
    except ValueError as exc:
        return result([error(IssueCode.NOT_ESTIMABLE, "row_col", str(exc))])
    return result()
