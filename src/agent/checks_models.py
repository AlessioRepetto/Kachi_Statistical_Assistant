"""Capability-specific checks for ANOVA and regression (estimability is verified before any model is fitted)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from patsy import dmatrix

from src.agent.checks_basic import converted_pairs, error, result
from src.agent.schemas import Issue, IssueCode, ValidationResult
from src.stats.logistic import LogisticFitError, check_binary_outcome, fit_logistic, prepare_logistic_data
from src.stats.regression import prepare_multiple_regression_data


MAX_LEVELS = 30
MAX_CATEGORY_LEVELS = 20
MAX_ENCODED_PREDICTORS = 30


def logistic_regression_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    y, names, event, alpha = (arguments[key] for key in ("y_col", "x_cols", "success_value", "alpha"))
    if y in names:
        return result([error(IssueCode.INVALID_PARAMETER, "x_cols", "The response Y cannot also be a predictor.")])
    try:
        prepared = prepare_logistic_data(data, y, names, event)
        fit_logistic(prepared, alpha)
    except LogisticFitError as exc:
        return result([error(IssueCode.NOT_ESTIMABLE, "x_cols", str(exc), columns=list(exc.columns),
                             blocked_by_vif=list(exc.blocked_by_vif))])
    return result()


def logistic_selection_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    from src.agent.tools.logistic_tools import selection_refusal

    y, names, event = (arguments[key] for key in ("y_col", "x_cols", "success_value"))
    if y in names:
        return result([error(IssueCode.INVALID_PARAMETER, "x_cols", "The response Y cannot also be a candidate.")])
    outside = [column for column in arguments.get("group_cols") or [] if column not in names]
    if outside:
        written = ", ".join(f"`{column}`" for column in outside)
        return result([error(IssueCode.INVALID_PARAMETER, "group_cols", f"Columns to read by groups must be candidates: {written}.")])
    try:
        check_binary_outcome(data[y], event)
    except LogisticFitError as exc:
        return result([error(IssueCode.NOT_ESTIMABLE, "y_col", str(exc))])
    reason = selection_refusal(data, arguments)
    return result([error(IssueCode.NOT_ESTIMABLE, "x_cols", reason)] if reason else [])


def _anova_frame(data: pd.DataFrame, y_col: str, factors: list[str]) -> pd.DataFrame:
    """Same cleaning as the baseline ANOVA: complete rows, numeric response, factors as text."""
    frame = data[[y_col, *factors]].copy().dropna()
    frame[y_col] = pd.to_numeric(frame[y_col], errors="coerce")
    frame = frame.dropna(subset=[y_col])
    for factor in factors:
        frame[factor] = frame[factor].astype(str)
    return frame


def _common_anova_errors(data: pd.DataFrame, y_col: str, factors: list[str], frame: pd.DataFrame) -> list[Issue]:
    errors = []
    if len(set([y_col, *factors])) != len(factors) + 1:
        errors.append(error(IssueCode.INVALID_PARAMETER, factors[0],
                            "Response and factors must be distinct columns."))
        return errors
    if len(frame) < 3:
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, y_col,
                            f"At least 3 valid observations are required; available: {len(frame)}."))
        return errors
    if np.isinf(frame[y_col].to_numpy(dtype=float)).any():
        errors.append(error(IssueCode.NON_FINITE, y_col, f"Column '{y_col}' contains infinite values."))
    for factor in factors:
        raw_levels = data.loc[frame.index, factor].nunique()
        if raw_levels != frame[factor].nunique():
            errors.append(error(IssueCode.INVALID_PARAMETER, factor,
                                f"The levels of '{factor}' become indistinguishable as text: use a unique coding."))
        if frame[factor].nunique() > MAX_LEVELS:
            errors.append(error(IssueCode.NOT_ESTIMABLE, factor,
                                f"Factor '{factor}' has more than {MAX_LEVELS} levels."))
    return errors


def _excluded_warning(data: pd.DataFrame, frame: pd.DataFrame) -> list[Issue]:
    excluded = len(data) - len(frame)
    if excluded:
        return [error(IssueCode.EXCLUDED_ROWS, None,
                      f"{excluded} rows will be excluded because of missing or non-numeric values in the response or in the factors.")]
    return []


def one_way_anova_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    y_col, group_col = arguments["response_col"], arguments["group_col"]
    frame = _anova_frame(data, y_col, [group_col]) if y_col != group_col else frame_empty()
    errors = _common_anova_errors(data, y_col, [group_col], frame)
    if errors:
        return result(errors)
    counts = frame.groupby(group_col)[y_col].count()
    if len(counts) < 2:
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "group_col", "The factor must have at least two levels."))
    small = [str(level) for level, count in counts.items() if count < 2]
    if small:
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "group_col",
                            "Each group requires at least 2 observations; insufficient: " + ", ".join(small[:5]) + "."))
    if not errors:
        within = frame[y_col] - frame.groupby(group_col)[y_col].transform("mean")
        if float((within ** 2).sum()) == 0:
            errors.append(error(IssueCode.NOT_ESTIMABLE, y_col,
                                "The variability within the groups is zero: the F statistic is not defined."))
    return result(errors, _excluded_warning(data, frame))


def frame_empty() -> pd.DataFrame:
    return pd.DataFrame({"x": []})


def two_way_anova_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    y_col, factor_a, factor_b = arguments["response_col"], arguments["factor_a"], arguments["factor_b"]
    interaction = arguments["include_interaction"]
    if len({y_col, factor_a, factor_b}) < 3:
        return result([error(IssueCode.INVALID_PARAMETER, "factor_b", "Response and factors must be distinct columns.")])
    frame = _anova_frame(data, y_col, [factor_a, factor_b])
    errors = _common_anova_errors(data, y_col, [factor_a, factor_b], frame)
    if errors:
        return result(errors)
    for factor in (factor_a, factor_b):
        if frame[factor].nunique() < 2:
            errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, factor,
                                f"Factor '{factor}' must have at least two levels."))
    if errors:
        return result(errors)
    renamed = frame.rename(columns={y_col: "y", factor_a: "factor_a", factor_b: "factor_b"})
    formula = "C(factor_a) * C(factor_b)" if interaction else "C(factor_a) + C(factor_b)"
    design = np.asarray(dmatrix(formula, renamed))
    warnings = _excluded_warning(data, frame)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "factor_b",
                            "The design is not estimable: there are missing or collinear factor×factor cells "
                            "(missing cells are not invented)."))
    elif len(renamed) <= design.shape[1]:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "include_interaction",
                            "No residual degrees of freedom remain for inference: more observations are needed "
                            "(for example replicates) or a model without interaction."))
    else:
        beta, *_ = np.linalg.lstsq(design, renamed["y"].to_numpy(dtype=float), rcond=None)
        residual = renamed["y"].to_numpy(dtype=float) - design @ beta
        if float((residual ** 2).sum()) <= 1e-12 * max(1.0, float((renamed["y"] ** 2).sum())):
            errors.append(error(IssueCode.NOT_ESTIMABLE, "response_col",
                                "The model reproduces the data exactly: the F statistic is not defined."))
        cells = renamed.groupby(["factor_a", "factor_b"]).size()
        if cells.nunique() > 1:
            warnings.append(error(IssueCode.DATA_QUALITY, None,
                                  "The design is unbalanced (different number of observations across cells): "
                                  "the interpretation of the effects requires caution."))
    return result(errors, warnings)


def simple_regression_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    y_col, x_col = arguments["y_col"], arguments["x_col"]
    if y_col == x_col:
        return result([error(IssueCode.INVALID_PARAMETER, "x_col", "X and Y must be different columns.")])
    pairs = converted_pairs(data, [y_col, x_col])
    errors = []
    if len(pairs) < 3:
        errors.append(error(IssueCode.INSUFFICIENT_VALID_VALUES, "x_col",
                            f"At least 3 complete finite pairs are required; available: {len(pairs)}."))
    else:
        if pairs[x_col].nunique() < 2:
            errors.append(error(IssueCode.CONSTANT_COLUMN, "x_col", "Variable X must have at least two distinct values."))
        elif pairs[y_col].nunique() < 2:
            errors.append(error(IssueCode.NOT_ESTIMABLE, "y_col", "Variable Y is constant: R² is not defined."))
        else:
            slope, intercept = np.polyfit(pairs[x_col].to_numpy(), pairs[y_col].to_numpy(), 1)
            residual = pairs[y_col].to_numpy() - (slope * pairs[x_col].to_numpy() + intercept)
            if float((residual ** 2).sum()) <= 1e-12 * max(1.0, float((pairs[y_col] ** 2).sum())):
                errors.append(error(IssueCode.NOT_ESTIMABLE, "y_col",
                                    "The line reproduces the data exactly: standard errors and t statistics are not defined."))
    warnings = []
    excluded = len(data) - len(pairs)
    if excluded:
        warnings.append(error(IssueCode.EXCLUDED_ROWS, "x_col",
                              f"{excluded} rows will be excluded because the X/Y pair is incomplete, non-numeric or infinite."))
    return result(errors, warnings)


def categorical_encoding(frame: pd.DataFrame, x_cols: list[str]) -> list[dict[str, Any]]:
    """Declared dummy encoding (drop_first=True, levels sorted as text) for the non-numeric predictors."""
    rows = []
    for column in x_cols:
        if pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column]):
            continue
        levels = sorted(frame[column].astype(str).unique())
        rows.append({"variable": column, "reference_level": levels[0],
                     "encoded_columns": [f"{column}_{level}" for level in levels[1:]]})
    return rows


def multiple_regression_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    y_col, x_cols = arguments["y_col"], arguments["x_cols"]
    if y_col in x_cols:
        return result([error(IssueCode.INVALID_PARAMETER, "x_cols", "The response Y cannot also be among the Xs.")])
    complete = data[[y_col, *x_cols]].dropna()
    errors, warnings = [], []
    for column in x_cols:
        numeric = pd.api.types.is_numeric_dtype(data[column]) and not pd.api.types.is_bool_dtype(data[column])
        levels = complete[column].nunique()
        if not numeric and levels > MAX_CATEGORY_LEVELS:
            errors.append(error(IssueCode.NOT_ESTIMABLE, "x_cols",
                                f"Categorical variable '{column}' has {levels} levels (maximum {MAX_CATEGORY_LEVELS})."))
        elif levels < 2:
            errors.append(error(IssueCode.CONSTANT_COLUMN, "x_cols",
                                f"Predictor '{column}' is constant or has only one level among the complete rows."))
    if errors:
        return result(errors)
    try:
        y, design, _ = prepare_multiple_regression_data(data, y_col, x_cols)
    except ValueError as exc:
        return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "x_cols", str(exc))])
    predictors = design.drop(columns=["const"])
    if predictors.columns.duplicated().any():
        errors.append(error(IssueCode.NOT_ESTIMABLE, "x_cols",
                            "After encoding two columns have the same name: rename the conflicting variables."))
    elif predictors.shape[1] > MAX_ENCODED_PREDICTORS:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "x_cols",
                            f"After encoding there are {predictors.shape[1]} predictors (maximum {MAX_ENCODED_PREDICTORS})."))
    elif (predictors.nunique() < 2).any():
        constant = [str(column) for column in predictors.columns[predictors.nunique() < 2]]
        errors.append(error(IssueCode.CONSTANT_COLUMN, "x_cols", "Constant predictors after encoding: " + ", ".join(constant) + "."))
    elif np.linalg.matrix_rank(design.to_numpy(dtype=float)) < design.shape[1]:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "x_cols",
                            "The predictors are perfectly collinear (design matrix of incomplete rank)."))
    else:
        beta, *_ = np.linalg.lstsq(design.to_numpy(dtype=float), y.to_numpy(dtype=float), rcond=None)
        residual = y.to_numpy(dtype=float) - design.to_numpy(dtype=float) @ beta
        if float((residual ** 2).sum()) <= 1e-12 * max(1.0, float((y ** 2).sum())):
            errors.append(error(IssueCode.NOT_ESTIMABLE, "y_col",
                                "The model reproduces the data exactly: standard errors and t statistics are not defined."))
        if y.nunique() < 2:
            errors.append(error(IssueCode.NOT_ESTIMABLE, "y_col", "Variable Y is constant: R² is not defined."))
    excluded = len(data) - len(y)
    if excluded:
        warnings.append(error(IssueCode.EXCLUDED_ROWS, "x_cols",
                              f"{excluded} rows will be excluded because of missing, non-numeric or infinite values in Y or in the X columns."))
    return result(errors, warnings)


def multiple_regression_selection_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    """The selection of the columns: Y outside the candidates, the columns read by groups among them, and at least one
    model the registered multiple regression can estimate (otherwise the refusal says why, column by column)."""
    from src.agent.tools.selection_tools import refusal

    y_col, x_cols, groups = arguments["y_col"], arguments["x_cols"], arguments.get("group_cols") or []
    if y_col in x_cols:
        return result([error(IssueCode.INVALID_PARAMETER, "x_cols",
                             "The response Y cannot also be among the candidate columns.")])
    outside = [column for column in groups if column not in x_cols]
    if outside:
        return result([error(IssueCode.INVALID_PARAMETER, "group_cols",
                             "The columns to read by groups must be among the candidate columns: "
                             + ", ".join(outside) + ".")])
    reason = refusal(data, y_col, x_cols, groups, arguments["alpha"])
    return result([error(IssueCode.NOT_ESTIMABLE, "x_cols", reason)] if reason else [])
