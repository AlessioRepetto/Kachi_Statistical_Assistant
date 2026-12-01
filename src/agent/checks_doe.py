"""Checks for the DOE design generator and for the analysis of an executed two-level experiment."""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.agent.checks_basic import error, result
from src.agent.schemas import IssueCode, ValidationResult
from src.doe.analysis import (
    DOEAnalysisError,
    _safe_factor_name,
    build_doe_model_matrix,
    encode_two_level_factors,
)


MAX_RUNS = 2560
RESERVED_COLUMNS = {"run_order", "standard_order", "replicate"}


def design_checks(data: Any, arguments: dict[str, Any]) -> ValidationResult:
    names = [factor["name"] for factor in arguments["factors"]]
    errors = []
    reserved = [name for name in names if name.lower() in RESERVED_COLUMNS]
    if reserved:
        errors.append(error(IssueCode.INVALID_PARAMETER, "factors",
                            "Factor names reserved by the plan: " + ", ".join(reserved) + "."))
    columns = ["run_order", "standard_order", "replicate", *[f"{name}_coded" for name in names], *names]
    if len(columns) != len(set(columns)):
        errors.append(error(IssueCode.INVALID_PARAMETER, "factors",
                            "The factor names produce duplicate columns in the plan: use distinct names."))
    runs = 2 ** len(names) * arguments["replicates"]
    if runs > MAX_RUNS:
        errors.append(error(IssueCode.NOT_ESTIMABLE, "replicates",
                            f"The plan would have {runs} runs (maximum {MAX_RUNS})."))
    warnings = []
    if not arguments["randomize"]:
        warnings.append(error(IssueCode.DATA_QUALITY, "randomize",
                              "The plan is not randomized: the execution order follows the standard order."))
    return result(errors, warnings)


def _spurious(column: str) -> bool:
    return column.lower() in RESERVED_COLUMNS or column.lower().endswith("_coded")


def doe_dataset_checks(min_factors: int):
    """Checks shared by every DOE analysis: factors, response, collisions, aliasing, estimability."""

    def checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
        response, factors = arguments["response_col"], arguments["factor_cols"]
        include_interactions = arguments.get("include_interactions")
        errors, warnings = [], []
        if response in factors:
            return result([error(IssueCode.INVALID_PARAMETER, "factor_cols", "The response cannot also be a factor.")])
        if len(factors) < min_factors:
            return result([error(IssueCode.INVALID_PARAMETER, "factor_cols",
                                 f"At least {min_factors} two-level factors are required for this analysis.")])
        spurious = [column for column in factors if _spurious(column)]
        if spurious:
            return result([error(IssueCode.INVALID_PARAMETER, "factor_cols",
                                 "Plan service columns chosen as factors: " + ", ".join(spurious)
                                 + ". Specify only the experimental factors (no column is removed automatically).")])
        safe = [_safe_factor_name(column) for column in factors]
        if len(set(safe)) != len(safe):
            return result([error(IssueCode.NOT_ESTIMABLE, "factor_cols",
                                 "Two factors have the same coded name and would overwrite each other: rename the columns.")])
        y = pd.to_numeric(data[response], errors="coerce").replace([np.inf, -np.inf], np.nan)
        complete_mask = y.notna() & data[factors].notna().all(axis=1)
        complete = data.loc[complete_mask]
        if len(complete) < 3:
            return result([error(IssueCode.INSUFFICIENT_VALID_VALUES, "response_col",
                                 f"At least 3 complete and finite observations are required; available: {len(complete)}.")])
        for column in factors:
            raw_levels = data[column].dropna().nunique()
            used_levels = complete[column].nunique()
            if raw_levels != 2 or used_levels != 2:
                errors.append(error(IssueCode.INVALID_PARAMETER, "factor_cols",
                                    f"Factor '{column}' must have exactly two levels (also in the complete rows): "
                                    f"found {raw_levels} in the column and {used_levels} in the complete rows."))
        if errors:
            return result(errors)
        if y[complete_mask].nunique() < 2:
            return result([error(IssueCode.NOT_ESTIMABLE, "response_col", "The response is constant: no effect is estimable.")])
        encoded, _ = encode_two_level_factors(complete, factors)
        for a, b in combinations(encoded.columns, 2):
            if abs(float(np.corrcoef(encoded[a], encoded[b])[0, 1])) > 1 - 1e-12:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "factor_cols",
                                    f"Factors '{a}' and '{b}' are perfectly confounded (same partition of the rows): "
                                    "choose one."))
        if errors:
            return result(errors)
        if include_interactions is not None:
            try:
                _, design, _, _ = build_doe_model_matrix(complete, response, factors, bool(include_interactions))
            except DOEAnalysisError as exc:
                return result([error(IssueCode.NOT_ESTIMABLE, "factor_cols", str(exc))])
            if np.linalg.matrix_rank(design.to_numpy(dtype=float)) < design.shape[1]:
                errors.append(error(IssueCode.NOT_ESTIMABLE, "factor_cols",
                                    "The model is not estimable: there are missing factor combinations or confounded terms "
                                    "(aliasing); missing combinations are not invented."))
            elif len(complete) - design.shape[1] <= 0:
                warnings.append(error(IssueCode.DATA_QUALITY, "factor_cols",
                                      "The model is saturated (no residual degrees of freedom): the effects are useful as screening, "
                                      "but p-values and intervals are not available."))
        excluded = len(data) - len(complete)
        if excluded:
            warnings.append(error(IssueCode.EXCLUDED_ROWS, "response_col",
                                  f"{excluded} rows will be excluded because the response or the factors are missing, non-numeric or infinite."))
        cells = complete.groupby(factors).size()
        if cells.nunique() > 1 or len(cells) < 2 ** len(factors):
            warnings.append(error(IssueCode.DATA_QUALITY, "factor_cols",
                                  "The observed design is not a balanced complete factorial: the interpretation requires caution."))
        return result(errors, warnings)

    return checks


def optimization_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    base = doe_dataset_checks(1)(data, arguments)
    if not base.valid:
        return base
    objective, target = arguments["objective"], arguments.get("target")
    errors = []
    if objective == "target":
        if target is None:
            errors.append(error(IssueCode.MISSING_PARAMETER, "target", "What is the target value of the response?"))
        elif not math.isfinite(target):
            errors.append(error(IssueCode.INVALID_PARAMETER, "target", "The target must be a finite number."))
    elif target is not None:
        errors.append(error(IssueCode.INVALID_PARAMETER, "target", "The target is specified only with the 'target' objective."))
    return result(errors, base.warnings)
