"""Contracts of the user-supplied structured tables (Cause & Effect matrix, FMEA). Nothing is completed or converted."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.agent.checks_basic import error, result
from src.agent.schemas import IssueCode, ValidationResult
from src.agent.structured_inputs import TableEntry
from src.quality.cause_effect_matrix import VALID_RELATIONSHIP_SCORES
from src.quality.fmea import FMEA_COLUMNS, create_empty_fmea


FMEA_REQUIRED_COLUMNS = ("failure_mode", "severity", "occurrence", "detection")
WEIGHT_RANGE = (1.0, 10.0)


def _invalid(message: str, field: str = "table_ref"):
    return error(IssueCode.INVALID_TABLE, field, message)


def blank_fmea_template(n_rows: int = 6) -> pd.DataFrame:
    """An empty form to fill in: the ratings are left missing (the baseline template pre-fills 1)."""
    frame = create_empty_fmea(n_rows)
    for column in ("severity", "occurrence", "detection"):
        frame[column] = pd.array([pd.NA] * len(frame), dtype="Int64")
    return frame


def cause_effect_table_checks(entry: TableEntry) -> ValidationResult:
    frame, meta, errors = entry.frame, entry.meta, []
    if "input_variable" not in frame.columns:
        return result([_invalid("The C&E matrix requires the 'input_variable' column with the process inputs.")])
    ctqs = [column for column in frame.columns if column != "input_variable"]
    if not ctqs:
        return result([_invalid("The C&E matrix requires at least one CTQ/output.")])
    if len(set(map(str, ctqs))) != len(ctqs):
        errors.append(_invalid("CTQ names must be unique."))
    identifiers = frame["input_variable"]
    labels = identifiers.astype(str).str.strip()
    if identifiers.isna().any() or labels.eq("").any():
        errors.append(_invalid("Every process input must have a non-empty identifier."))
    elif labels.duplicated().any():
        errors.append(_invalid("The identifiers of the process inputs must be unique."))
    weights = meta.get("ctq_weights", {})
    missing = [str(column) for column in ctqs if column not in weights]
    extra = [str(name) for name in weights if name not in ctqs]
    if missing or extra:
        errors.append(_invalid("Weights must be complete and refer to the CTQs of the matrix"
                               + (f" (missing: {', '.join(missing)})" if missing else "")
                               + (f" (unknown CTQs: {', '.join(extra)})" if extra else "") + "."))
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) \
                or not WEIGHT_RANGE[0] <= weight <= WEIGHT_RANGE[1]:
            errors.append(_invalid(f"The weight of CTQ '{name}' must be a number between 1 and 10."))
    scores = frame[ctqs].apply(pd.to_numeric, errors="coerce")
    if scores.isna().any().any():
        errors.append(_invalid("Missing or non-numeric scores are not allowed: no cell is converted to zero."))
    else:
        invalid = sorted(set(scores.to_numpy().ravel().tolist()) - VALID_RELATIONSHIP_SCORES)
        if invalid:
            errors.append(_invalid("The only allowed relationship scores are 0, 1, 3 and 9."))
    return result(errors)


def fmea_table_checks(entry: TableEntry) -> ValidationResult:
    frame, errors = entry.frame, []
    missing = [column for column in FMEA_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        return result([_invalid("The FMEA table requires the columns: " + ", ".join(missing) + ".")])
    modes = frame["failure_mode"]
    if modes.isna().any() or modes.astype(str).str.strip().eq("").any():
        errors.append(_invalid("Every FMEA row must have a failure mode described by the user."))
    for column in ("severity", "occurrence", "detection"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            errors.append(_invalid(f"Column {column} contains missing or non-numeric ratings: "
                                   "no rating is inferred."))
        elif not (values % 1 == 0).all():
            errors.append(_invalid(f"Column {column} requires integer ratings."))
        elif not values.between(1, 10).all():
            errors.append(_invalid(f"Column {column} must contain values from 1 to 10."))
    return result(errors)


def doe_table_checks(entry: TableEntry) -> ValidationResult:
    """The format of a DOE table: one column per factor with its two levels, one numeric column with the response
    measured on each run, one row per run (no empty cell, since nothing is inferred). Which column is the response
    and which are the factors is said by the user when the table is linked to an experiment."""
    frame = entry.frame
    if len(frame.columns) < 2 or len(frame) < 2:
        return result([_invalid("A DOE table needs at least one factor column, one response column and two runs.")])
    errors = []
    if frame.isna().any().any() or frame.astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        errors.append(_invalid("Every run needs a value in every column: no value is inferred."))
    two_levels = [column for column in frame.columns if frame[column].nunique(dropna=True) == 2]
    if not two_levels:
        errors.append(_invalid("No column has exactly two levels: one column per factor, with its two real levels."))
    responses = [column for column in frame.columns if column not in two_levels
                 and pd.api.types.is_numeric_dtype(frame[column])]
    if not responses:
        errors.append(_invalid("No numeric column besides the factors: one column with the response measured on each "
                               "run."))
    return result(errors)
