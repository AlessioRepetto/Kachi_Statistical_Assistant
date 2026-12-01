"""Deterministic, bounded semantic/statistical profile of the columns of the selected dataset.

Computed locally from the user's data with documented rules; nothing here is sent to a model and nothing authorises an
execution. The rules are conservative: an integer variable is never forced into "count" or "ordinal"; a doubtful case
is reported with a lower confidence instead of a stronger label.
"""
from __future__ import annotations

import re
from enum import Enum

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


LOW_CARDINALITY = 10          # numeric with at most this many distinct values -> numeric_discrete
HIGH_CARDINALITY = 20         # categorical with more levels than this is a poor grouping variable
IDENTIFIER_MIN_ROWS = 20      # identifier rules need enough observations to be meaningful
IDENTIFIER_UNIQUE_RATIO = 0.98
NAMED_IDENTIFIER_RATIO = 0.9
MAX_PROFILED_COLUMNS = 200
_ID_NAME = re.compile(r"(?:^|[^a-z])(?:id|uid|uuid|guid|code|codice|key|matricola|idx|index)(?:$|[^a-z])")


class StatisticalType(str, Enum):
    IDENTIFIER = "identifier"
    BINARY = "binary"
    CATEGORICAL = "categorical"
    NUMERIC_DISCRETE = "numeric_discrete"
    NUMERIC_CONTINUOUS = "numeric_continuous"
    DATETIME = "datetime"
    UNKNOWN = "unknown"


class Suitability(str, Enum):
    SUITABLE = "SUITABLE"
    SUITABLE_WITH_CAUTION = "SUITABLE_WITH_CAUTION"
    NEEDS_SEMANTIC_CONFIRMATION = "NEEDS_SEMANTIC_CONFIRMATION"
    UNSUITABLE = "UNSUITABLE"


class VariableProfile(BaseModel):
    name: str = Field(max_length=200)
    physical_dtype: str = Field(max_length=40)
    statistical_type: StatisticalType
    role_hint: str | None = Field(default=None, max_length=30)
    distinct_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    is_constant: bool = False
    source: str = "deterministic_rule"
    confidence: str = "high"
    rule: str = Field(default="", max_length=40)


ROLE_HINTS = {
    StatisticalType.IDENTIFIER: "label",
    StatisticalType.BINARY: "flag",
    StatisticalType.CATEGORICAL: "group_candidate",
    StatisticalType.NUMERIC_DISCRETE: "discrete_measure",
    StatisticalType.NUMERIC_CONTINUOUS: "measure",
    StatisticalType.DATETIME: "time",
}


def name_suggests_identifier(name: str) -> bool:
    return bool(_ID_NAME.search(str(name).lower()))


def _classify(series: pd.Series, name: str) -> tuple[StatisticalType, str, str]:
    """(type, rule id, confidence) from the non-missing values and the physical type."""
    is_bool = pd.api.types.is_bool_dtype(series)
    is_numeric = pd.api.types.is_numeric_dtype(series) and not is_bool
    valid = series.dropna()
    if is_numeric:
        valid = valid[np.isfinite(valid.astype(float))]
    count = len(valid)
    if count == 0:
        return StatisticalType.UNKNOWN, "no_usable_values", "high"
    if pd.api.types.is_datetime64_any_dtype(series):
        return StatisticalType.DATETIME, "datetime_dtype", "high"
    distinct = int(valid.nunique())
    if distinct == 1:
        return StatisticalType.UNKNOWN, "constant", "high"
    if is_bool or distinct == 2:
        return StatisticalType.BINARY, "two_values", "high"
    ratio = distinct / count
    if not is_numeric:
        if count >= IDENTIFIER_MIN_ROWS and (ratio >= IDENTIFIER_UNIQUE_RATIO
                                             or (name_suggests_identifier(name) and ratio >= NAMED_IDENTIFIER_RATIO)):
            return StatisticalType.IDENTIFIER, "near_unique_text", "medium"
        return StatisticalType.CATEGORICAL, "text_or_category", "high"
    values = valid.astype(float).to_numpy()
    integer_valued = bool(np.all(values == np.round(values)))
    if integer_valued and count >= IDENTIFIER_MIN_ROWS and ratio >= IDENTIFIER_UNIQUE_RATIO:
        ordered = np.sort(np.unique(values))
        consecutive = bool(np.all(np.diff(ordered) == 1))
        if consecutive or name_suggests_identifier(name):
            return StatisticalType.IDENTIFIER, "unique_integer_sequence" if consecutive else "unique_integer_named_id", "medium"
    if distinct <= LOW_CARDINALITY:
        return StatisticalType.NUMERIC_DISCRETE, "few_distinct_numeric", "high" if integer_valued else "medium"
    return StatisticalType.NUMERIC_CONTINUOUS, "many_distinct_numeric", "medium" if integer_valued else "high"


def profile_variable(series: pd.Series, name: str | None = None) -> VariableProfile:
    label = str(name if name is not None else series.name)
    kind, rule, confidence = _classify(series, label)
    valid = series.dropna()
    distinct = int(valid.nunique()) if len(valid) else 0
    return VariableProfile(
        name=label, physical_dtype=str(series.dtype)[:40], statistical_type=kind, role_hint=ROLE_HINTS.get(kind),
        distinct_count=distinct, missing_count=int(series.isna().sum()), is_constant=distinct == 1 and len(valid) > 0,
        confidence=confidence, rule=rule)


def profile_dataset(data: pd.DataFrame | None) -> dict[str, VariableProfile]:
    """Profiles by column name; empty for a missing/empty dataset or duplicated names (the structure gate reports those)."""
    if not isinstance(data, pd.DataFrame) or data.empty or data.columns.duplicated().any():
        return {}
    return {str(column): profile_variable(data[column], str(column)) for column in list(data.columns)[:MAX_PROFILED_COLUMNS]}


def describe_type(profile: VariableProfile) -> str:
    """English wording of the statistical type, qualified when the label is a doubtful one."""
    wording = {
        StatisticalType.IDENTIFIER: "an identifier",
        StatisticalType.BINARY: "a two-valued variable",
        StatisticalType.CATEGORICAL: "a categorical variable",
        StatisticalType.NUMERIC_DISCRETE: f"a discrete numeric variable ({profile.distinct_count} distinct values)",
        StatisticalType.NUMERIC_CONTINUOUS: "a numeric variable with many distinct values",
        StatisticalType.DATETIME: "a date/time",
        StatisticalType.UNKNOWN: "a variable with no usable values or constant",
    }[profile.statistical_type]
    return wording
