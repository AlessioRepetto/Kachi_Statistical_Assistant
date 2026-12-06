"""Bounded dataset profile and user-declared variable facts for the conversational prompt.

Everything is computed locally with the existing profiling functions; no row, sample or free text of the user's
observations leaves the runtime. Category levels, minima/maxima and date ranges are included by user decision U6
(2026-10-08) and can be switched off with `include_levels` / `include_extremes`.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src.agent.variable_profile import StatisticalType, name_suggests_identifier, profile_dataset
from src.data.dates import derived_columns
from src.data.profiling import (
    detect_constant_columns, detect_duplicate_rows, detect_iqr_outliers, detect_quasi_constant_columns,
    infer_column_types,
)


MAX_COLUMNS = 60
MAX_LEVELS = 8
MAX_CHARS = 6000
FULL_STATISTICS_COLUMNS = 30
MAX_CATEGORY_DISTINCT = 30
MIN_LEVEL_COUNT = 5
MAX_LISTED_NAMES = 30
MAX_LEVEL_LABEL = 80
PERCENTILES = (5, 25, 50, 75, 95)
KEPT_WHEN_REDUCED = ("name", "statistical_type", "declared_by_user", "derived_from_date")
DERIVED_NOTE = ("Columns with derived_from_date were computed by the application from a date column (calendar part "
                "named in part): exact values of the dates, not observations of the process. The parts date, "
                "week_start (the Monday that starts the ISO week), month_start (the first day of the month) and "
                "hour_start (the start of the hour, with its date) are periods: two different days, weeks, months or "
                "hours never share a value, so they can group the rows or order a chart by period. The parts quarter, "
                "month, iso_week, day (day of the month), weekday, hour and minute are numbers that repeat in every "
                "year, month, week or day: they are not periods.")
NUMERIC_TYPES = frozenset({StatisticalType.BINARY, StatisticalType.NUMERIC_DISCRETE, StatisticalType.NUMERIC_CONTINUOUS})
LEVEL_TYPES = frozenset({StatisticalType.BINARY, StatisticalType.CATEGORICAL})

RECORD_FACTS = "record_facts"
FACT_KINDS = ("unit", "meaning", "time_order", "subgroup", "spec_limit", "target", "role")
MAX_NOTES = 50
MAX_FACTS_PER_CALL = 10
MAX_FACT_VALUE = 200
MAX_FACT_QUOTE = 300
USER_DECLARED = "USER_DECLARED"


def _round(value: Any) -> int | float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    rounded = float(f"{number:.4g}")
    return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _numeric_statistics(values: pd.Series, outliers: int | None, include_extremes: bool) -> dict[str, Any]:
    stats: dict[str, Any] = {"mean": _round(values.mean()),
                             "std": _round(values.std()) if len(values) > 1 else None,
                             "percentiles": {f"p{q}": _round(values.quantile(q / 100)) for q in PERCENTILES}}
    if outliers is not None:
        stats["iqr_outliers"] = outliers
    if include_extremes:
        stats["min"], stats["max"] = _round(values.min()), _round(values.max())
    return stats


def _level_value(value: Any) -> Any:
    # true/false stay booleans: a label must be written with the type of the column to match it
    return bool(value) if isinstance(value, (bool, np.bool_)) else str(value)[:MAX_LEVEL_LABEL]


def _levels(valid: pd.Series, max_levels: int) -> dict[str, Any]:
    counts = sorted(((_level_value(value), int(count)) for value, count in valid.value_counts().items()),
                    key=lambda item: (-item[1], str(item[0])))
    two_values = len(counts) <= 2
    shown = [item for item in counts[:max_levels] if two_values or item[1] >= MIN_LEVEL_COUNT]
    rest = counts[len(shown):]
    levels: dict[str, Any] = {"levels": [{"value": value, "count": count} for value, count in shown]}
    if rest:
        levels["other_levels"] = {"levels": len(rest), "count": sum(count for _, count in rest)}
    return levels


def _date_range(valid: pd.Series) -> list[str]:
    first, last = valid.min(), valid.max()
    if bool((valid == valid.dt.normalize()).all()):
        return [str(first.date()), str(last.date())]
    return [first.isoformat(timespec="seconds"), last.isoformat(timespec="seconds")]


def _column_entry(series: pd.Series, name: str, profile, overview: dict, outliers: dict[str, int], *,
                  max_levels: int, include_levels: bool, include_extremes: bool) -> dict[str, Any]:
    kind = profile.statistical_type if profile is not None else StatisticalType.UNKNOWN
    entry: dict[str, Any] = {"name": name, "statistical_type": kind.value}
    if kind == StatisticalType.IDENTIFIER:
        entry["distinct"] = profile.distinct_count
        return entry
    valid = series.dropna()
    numeric = _is_numeric(series)
    if numeric:
        valid = valid.astype(float)
        valid = valid[np.isfinite(valid)]
    entry.update(usable=int(len(valid)), missing_pct=_round(overview["missing_pct"]),
                 distinct=int(overview["unique_values"]))
    if valid.empty:
        return entry
    if numeric and valid.nunique() == 1:  # a constant column has no type to show its value by: limits, targets
        entry["constant_value"] = _round(valid.iloc[0])  # numbers only: the profile never shows text of the rows
    if numeric and kind in NUMERIC_TYPES:
        entry.update(_numeric_statistics(valid, outliers.get(name), include_extremes))
    elif (include_levels and not numeric and kind in LEVEL_TYPES and not name_suggests_identifier(name)
          and entry["distinct"] <= MAX_CATEGORY_DISTINCT):
        entry.update(_levels(valid, max_levels))
    elif kind == StatisticalType.DATETIME and include_extremes:
        entry["range"] = _date_range(valid)
    return entry


def dataset_profile(data: pd.DataFrame | None, *, max_columns: int = MAX_COLUMNS, max_levels: int = MAX_LEVELS,
                    include_levels: bool = True, include_extremes: bool = True) -> dict[str, Any]:
    """Unbounded profile of the selected dataset (see `fit_budget`); aggregates only, never rows."""
    if not isinstance(data, pd.DataFrame):
        return {"available": False, "row_count": 0, "column_count": 0, "columns": []}
    profile: dict[str, Any] = {"available": True, "row_count": int(len(data)), "column_count": int(len(data.columns))}
    if data.empty or data.columns.duplicated().any():
        return {**profile, "columns": [{"name": str(col)} for col in data.columns]}
    profiles = profile_dataset(data)
    types = {str(row["column"]): row for row in infer_column_types(data).to_dict(orient="records")}
    outliers = {str(row["column"]): int(row["outlier_count"]) for row in detect_iqr_outliers(data).to_dict(orient="records")}
    constant = [str(col) for col in detect_constant_columns(data)]
    quasi = [str(item["column"]) for item in detect_quasi_constant_columns(data) if str(item["column"]) not in constant]
    derived = derived_columns(data)
    columns = []
    for index, column in enumerate(data.columns):
        name, current = str(column), profiles.get(str(column))
        if index >= max_columns:
            entry = {"name": name, "statistical_type": current.statistical_type.value if current else None}
        else:
            entry = _column_entry(data[column], name, current, types[name], outliers, max_levels=max_levels,
                                  include_levels=include_levels, include_extremes=include_extremes)
        if name in derived:
            entry["derived_from_date"] = dict(derived[name])
        columns.append(entry)
    result = {**profile, "duplicate_rows": detect_duplicate_rows(data)["duplicate_rows"],
              "constant_columns": constant[:MAX_LISTED_NAMES], "quasi_constant_columns": quasi[:MAX_LISTED_NAMES],
              "columns": columns}
    if derived:
        result["derived_columns_note"] = DERIVED_NOTE
    return result


def with_declared(profile: dict[str, Any], notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Copy of the profile with accepted user facts under their column (or at dataset level without a column)."""
    result = copy.deepcopy(profile)
    by_name = {column["name"]: column for column in result["columns"]}
    for note in notes:
        fact = {"kind": note["kind"], "value": note["value"], "turn": note["turn"], "provenance": note["provenance"]}
        target = by_name.get(note["column"]) if note.get("column") else result
        if target is not None:
            target.setdefault("declared_by_user", []).append(fact)
    return result


def _size(profile: dict[str, Any]) -> int:
    return len(json.dumps(profile, ensure_ascii=False))


def _drop_percentiles(columns: list[dict]) -> None:
    for column in columns:
        column.pop("percentiles", None)


def _drop_levels(columns: list[dict]) -> None:
    """The values of a column with at most two values stay: they are the labels of its counts and shares."""
    for column in columns:
        if len(column.get("levels", ())) <= 2 and "other_levels" not in column:
            continue
        column.pop("levels", None)
        column.pop("other_levels", None)


def _reduce(columns: list[dict]) -> None:
    for column in columns:
        for key in [key for key in column if key not in KEPT_WHEN_REDUCED]:
            del column[key]


def fit_budget(profile: dict[str, Any], max_chars: int = MAX_CHARS) -> dict[str, Any]:
    """Deterministic reduction: percentiles, then levels (not those of a column with at most two values), then
    statistics beyond the first 30 columns, then all statistics. Names, types and declared facts always remain."""
    result = copy.deepcopy(profile)
    if _size(result) <= max_chars:
        return result
    result["truncated"] = True
    columns = result["columns"]
    steps = (lambda: _drop_percentiles(columns), lambda: _drop_levels(columns),
             lambda: _reduce(columns[FULL_STATISTICS_COLUMNS:]), lambda: _reduce(columns))
    for step in steps:
        step()
        if _size(result) <= max_chars:
            break
    return result


def prompt_profile(data: pd.DataFrame | None, *, max_columns: int = MAX_COLUMNS, max_levels: int = MAX_LEVELS,
                   max_chars: int = MAX_CHARS, include_levels: bool = True, include_extremes: bool = True,
                   notes: list[dict[str, Any]] | None = None) -> dict:
    """Bounded profile sent to the conversational model, with the accepted user facts."""
    profile = dataset_profile(data, max_columns=max_columns, max_levels=max_levels, include_levels=include_levels,
                              include_extremes=include_extremes)
    return fit_budget(with_declared(profile, notes or []), max_chars)


FACTS_GUIDANCE = """Records facts about the variables or the process that the user declares in their current message.
Use it when the user indicates: unit of measurement (unit), meaning of a column (meaning), time order
of the rows (time_order), subgroups or lots (subgroup), specification limits (spec_limit), target (target)
or role of a variable in the analysis, for example response or factor (role).
Each fact requires kind, value (the fact in brief) and quote, copied verbatim from the user's current
message; column only if the fact concerns an existing column of the dataset. Facts without an exact
quote, with a nonexistent column or inferred by you are discarded by the application.
Do not record hypotheses, results or proposals. It runs no analysis and does not replace the tool parameters: a
declared limit must still be passed to the analytical tool, which validates it. It can accompany analytical calls
in the same answer. The outcome (accepted and discarded facts) is returned by the application."""


def record_facts_tool() -> dict[str, Any]:
    """Native schema of the non-analytical `record_facts` tool.

    The tool lets the model hand over facts the user declared about units,
    meaning, time order, subgroups, specification limits, targets or roles.
    It performs no calculation and authorises nothing: Python accepts a fact
    only when its quote appears in the user's current message and its column,
    when given, exists. Returns only the function schema; nothing runs here.
    """
    fact = {"type": "object", "properties": {
        "kind": {"enum": list(FACT_KINDS)},
        "column": {"anyOf": [{"type": "string", "maxLength": 200}, {"type": "null"}],
                   "description": "Optional. Existing column the fact refers to."},
        "value": {"type": "string", "maxLength": MAX_FACT_VALUE, "description": "The fact in brief."},
        "quote": {"type": "string", "maxLength": MAX_FACT_QUOTE,
                  "description": "The user's words copied verbatim from the current message."}},
        "required": ["kind", "value", "quote"], "additionalProperties": False}
    return {"type": "function", "function": {"name": RECORD_FACTS, "description": FACTS_GUIDANCE,
            "parameters": {"type": "object", "properties": {
                "facts": {"type": "array", "items": fact, "minItems": 1, "maxItems": MAX_FACTS_PER_CALL}},
                "required": ["facts"], "additionalProperties": False}}}


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[’‘`´]", "'", text).casefold().split())


def _check_fact(item: Any, message: str, columns: set[str]) -> str | None:
    """Reason for refusing one proposed fact, or None when it is acceptable."""
    if not isinstance(item, dict) or set(item) - {"kind", "column", "value", "quote"}:
        return "invalid fact"
    if item.get("kind") not in FACT_KINDS:
        return "fact kind not allowed"
    value, quote, column = item.get("value"), item.get("quote"), item.get("column")
    if (not isinstance(value, str) or not value.strip() or len(value) > MAX_FACT_VALUE
            or not isinstance(quote, str) or len(quote) > MAX_FACT_QUOTE or not (column is None or isinstance(column, str))):
        return "invalid fact"
    if not _normalized(quote) or _normalized(quote) not in message:
        return "quote not present in the user's message"
    if column is not None and column not in columns:
        return "nonexistent column"
    return None


def record_facts(arguments: Any, prompt: str, columns: list[str], turn: int) -> tuple[list[dict], list[dict]]:
    """Validate the facts proposed by the model against the user's own message.

    The proposal is untrusted. A fact is accepted only if its kind is one of
    FACT_KINDS, its value is a short non-empty text, its quote appears in the
    current user message (case-insensitive, normalised spaces and apostrophes)
    and its column, when given, exists in the dataset. Accepted facts carry the
    USER_DECLARED provenance and the turn number; refused facts carry a reason
    for the trace only. Nothing is executed and no parameter is approved.
    """
    if not isinstance(arguments, dict) or set(arguments) != {"facts"} or not isinstance(arguments["facts"], list):
        return [], [{"kind": None, "column": None, "reason": "invalid call"}]
    message, known = _normalized(prompt), set(columns)
    accepted, rejected = [], []
    for index, item in enumerate(arguments["facts"]):
        reason = "too many facts in one call" if index >= MAX_FACTS_PER_CALL else _check_fact(item, message, known)
        if reason is not None:
            rejected.append({"kind": item.get("kind") if isinstance(item, dict) else None,
                             "column": item.get("column") if isinstance(item, dict) else None, "reason": reason})
            continue
        accepted.append({"kind": item["kind"], "column": item.get("column"), "value": item["value"].strip(),
                         "quote": item["quote"].strip(), "provenance": USER_DECLARED, "turn": turn})
    return accepted, rejected


def keep_notes(notes: list[dict[str, Any]], accepted: list[dict[str, Any]] = (), columns: list[str] | None = None) -> list[dict]:
    """Append accepted facts (an identical one moves to the end), drop facts whose column no longer exists, keep 50."""
    result = list(notes)
    for fact in accepted:
        same = (fact["kind"], fact["column"], fact["value"].casefold())
        result = [note for note in result if (note["kind"], note["column"], note["value"].casefold()) != same] + [fact]
    if columns is not None:
        existing = set(columns)
        result = [note for note in result if note["column"] is None or note["column"] in existing]
    return result[-MAX_NOTES:]
