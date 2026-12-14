"""The tools that need exactly the columns named in the message (LANGUAGE_INDEPENDENCE_PLAN.md, decision «“Non
disponibile” detto dopo aver consultato lo strumento sbagliato», adopted 2026-10-28 after a live measurement).

When the message names at least two dataset columns, the tools that can use all of them and need all of them, with the
right type (a numeric parameter only a numeric column), are read from the parameters of the registry; if they are at
most `LIMIT`, `conversation_tools.select_tools` shows them right after the waiting proposals and the tools of the
current results, before the ranking by words. No word of any language decides it: only the column names, their types
and the parameters of the tools. Visibility only: every call is validated as usual.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.capability_registry import CAPABILITIES, get_capability
from src.agent.checks_models import MAX_LEVELS
from src.agent.word_edges import named
from src.stats.hypothesis_tests import chi_square_category
from src.stats.logistic import binary_levels

LIMIT = 6
MIN_NAMED = 2
TYPED_ANALYSES = frozenset({"chi_square_test_dataset", "logistic_regression", "logistic_regression_selection"})
# A tool that reads the same columns in the same roles as another, with a choice added: one analysis for `LIMIT`
SAME_ANALYSIS = {"multiple_regression_selection": "multiple_linear_regression",
                 "logistic_regression_selection": "logistic_regression"}


def column_types(frame: Any) -> dict[str, str]:
    """«numeric» or «other» for every column of the dataset (nothing without a dataset)."""
    if not isinstance(frame, pd.DataFrame):
        return {}
    return {str(c): ("numeric" if pd.api.types.is_numeric_dtype(frame[c]) else "other") for c in frame.columns}


def named_columns(message: str, types: dict[str, str]) -> list[str]:
    """Columns named in the message; a name inside a longer named name is not counted twice."""
    text = message.casefold()
    found = [c for c in types if len(c) >= 2 and named(text, c.casefold())]
    return [c for c in found if not any(c != o and c.casefold() in o.casefold() for o in found)]


def needs_exactly(cap, columns: list[str], types: dict[str, str]) -> bool:
    """The tool can use every named column and needs all of them: its required single column parameters, plus a list
    when it has one, take exactly the named columns (numeric parameters only numeric columns)."""
    params = [p for p in cap.parameters if "column" in p.kind]
    if not params:
        return False
    numeric = [c for c in columns if types[c] == "numeric"]
    req_num = [p for p in params if p.kind == "numeric_column" and p.required]
    req_any = [p for p in params if p.kind == "column" and p.required]
    lists = [p for p in params if p.kind == "column_list"]
    if len(numeric) < len(req_num):
        return False
    rest = len(columns) - len(req_num)
    if lists:
        to_list = rest - len(req_any)
        list_numeric = lists[0].column_type == "numeric"
        return to_list >= max(1, lists[0].min_items or 1) and not (list_numeric and len(numeric) - len(req_num) < to_list)
    return rest == len(req_any)


def exact_fits(message: str, types: dict[str, str], capabilities=CAPABILITIES) -> list[str]:
    """The tools that need exactly the columns named in the message, when they are at most `LIMIT`; otherwise none."""
    columns = named_columns(message, types)
    if len(columns) < MIN_NAMED:
        return []
    fits = [cap.id for cap in capabilities if needs_exactly(cap, columns, types)]
    counted = [f for f in fits if SAME_ANALYSIS.get(f) not in fits]
    return fits if len(counted) <= LIMIT else []


def _is_chi_axis(series: pd.Series) -> bool:
    return chi_square_category(series) and 2 <= series.nunique() <= MAX_LEVELS


def eligible_typed_analyses(data: Any) -> set[str]:
    """Signatures with suitable kinds of inputs somewhere in the loaded data."""
    if not isinstance(data, pd.DataFrame):
        return set()
    eligible = set()
    axes = 0
    for _, series in data.items():
        if _is_chi_axis(series):
            axes += 1
            if axes == 2:
                eligible.add("chi_square_test_dataset")
                break
    if len(data.columns) >= 2 and any(binary_levels(s) for _, s in data.items()):
        eligible.add("logistic_regression")
        if len(data.columns) >= 3:
            eligible.add("logistic_regression_selection")
    return eligible


def typed_fits(message: str, types: dict[str, str], data: Any) -> list[str]:
    """Offer the categorical and binary signatures when the named inputs could fill their roles.

    A pair of categories can define a contingency table. A binary column may be
    the response with the other named columns as predictors. Its role and event
    are decisions for the model and the user, respectively.
    """
    if not isinstance(data, pd.DataFrame):
        return []
    columns = named_columns(message, types)
    if len(columns) < MIN_NAMED:
        return []
    series = [s for col, s in data.items() if str(col) in columns]
    fits = []
    if len(series) == 2 and all(_is_chi_axis(s) for s in series):
        fits.append("chi_square_test_dataset")
    if any(binary_levels(s) for s in series):
        for name in ("logistic_regression", "logistic_regression_selection"):
            predictors = next(p for p in get_capability(name).parameters if p.name == "x_cols")
            if predictors.min_items <= len(columns) - 1 <= predictors.max_items:
                fits.append(name)
    return fits
