from __future__ import annotations

from typing import Any

import pandas as pd


def outcome_counts(data: pd.DataFrame, outcome_col: str, success_value: Any,
                   group_col: str | None = None, group: Any = None) -> tuple[int, int]:
    """Deterministic counts of the Hypothesis Tests page: successes are rows equal to the chosen event value,
    observations are rows with a non-missing outcome (restricted to one group level when given)."""
    frame = data if group_col is None else data[data[group_col] == group]
    outcome = frame[outcome_col]
    return int((outcome == success_value).sum()), int(outcome.notna().sum())
