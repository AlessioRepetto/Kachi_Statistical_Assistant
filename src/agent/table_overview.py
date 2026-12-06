"""What the model is told about a result table too long to send whole.

The preview holds the first rows in table order; for the tables with one statistic per group the application adds,
computed on all the rows: the range of the statistic, the groups at zero, the rows with the highest values and, with
two group columns, the value of each level of each column (when its levels fit the preview)."""
from __future__ import annotations

import math
from typing import Any

from src.agent.counted_label import COUNT_NAME, SHARE_NAME

HIGHEST_ROWS = 10
NOTE = ("aggregate_tables_preview holds only the first rows_shown rows of each table, in table order: they are not "
        "the whole table. whole_table is computed on all rows_total rows: say what holds for all the groups only from "
        "whole_table and key_metrics. by_group_column gives each level of one group column over all its rows.")
# table -> (its statistic, the number of rows each statistic is computed on, its other computed columns)
STATISTIC = {"grouped_summary": ("mean", "count", ("median", "std", "min", "max")),
             "label_counts": (SHARE_NAME, "rows_with_value", ("rows", COUNT_NAME))}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _by_group_column(rows: list[dict], groups: list[str], statistic: str, weight: str, shown: int) -> dict:
    """The statistic of each level of each group column, weighted by the rows of every group that has the level."""
    tables = {}
    for column in groups:
        levels: dict[Any, list[float]] = {}
        for row in rows:
            if _number(row.get(weight)) and row[weight] > 0:
                total = levels.setdefault(row.get(column), [0.0, 0.0])
                total[0] += row[statistic] * row[weight]
                total[1] += row[weight]
        if 0 < len(levels) <= shown:
            tables[column] = [{column: level, weight: int(count), statistic: value / count}
                              for level, (value, count) in levels.items()]
    return tables


def overview(name: str, rows: list[dict], shown: int) -> dict:
    """What holds for the whole table `name`, of which the model sees only the first `shown` rows."""
    result: dict[str, Any] = {"rows_shown": shown, "rows_total": len(rows)}
    if name not in STATISTIC:
        return result
    statistic, weight, others = STATISTIC[name]
    valued = [row for row in rows if _number(row.get(statistic))]
    if not valued:
        return result
    values = [row[statistic] for row in valued]
    result |= {"statistic": statistic, "min": min(values), "max": max(values),
               "groups_at_zero": sum(value == 0 for value in values),
               "highest_rows": sorted(valued, key=lambda row: -row[statistic])[:HIGHEST_ROWS]}
    groups = [column for column in rows[0] if column not in (statistic, weight, *others)]
    by = _by_group_column(valued, groups, statistic, weight, shown) if len(groups) > 1 else {}
    if by:
        result["by_group_column"] = by
    return result
