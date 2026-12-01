from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.quality.pareto import create_pareto_table, interpret_pareto


def pareto_analysis_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Build a Pareto ranking from categories in a validated user-provided dataset.

    Use this tool when each row is an event or when a non-negative count column
    supplies pre-aggregated weights. Required input is `category_col`; optional
    `count_col` is null for row counts or names the numeric weight column. The
    category must contain usable values, count values must be non-negative, and
    the valid total must be positive. The tool does not infer root causes, repair
    invalid counts, or establish causal priorities.

    With `label_col` and `counted_label` it runs, through `src/agent/counted_label.py`, on the rows of that
    column whose value is the label the user named (the rows with the label for each category); the result also
    gives the label, its rows and the table `label_counts`.

    It calls the existing deterministic `create_pareto_table` function and returns
    serializable ranks, counts, percentages, cumulative percentages, vital-few
    flags, and the existing bounded interpretation.
    """
    table = create_pareto_table(
        data,
        category_col=arguments["category_col"],
        count_col=arguments.get("count_col"),
    )
    vital = table[table["is_vital_few"]]
    return AgentToolResult(
        capability_id="pareto_analysis",
        key_metrics=json_safe(
            {
                "category_count": len(table),
                "total_count": table["count"].sum(),
                "vital_few_count": len(vital),
            }
        ),
        tables_as_records={"pareto": frame_records(table)},
        deterministic_interpretation=interpret_pareto(table),
        artifacts={"table": table},
    )
