from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent.tools.figure_reading import fmea_reading, with_reading
from src.quality.cause_effect_matrix import calculate_weighted_scores, interpret_cause_effect_scores
from src.quality.fmea import calculate_rpn, interpret_fmea


FMEA_SUMMARY_COLUMNS = ["rank", "process_step", "failure_mode", "severity", "occurrence", "detection", "rpn",
                        "criticality_class"]
RPN_NOTE = (" Implemented RPN thresholds: Low up to 99, Medium from 100 to 249, High from 250; the ratings are "
            "user judgments and the simplified FMEA does not replace a validated procedure.")


def cause_effect_matrix_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Rank process inputs with a Cause & Effect matrix built from a structured table.

    Use this tool only with a user-supplied C&E table (selected by `table_ref`, or the only
    one available): one row per process input in the column `input_variable`, one column per
    CTQ, relationship scores strictly in {0, 1, 3, 9} with no missing cell, and one weight from
    1 to 10 per CTQ stored with the table. Nothing is inferred or completed: a missing score is
    never treated as zero. This tool does not read the analytical dataset.

    It calls the existing deterministic `calculate_weighted_scores` on a copy of the table and
    returns the weighted score, percentage and rank of each input plus the existing
    interpretation. Scores and weights are the user's judgements.
    """
    weights = arguments["_table_meta"]["ctq_weights"]
    scores = calculate_weighted_scores(data, weights)
    top = scores.iloc[0]
    metrics = {"n_inputs": int(len(scores)), "n_ctqs": int(len(weights)),
               "max_possible_score": float(scores["max_possible_score"].iloc[0]),
               "top_input": str(top["input_variable"]), "top_score": float(top["weighted_score"])}
    return AgentToolResult(
        capability_id="cause_effect_matrix",
        key_metrics=json_safe(metrics),
        tables_as_records={"weighted_scores": frame_records(scores)},
        deterministic_interpretation=interpret_cause_effect_scores(scores)
        + " Scores and weights are judgments provided by the user.",
        artifacts={"matrix": data.copy(), "scores": scores, "weights": dict(weights)},
    )


def fmea_rpn_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Rank failure modes by RPN (severity x occurrence x detection) from a structured FMEA table.

    Use this tool only with a user-supplied FMEA table (selected by `table_ref`, or the only one
    available) that has the columns failure_mode, severity, occurrence and detection, a described
    failure mode on every row and complete integer ratings from 1 to 10. Ratings, descriptions,
    causes and actions are the user's; nothing is inferred and a blank template is not an analysis.
    This tool does not read the analytical dataset.

    It calls the existing deterministic `calculate_rpn` and `interpret_fmea` on a copy of the
    table and returns the ranking (rank, step, failure mode, ratings, RPN, class). The free-text
    columns stay in the local artifact; the thresholds are the implemented ones and a very high
    severity may require action even when the RPN is not the highest. It adds the number of failure
    modes with severity 9 or 10 (`high_severity_count`) and a reading that names those whose RPN is
    not in the High class.
    """
    ranked = calculate_rpn(data)
    classes = ranked["criticality_class"]
    figure = fmea_reading(ranked)
    metrics = {"n_failure_modes": int(len(ranked)), "max_rpn": int(ranked["rpn"].max()),
               "high_count": int((classes == "High").sum()), "medium_count": int((classes == "Medium").sum()),
               "low_count": int((classes == "Low").sum()), **figure["metrics"]}
    columns = [column for column in FMEA_SUMMARY_COLUMNS if column in ranked.columns]
    return AgentToolResult(
        capability_id="fmea_rpn",
        key_metrics=json_safe(metrics),
        tables_as_records={"fmea_ranking": frame_records(ranked[columns])},
        deterministic_interpretation=with_reading(interpret_fmea(ranked) + RPN_NOTE, figure["sentences"]),
        artifacts={"ranked": ranked},
    )
