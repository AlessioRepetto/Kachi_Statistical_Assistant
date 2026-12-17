"""Registered logistic tools shared with the manual regression page."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.schemas import AgentToolResult, Issue
from src.agent.tools.manual_execution import run_registered
from src.agent.tools.selection_tools import as_groups
from src.utils.compared_numbers import apart
from src.stats.logistic import (MODEL_COLUMN_LIMIT, VIF_LIMIT, LogisticFitError, complete_logistic_rows,
                                numeric_predictor, run_logistic_regression)


LOGISTIC = "logistic_regression"
LOGISTIC_SELECTION = "logistic_regression_selection"
MODEL_METRICS = ("n", "events", "non_events", "rows_excluded", "llr_statistic", "llr_dof", "llr_p_value",
                 "mcfadden_r2", "converged")
MODEL_TABLE_COLUMNS = {
    "coefficients": ("term", "coefficient", "std_error", "z", "p_value", "odds_ratio", "ci_low", "ci_high"),
    "columns": ("column", "lr_statistic", "dof", "p_value", "mcfadden_r2_added"),
    "encoding": ("variable", "reference_level", "encoded_columns"),
    "vif": ("variable", "vif"),
    "event_shares": ("group", "n", "observed_share", "predicted_share"),
}
SELECTION_TABLE_COLUMNS = {
    "candidates": ("column", "read_as", "terms", "reading", "not_separable_from", "blocked_by_vif",
                   "p_value_alone", "p_value_in_model", "p_value_if_added", "tested_with", "n_tested",
                   "p_value_alone_same_rows", "n_alone", "mcfadden_r2_added", "reason"),
    "steps": ("step", "column", "p_value", "columns_in_model", "n", "mcfadden_r2", "mcfadden_r2_added", "max_vif"),
    "not_tested": ("step", "column", "reason"),
}
NO_FINAL = "No candidate met the entry criterion; the selection did not fit a final model."


def _names(columns) -> str:
    return ", ".join(f"`{column}`" for column in columns)


def logistic_regression_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Fit a binary logistic model for an explicitly chosen event and a specified set of predictors.

    Use a binary response y_col, its exact typed success_value, and 1 to 10 numeric or categorical
    x_cols. The model uses complete cases, reference coding for categories, and main effects.
    Separation, unstable estimates and collinear models with VIF of at least 5 are refused.
    Results include likelihood-ratio tests, odds ratios and confidence intervals, and event shares.
    Odds ratios express conditional odds and the results describe associations.
    """
    y, names, event, alpha = (arguments[key] for key in ("y_col", "x_cols", "success_value", "alpha"))
    output = run_logistic_regression(data, y, names, event, alpha)
    metrics = {**output["metrics"], "y_col": y, "success_value": event, "x_cols": names, "alpha": alpha}
    tables = {name: output[name] for name in MODEL_TABLE_COLUMNS}
    reading = [f"For event {event!r} in `{y}`, the model used {metrics['n']} rows ({metrics['events']} events, "
               f"{metrics['non_events']} non-events, {metrics['rows_excluded']} rows excluded). "
               f"The likelihood-ratio test gives p = {metrics['llr_p_value']:.6g}; "
               f"McFadden pseudo R² = {metrics['mcfadden_r2']:.6g}."]
    for row in tables["columns"]:
        verdict = "evidence of an association" if row["p_value"] < alpha else "insufficient evidence of an association"
        reading.append(f"`{row['column']}`: {verdict} conditional on the other predictors "
                       f"(likelihood-ratio p = {row['p_value']:.6g}).")
    coefficients = {row["term"]: row for row in tables["coefficients"]}
    level = f"{100 * (1 - alpha):.6g}% "  # the level the intervals were computed at (`fit_logistic`, z at alpha / 2)
    encodings = {row["variable"]: row for row in tables["encoding"]}
    for column in names:
        encoding = encodings.get(column)
        if encoding:
            contrasts = [(term, f"{term[len(column) + 1:]!r} versus {encoding['reference_level']!r} in `{column}`")
                         for term in encoding["encoded_columns"]]
        else:
            contrasts = [(column, f"a 1-unit increase in `{column}`")]
        for term, contrast in contrasts:
            row = coefficients[term]
            reading.append(f"For {contrast}, the fitted event odds are multiplied by {row['odds_ratio']:.6g} "
                           f"({level}confidence interval {row['ci_low']:.6g} to {row['ci_high']:.6g}), holding other "
                           "predictors fixed.")
    reading.append("Event odds are the event probability divided by the non-event probability. "
                   "The estimates describe associations and do not establish a cause.")
    warnings = ([f"{metrics['rows_excluded']} rows with missing or infinite values were excluded."]
                if metrics["rows_excluded"] else [])
    return AgentToolResult(
        capability_id=LOGISTIC, key_metrics=metrics, tables_as_records=tables,
        deterministic_interpretation=" ".join(reading), warnings=warnings,
        artifacts={"event_shares": tables["event_shares"], "x_col": names[0], "y_col": y, "success_value": event},
    )


def selection_frame(data: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    if not groups:
        return data
    work = data.copy()
    work[groups] = work[groups].replace([np.inf, -np.inf], np.nan)
    return as_groups(work, groups)[0]


def _fit_candidate(data: pd.DataFrame, arguments: dict[str, Any], names: list[str], column: str):
    asked = {key: arguments[key] for key in ("y_col", "success_value", "alpha")}
    return run_registered(LOGISTIC, data, {**asked, "x_cols": [*names, column]})


def _why(issues: list[Issue]) -> str:
    return " ".join(issue.message for issue in issues)


def _column_test(fit: AgentToolResult, column: str) -> dict:
    return next(row for row in fit.tables_as_records["columns"] if row["column"] == column)


def selection_refusal(data: pd.DataFrame, arguments: dict[str, Any]) -> str | None:
    work = selection_frame(data, arguments.get("group_cols") or [])
    rejected = []
    for column in arguments["x_cols"]:
        fit, issues = _fit_candidate(work, arguments, [], column)
        if fit is not None:
            return None
        rejected.append(f"`{column}`: {_why(issues)}")
    return "No candidate can be estimated alone. " + " ".join(rejected)


def _candidate_row(column: str, data: pd.DataFrame, arguments: dict, selected: list[str], alone, final,
                   last_fit, last_issues, limit_reached: bool, threshold: float) -> dict:
    fit, _ = alone
    alone_test = _column_test(fit, column) if fit is not None else {}
    tested = final or last_fit
    test = _column_test(tested, column) if tested is not None else {}
    vif_terms = [term for issue in last_issues for term in issue.details.get("blocked_by_vif", [])]
    overlaps = list(dict.fromkeys(name for issue in last_issues
                                  for name in issue.details.get("columns", []) if name != column))
    others = [name for name in selected if name != column]
    reason, same, made = "", None, False
    if limit_reached and final is None:
        reading = "not tested"
        reason = f"The model limit of {MODEL_COLUMN_LIMIT} columns was reached before this candidate could be tested again."
        test = {}
    elif tested is not None:
        made = True
        if others and fit is not None:  # alone, on the rows of the test with the others
            same = alone_test.get("p_value")
            if tested.key_metrics["n"] != fit.key_metrics["n"]:
                same_rows = complete_logistic_rows(data, [arguments["y_col"], *others, column])
                refit, _ = _fit_candidate(same_rows, arguments, [], column)
                same = _column_test(refit, column)["p_value"] if refit is not None else None
        entered = "It entered earlier in the selection. " if final is not None else ""
        if test["p_value"] < threshold:
            reading = "holds"
        elif same is not None and same < threshold:
            where = "in the final model with" if final is not None else "added to"
            reading = "no additional evidence"
            reason = (f"{entered}It passes alone on the same rows; {where} {_names(others)} it does not pass the entry "
                      "threshold.")
        else:
            reading = "does not hold"
            reason = entered.strip()
    elif vif_terms and (overlaps or (fit is not None and others)):
        reading, reason = "not separable", _why(last_issues)
        overlaps = overlaps or others
    else:
        reading, reason = "not estimable", _why(last_issues)
    return {"column": column, "read_as": "numeric" if numeric_predictor(data[column]) else "groups",
            "terms": test.get("dof", alone_test.get("dof")), "reading": reading,
            "not_separable_from": overlaps if reading == "not separable" else [],
            "blocked_by_vif": bool(vif_terms) and not limit_reached and final is None,
            "p_value_alone": alone_test.get("p_value"),
            "p_value_in_model": test.get("p_value") if final is not None else None,
            "p_value_if_added": test.get("p_value") if made and final is None and others else None,
            "tested_with": others if made else [], "n_tested": tested.key_metrics["n"] if made else None,
            "p_value_alone_same_rows": same,
            "n_alone": fit.key_metrics["n"] if fit is not None else None,
            "mcfadden_r2_added": test.get("mcfadden_r2_added"), "reason": reason}


def _candidate_numbers(row: dict, threshold: float) -> tuple[str, str]:
    """The p-values of one candidate, each named with the rows it was computed on, written so that none reads the same
    as the threshold, and the threshold with the digits they needed. When the test with the other columns used fewer
    rows than the test alone, the test alone on those same rows is given (or said to be missing), so that the two
    tests are never compared on different rows."""
    shown, limit = {}, f"{threshold:.6g}"
    for key in ("p_value_alone", "p_value_alone_same_rows", "p_value_in_model", "p_value_if_added"):
        if row.get(key) is not None:
            shown[key], its_limit = apart(row[key], threshold, 6)
            limit = max(limit, its_limit, key=len)
    n_alone, n_tested, others = row.get("n_alone"), row.get("n_tested"), _names(row.get("tested_with") or [])
    text = ""
    if "p_value_alone" in shown:
        text += f" (p alone = {shown['p_value_alone']}" + (f" on its {n_alone} rows)" if n_alone else ")")
    if others and n_tested and n_alone and n_tested != n_alone:
        text += (f" (p alone on the {n_tested} rows of the test with {others} = {shown['p_value_alone_same_rows']})"
                 if "p_value_alone_same_rows" in shown else
                 f" (p alone on the {n_tested} rows of the test with {others}: not available, so the test alone and "
                 "the test with the other columns are on different rows)")
    rows = f" on {n_tested} rows" if n_tested else ""
    if "p_value_in_model" in shown:
        text += (f" (p in model = {shown['p_value_in_model']}{rows}, "
                 f"McFadden pseudo R² added = {row['mcfadden_r2_added']:.6g})")
    if "p_value_if_added" in shown:
        text += (f" (p when added to {others} = {shown['p_value_if_added']}{rows}, "
                 f"McFadden pseudo R² added = {row['mcfadden_r2_added']:.6g})")
    return text, limit


def logistic_regression_selection_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Select predictors for an explicitly chosen event in a binary response.

    Supply y_col, its exact typed success_value, and 2 to 30 numeric or categorical x_cols. Optional
    group_cols tells the model which numeric predictors to read as categories. Each forward step
    admits the lowest likelihood-ratio p-value below alpha divided by the number of candidates,
    with every model VIF below 5 and at most 10 selected columns. Both fits in each comparison
    use the same rows. The result gives a verdict for every candidate (holds, no additional evidence
    beyond the other columns, does not hold, not separable only when excluded by the VIF, not
    estimable, not tested), its p-value alone, in the final model or of adding it to the columns
    named, the steps and the final coefficients and odds ratios if a column entered. Selection
    describes associations.
    """
    y, names, event, alpha = (arguments[key] for key in ("y_col", "x_cols", "success_value", "alpha"))
    groups = arguments.get("group_cols") or []
    work = selection_frame(data, groups)
    threshold = alpha / len(names)
    tested = {column: _fit_candidate(work, arguments, [], column) for column in names}
    alone = tested.copy()
    if not any(fit is not None for fit, _ in alone.values()):
        raise LogisticFitError("No candidate can be estimated alone. " +
                               " ".join(f"`{column}`: {_why(issues)}" for column, (_, issues) in alone.items()))

    selected, steps, not_tested = [], [], []
    remaining = list(names)
    final = None
    while remaining and len(selected) < MODEL_COLUMN_LIMIT:
        step = len(selected) + 1
        if selected:
            tested = {column: _fit_candidate(work, arguments, selected, column) for column in remaining}
        not_tested.extend({"step": step, "column": column, "reason": _why(issues)}
                          for column, (fit, issues) in tested.items() if fit is None)
        admissible = [(column, fit, _column_test(fit, column)) for column, (fit, _) in tested.items()
                      if fit is not None]
        if not admissible:
            break
        column, fit, test = min(admissible, key=lambda match: match[2]["p_value"])
        if test["p_value"] >= threshold:
            break
        final = fit
        selected.append(column)
        remaining.remove(column)
        steps.append({"step": step, "column": column, "p_value": test["p_value"], "columns_in_model": selected.copy(),
                      "n": final.key_metrics["n"], "mcfadden_r2": final.key_metrics["mcfadden_r2"],
                      "mcfadden_r2_added": test["mcfadden_r2_added"],
                      "max_vif": max(row["vif"] for row in final.tables_as_records["vif"])})

    limit_reached = len(selected) == MODEL_COLUMN_LIMIT and bool(remaining)
    candidates = [_candidate_row(column, work, arguments, selected, alone[column], final if column in selected else None,
                                 *tested.get(column, alone[column]), limit_reached, threshold) for column in names]
    metrics = {"y_col": y, "success_value": event, "x_cols": names, "group_cols": groups, "alpha": alpha,
               "method": "forward", "test": "likelihood ratio", "threshold": threshold, "vif_limit": VIF_LIMIT,
               "n_candidates": len(names), "selected_columns": selected, "n_selected": len(selected),
               "column_limit": MODEL_COLUMN_LIMIT, "column_limit_reached": limit_reached, "rows_in_table": len(data),
               **{name: final.key_metrics[name] if final is not None else None for name in MODEL_METRICS}}
    tables = {"candidates": candidates, "steps": steps, "not_tested": not_tested,
              **{name: final.tables_as_records[name] if final is not None else [] for name in MODEL_TABLE_COLUMNS}}
    numbers = [_candidate_numbers(row, threshold) for row in candidates]
    limit = max([f"{threshold:.6g}", *(value[1] for value in numbers)], key=len)
    reading = [f"Forward selection for event {event!r} in `{y}` among {len(names)} candidate columns. "
               f"The entry threshold is {limit} (alpha divided by the number of candidates). "
               f"Each likelihood-ratio comparison uses the same rows and every VIF must stay below {VIF_LIMIT}."]
    reading.append(f"Order of entry: {_names(selected)}." if selected else NO_FINAL)
    for row, (text_numbers, _) in zip(candidates, numbers):
        text = f"`{row['column']}`: {row['reading']}"
        if row["not_separable_from"]:
            text += " from " + _names(row["not_separable_from"])
        reading.append(text + text_numbers + "." + (" " + row["reason"] if row["reason"] else ""))
    if limit_reached:
        reading.append(f"Selection stopped at the model limit of {MODEL_COLUMN_LIMIT} columns.")
    if final is not None:
        reading.append(final.deterministic_interpretation)
    reading.append("Columns left out may still be associated with the outcome. Selection does not establish a cause.")
    return AgentToolResult(
        capability_id=LOGISTIC_SELECTION, key_metrics=metrics, tables_as_records=tables,
        deterministic_interpretation=" ".join(reading), warnings=final.warnings if final is not None else [],
        null_reasons={key: NO_FINAL for key in MODEL_METRICS} if final is None else {},
        artifacts=final.artifacts if final is not None else {},
    )
