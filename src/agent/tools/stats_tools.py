from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent.tools.figure_reading import DISTRIBUTION_NULLS, distribution_reading, nulls, with_reading
from src.agent.tools.graphics_tools import nonlinear_reading
from src.agent.validation import numeric_values
from src.stats.hypothesis_tests import interpret_test_result, one_sample_ttest
from src.stats.normality import (
    interpret_normality_result,
    run_anderson_test,
    run_shapiro_test,
    summarize_distribution,
)
from src.stats.regression import calculate_correlation_matrix


def normality_shapiro_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Run a Shapiro-Wilk normality check for one validated numeric column.

    Use this tool only when the user asks about normality and provides a dataset
    containing the requested numeric column with at least three finite values.
    Required input is `column`; optional `alpha` defaults to 0.05. Missing,
    non-numeric, and infinite values are excluded transparently by the existing
    implementation. For more than 5000 values, only the first 5000 cleaned values
    are tested and the result includes that limitation.

    The output contains the deterministic statistic, p-value, distribution
    summary, warnings, and the existing bounded English interpretation. A failure
    to reject normality is not proof that the data are normally distributed.
    It adds what the panel figures draw: every bar of the histogram with normal
    curve (`histogram_bins`, the same bars as the figure) and the number of its
    peaks, the observed against normal quantiles of the Q-Q plot in standard
    deviations (`qq_quantiles`, 1/99% from 100 values, 5/95% from 20), the
    technical measures behind the reading (`shape_measures`) and a reading in
    plain visual words: where the points leave the line and by how much.
    """
    column = arguments["column"]
    alpha = arguments["alpha"]
    summary = summarize_distribution(data[column])
    test_result = run_shapiro_test(data[column], alpha=alpha)
    warnings = [test_result["warning"]] if test_result.get("warning") else []
    figures = distribution_reading(numeric_values(data, column).to_numpy(), test_result["p_value"] < alpha)
    metrics = {"n": summary["n"], **{k: v for k, v in test_result.items() if k != "warning"}, **figures["metrics"]}
    return AgentToolResult(
        capability_id="normality_shapiro",
        key_metrics=json_safe(metrics),
        tables_as_records={"distribution_summary": [json_safe(summary)], **figures["tables"]},
        warnings=warnings,
        null_reasons=nulls(metrics, DISTRIBUTION_NULLS),
        deterministic_interpretation=with_reading(interpret_normality_result(test_result, summary), figures["sentences"]),
        artifacts={"series": data[column].copy(), "column": column, "bins": figures["bins"]},
    )


def one_sample_ttest_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare the mean of one validated numeric column with a finite target value.

    Use this tool only for a one-sample mean test after the user-provided dataset
    passes validation. Required inputs are `column` and numeric `target`; optional
    inputs are `alpha` and `alternative` (`two-sided`, `greater`, or `less`). The
    requested column must contain at least two finite numeric observations. This
    tool is not a paired test, two-group test, equivalence test, or proof of
    practical importance, and it does not impute or modify observations.

    It calls the existing deterministic `one_sample_ttest` implementation and
    returns serializable sample statistics, test statistic, p-value, confidence
    interval, Cohen's d, decision, and deterministic interpretation.
    """
    result = one_sample_ttest(
        data[arguments["column"]],
        target=arguments["target"],
        alpha=arguments["alpha"],
        alternative=arguments["alternative"],
    )
    return AgentToolResult(
        capability_id="one_sample_ttest",
        key_metrics=json_safe(result),
        deterministic_interpretation=interpret_test_result(result),
    )


def correlation_matrix_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Calculate a correlation matrix and pairwise p-values for selected columns.

    Use this tool only after validation confirms at least two distinct, nonconstant
    numeric columns and at least three complete finite rows in the user dataset.
    Required input is `columns`; optional `method` is `pearson`, `spearman`, or
    `kendall`. Rows incomplete across any selected column are excluded as in the
    existing deterministic implementation. Do not use this result to claim
    causality or to substitute for a regression or experimental design.

    The output contains serializable correlation and p-value tables together with
    the complete-row count and selected method, plus `nonlinear_pairs`: up to 10
    pairs whose values seem to depend on each other although the correlation is
    weak (from 20 complete rows; a scatter plot shows them), with the technical
    measure behind them in `shape_measures`.
    """
    columns = arguments["columns"]
    method = arguments["method"]
    result = calculate_correlation_matrix(data, columns, method=method)
    correlation = result["correlation"].rename_axis("variable").reset_index()
    p_values = result["p_values"].rename_axis("variable").reset_index()
    nonlinear = nonlinear_reading(data, columns, result["correlation"])
    interpretation = " ".join([
        f"Correlation matrix ({method}) calculated on {result['n']} complete rows.", *nonlinear["sentences"],
        "Correlation describes associations and does not demonstrate causality."])
    return AgentToolResult(
        capability_id="correlation_matrix",
        key_metrics={"n": result["n"], "method": method, "columns": columns},
        tables_as_records={
            "correlation": frame_records(correlation),
            "p_values": frame_records(p_values),
            **nonlinear["tables"],
        },
        deterministic_interpretation=interpretation,
        artifacts={"data": data[columns].copy(), "columns": list(columns)},
    )


def normality_anderson_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Run an Anderson-Darling normality check for one validated numeric column.

    Use this tool only when the user asks for Anderson-Darling (or an additional
    normality check) and names a numeric column with at least eight finite values
    that are not all equal. Required input is `column`; the test has no continuous
    significance parameter and no p-value: the existing implementation compares the
    statistic with discrete critical values at fixed significance levels.

    The output contains the statistic, one record per critical level (with the
    reject/do-not-reject flag), the distribution summary and a deterministic
    interpretation. Not rejecting normality is not proof of normality, and the
    result does not replace a graphical inspection. Like the Shapiro-Wilk tool it
    adds `histogram_bins`, the number of peaks, `qq_quantiles`, `shape_measures`
    and a reading of the panel figures in plain visual words (the reading refers
    to the decision at the 5% level).
    """
    column = arguments["column"]
    summary = summarize_distribution(data[column])
    levels = run_anderson_test(data[column])
    statistic = float(levels["statistic"].iloc[0])
    rejected = [f"{float(level):g}%" for level in levels.loc[levels["reject_normality"], "significance_level_pct"]]
    kept = [f"{float(level):g}%" for level in levels.loc[~levels["reject_normality"], "significance_level_pct"]]
    parts = [f"Anderson-Darling on '{column}' (n = {summary['n']}): statistic = {statistic:.4g}."]
    parts.append("Normality is rejected at the significance levels " + ", ".join(rejected) + "." if rejected
                 else "Normality is not rejected at any of the tabulated critical levels.")
    if rejected and kept:
        parts.append("It is not rejected at the levels " + ", ".join(kept) + ".")
    parts.append("The test uses discrete critical values and produces no p-value; not rejecting normality does not prove it.")
    at_five = bool(levels.loc[levels["significance_level_pct"] == 5.0, "reject_normality"].any())
    figures = distribution_reading(numeric_values(data, column).to_numpy(), at_five)
    metrics = {"n": summary["n"], "statistic": statistic, "levels_rejected": len(rejected),
               "levels_tested": int(len(levels)), **figures["metrics"]}
    return AgentToolResult(
        capability_id="normality_anderson",
        key_metrics=json_safe(metrics),
        tables_as_records={"anderson_levels": frame_records(levels),
                           "distribution_summary": [json_safe(summary)], **figures["tables"]},
        null_reasons=nulls(metrics, DISTRIBUTION_NULLS),
        deterministic_interpretation=with_reading(" ".join(parts), figures["sentences"]),
        artifacts={"series": data[column].copy(), "column": column, "bins": figures["bins"]},
    )
