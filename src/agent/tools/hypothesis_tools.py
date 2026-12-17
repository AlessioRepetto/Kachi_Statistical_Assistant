from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.counts import outcome_counts
from src.agent.schemas import AgentToolResult
from src.agent.tools.common import json_safe
from src.agent.tools.figure_reading import GROUP_NULLS, group_box_reading, nulls, paired_figure_reading, with_reading
from src.agent.validation import numeric_values
from src.utils.compared_numbers import apart
from src.stats.hypothesis_tests import (
    chi_square_test,
    interpret_test_result,
    mann_whitney_test,
    one_proportion_test,
    paired_ttest,
    two_proportion_test,
    two_sample_ttest,
    wilcoxon_test,
)


def chi_square_test_dataset_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Test independence between 2 categorical columns of the current dataset using Pearson's chi-square test.

    Supply distinct row and column variables with 2 to 30 levels each and independent rows. The test
    uses complete cases without Yates correction, including for 2 by 2 tables. Sparse expected counts
    can make the approximation unreliable. It returns counts, adjusted residuals, column shares and
    Cramér's V for an association, and does not compare the variance of a numeric outcome.
    """
    row, col, alpha = arguments["row_col"], arguments["col_col"], arguments["alpha"]
    output = chi_square_test(data, row, col, alpha)
    metrics, tables = output["metrics"], output["tables"]
    sparse = (f"The chi-square approximation may be unreliable: minimum expected count {metrics['min_expected']:.4g}; "
              f"{metrics['share_cells_expected_below_5']:.2%} of expected counts are below 5.")
    p_shown, level = apart(metrics["p_value"], alpha, 6)  # never two values that read the same, opposite decisions
    reading = (f"Pearson's chi-square test of independence for `{row}` and `{col}` used {metrics['n']} rows "
               f"({metrics['rows_excluded_missing']} excluded), without Yates correction. "
               f"χ²({metrics['dof']}) = {metrics['chi2']:.6g}, p = {p_shown}, "
               f"Cramér's V = {metrics['cramers_v']:.6g}. {metrics['decision']} at alpha {level}. "
               "The result concerns association and does not establish a cause.")
    if output["sparse"]:
        reading += " " + sparse
    largest = sorted(tables["residuals"], key=lambda cell: -abs(cell["adjusted_residual"]))[:3]
    counts = {(cell["row_level"], cell["col_level"]): cell["count"] for cell in tables["observed"]}
    cells = []
    for cell in largest:
        row_level, col_level = cell["row_level"], cell["col_level"]
        count = counts[row_level, col_level]
        in_row = sum(value for key, value in counts.items() if key[0] == row_level)
        in_col = sum(value for key, value in counts.items() if key[1] == col_level)
        cells.append(f"`{row}` = {row_level!r} with `{col}` = {col_level!r} (adjusted residual "
                     f"{cell['adjusted_residual']:+.4g}): {count} rows, that is {count / in_row:.2%} of the {in_row} "
                     f"rows with `{row}` = {row_level!r} and {count / in_col:.2%} of the {in_col} rows with "
                     f"`{col}` = {col_level!r}")
    reading += " Largest adjusted residuals, each with its two shares and their bases: " + "; ".join(cells) + "."
    return AgentToolResult(
        capability_id="chi_square_test_dataset", key_metrics=metrics, tables_as_records=tables,
        deterministic_interpretation=reading, warnings=[sparse] if output["sparse"] else [],
        artifacts={"column_shares": tables["column_shares"], "row_col": row, "col_col": col},
    )


def _group_plot_frame(data: pd.DataFrame, arguments: dict[str, Any]) -> pd.DataFrame:
    value_col, group_col = arguments["value_col"], arguments["group_col"]
    selected = data[group_col].isin([arguments["group_a"], arguments["group_b"]])
    return data.loc[selected, [value_col, group_col]].copy()


def _pairs_frame(data: pd.DataFrame, arguments: dict[str, Any]) -> pd.DataFrame:
    return data[[arguments["before_col"], arguments["after_col"]]].copy()


def _group_figure(data: pd.DataFrame, arguments: dict[str, Any], test: str, equal_var: bool = False) -> dict[str, Any]:
    plot = _group_plot_frame(data, arguments)
    values = numeric_values(plot, arguments["value_col"])
    return group_box_reading(values, plot.loc[values.index, arguments["group_col"]], test, equal_var,
                             order=[arguments["group_a"], arguments["group_b"]])


def _paired_figure(data: pd.DataFrame, arguments: dict[str, Any], wilcoxon: bool) -> dict[str, Any]:
    return paired_figure_reading(data[arguments["before_col"]], data[arguments["after_col"]], wilcoxon)


def two_sample_ttest_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare the means of one numeric column between two independent groups (Welch by default).

    Use this tool only for two independent groups defined by a grouping column. Required
    inputs are `value_col`, `group_col` and the two distinct group levels `group_a` and
    `group_b`, all chosen by the user (levels are matched with their exact type); optional
    inputs are `alpha`, `alternative` and `equal_var` (default false = Welch). Each group needs
    at least two finite numeric values and the groups must not both have zero variance. Do not
    use it for paired or repeated measures, more than two groups, or equivalence claims.

    It calls the existing deterministic `two_sample_ttest` and returns the group summary, the
    difference of means (A minus B) with its confidence interval (`ci_low`, `ci_high`: Welch
    degrees of freedom, or pooled when `equal_var`), statistic, p-value, Levene check, Cohen's d, the decision
    and a deterministic interpretation. It adds the boxes of the box plot by group (`group_shape`: quartiles
    as drawn, 1.5 x IQR fences, points beyond the whiskers, standard deviation), the ratio between the
    largest and smallest standard deviation, `shape_measures` and a reading in plain visual words.
    """
    alpha, equal_var = arguments["alpha"], arguments["equal_var"]
    result = two_sample_ttest(data, arguments["value_col"], arguments["group_col"], arguments["group_a"],
                              arguments["group_b"], alpha=alpha, alternative=arguments["alternative"],
                              equal_var=equal_var)
    warnings = []
    if equal_var and result["levene_p_value"] < alpha:
        warnings.append("The Levene test suggests different variances while equality of variances was assumed.")
    summary = [{"group": result["group_a"], "n": result["n_a"], "mean": result["mean_a"], "std": result["std_a"]},
               {"group": result["group_b"], "n": result["n_b"], "mean": result["mean_b"], "std": result["std_b"]}]
    interpretation = (
        f"{interpret_test_result(result)} Difference of the means (group A − group B) = "
        f"{result['difference_mean_a_minus_b']:.4g}; independent groups, "
        f"{'equal variances assumed' if equal_var else 'equal variances not assumed (Welch)'}."
    )
    figure = _group_figure(data, arguments, "ttest", equal_var)
    metrics = json_safe({**result, **figure["metrics"]})
    return AgentToolResult(
        capability_id="two_sample_ttest",
        key_metrics=metrics,
        tables_as_records={"group_summary": json_safe(summary), **figure["tables"]},
        warnings=warnings,
        null_reasons=nulls(metrics, GROUP_NULLS),
        deterministic_interpretation=with_reading(interpretation, figure["sentences"]),
        artifacts={"plot_data": _group_plot_frame(data, arguments), "value_col": arguments["value_col"],
                   "group_col": arguments["group_col"]},
    )


def mann_whitney_test_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare two independent groups with the Mann-Whitney U rank test.

    Use this tool for a non-parametric comparison of two independent groups. Required inputs are
    `value_col`, `group_col` and the two distinct group levels `group_a` and `group_b`, chosen by
    the user; optional inputs are `alpha` and `alternative`. Each group needs at least one finite
    numeric value and the pooled values must not all be equal. Do not use it for paired data or as
    proof of a difference between means: it compares ranks and distributions.

    It calls the existing deterministic `mann_whitney_test` and returns group medians, the U
    statistic, p-value, the decision and a deterministic interpretation. It adds the boxes of the box plot
    by group (`group_shape`), the ratio between the largest and smallest standard deviation,
    `shape_measures` and a reading in plain visual words (different spreads or shapes are stated).
    """
    result = mann_whitney_test(data, arguments["value_col"], arguments["group_col"], arguments["group_a"],
                               arguments["group_b"], alpha=arguments["alpha"], alternative=arguments["alternative"])
    summary = [{"group": result["group_a"], "n": result["n_a"], "median": result["median_a"]},
               {"group": result["group_b"], "n": result["n_b"], "median": result["median_b"]}]
    interpretation = (f"{interpret_test_result(result)} The test compares ranks and distributions: "
                      "it does not prove a difference between the means.")
    figure = _group_figure(data, arguments, "mann_whitney")
    metrics = json_safe({**result, **figure["metrics"]})
    return AgentToolResult(
        capability_id="mann_whitney_test",
        key_metrics=metrics,
        tables_as_records={"group_summary": json_safe(summary), **figure["tables"]},
        null_reasons=nulls(metrics, GROUP_NULLS),
        deterministic_interpretation=with_reading(interpretation, figure["sentences"]),
        artifacts={"plot_data": _group_plot_frame(data, arguments), "value_col": arguments["value_col"],
                   "group_col": arguments["group_col"]},
    )


def paired_ttest_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare two paired numeric measures (for example before and after) with a paired t-test.

    Use this tool only when each row is the same unit measured twice and the user has confirmed
    that structure (`rows_are_pairs`). Required inputs are the two different numeric columns
    `before_col` and `after_col`; optional inputs are `alpha` and `alternative`. Only complete
    finite pairs on the same row are used (the two series are never cleaned separately) and the
    differences must not all be equal. The direction is after minus before. Do not use it for
    independent groups.

    It calls the existing deterministic `paired_ttest` and returns the pair count, means, mean
    difference, statistic, p-value, confidence interval, effect size and the decision. It adds what the
    before/after chart draws: how many pairs go up, down or stay the same, the quartiles of the
    differences, `shape_measures` and a reading in plain visual words.
    """
    result = paired_ttest(data[arguments["before_col"]], data[arguments["after_col"]], alpha=arguments["alpha"],
                          alternative=arguments["alternative"])
    interpretation = (f"{interpret_test_result(result)} Mean difference (after − before) = "
                      f"{result['mean_difference_after_minus_before']:.4g} on {result['n_pairs']} complete pairs.")
    figure = _paired_figure(data, arguments, wilcoxon=False)
    return AgentToolResult(
        capability_id="paired_ttest",
        key_metrics=json_safe({**result, **figure["metrics"]}),
        tables_as_records=figure["tables"],
        deterministic_interpretation=with_reading(interpretation, figure["sentences"]),
        artifacts={"pairs": _pairs_frame(data, arguments), "before_col": arguments["before_col"],
                   "after_col": arguments["after_col"]},
    )


def wilcoxon_test_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare two paired numeric measures with the Wilcoxon signed-rank test.

    Use this tool for a non-parametric paired comparison when each row is the same unit measured
    twice and the user has confirmed that structure (`rows_are_pairs`). Required inputs are the two
    different numeric columns `before_col` and `after_col`; optional inputs are `alpha` and
    `alternative`. Only complete finite pairs on the same row are used and the differences must
    not all be zero (the test is then not applicable). The direction is after minus before. Do not
    use it for independent groups.

    It calls the existing deterministic `wilcoxon_test` and returns the pair count, median
    difference, statistic, p-value, the decision and a deterministic interpretation. It adds what the
    before/after chart draws: how many pairs go up, down or stay the same, the quartiles of the
    differences, `shape_measures` and a reading in plain visual words (including whether the
    differences look symmetric, as the test assumes).
    """
    result = wilcoxon_test(data[arguments["before_col"]], data[arguments["after_col"]], alpha=arguments["alpha"],
                           alternative=arguments["alternative"])
    interpretation = (f"{interpret_test_result(result)} Median of the differences (after − before) = "
                      f"{result['median_difference_after_minus_before']:.4g} on {result['n_pairs']} complete pairs.")
    figure = _paired_figure(data, arguments, wilcoxon=True)
    return AgentToolResult(
        capability_id="wilcoxon_test",
        key_metrics=json_safe({**result, **figure["metrics"]}),
        tables_as_records=figure["tables"],
        deterministic_interpretation=with_reading(interpretation, figure["sentences"]),
        artifacts={"pairs": _pairs_frame(data, arguments), "before_col": arguments["before_col"],
                   "after_col": arguments["after_col"]},
    )


def _proportion_summary(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return json_safe([{**group, "proportion": group["successes"] / group["nobs"]} for group in groups])


def one_proportion_test_counts_tool(data: pd.DataFrame | None, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Test one observed proportion against a target proportion, from counts typed by the user.

    Use this tool when the user provides the counts directly (no dataset is needed or read).
    Required inputs are the integers `successes` (0 or more, not above `nobs`) and `nobs` (1 or
    more) and `target_prop` strictly between 0 and 1; optional inputs are `alpha` and
    `alternative`. The z test uses the normal approximation, which is unreliable with fewer than
    five successes or failures. Do not use it for dataset columns (use the dataset variant).

    It calls the existing deterministic `one_proportion_test` and returns the observed
    proportion, difference from the target, statistic, p-value, Wilson interval and the decision.
    """
    result = one_proportion_test(arguments["successes"], arguments["nobs"], target_prop=arguments["target_prop"],
                                 alpha=arguments["alpha"], alternative=arguments["alternative"])
    interpretation = (f"{interpret_test_result(result)} Observed {result['successes']} successes out of {result['nobs']} "
                      f"(proportion {result['observed_proportion']:.4g}) against the target {result['target_proportion']:.4g}; "
                      "counts provided by the user.")
    return AgentToolResult(
        capability_id="one_proportion_test_counts",
        key_metrics=json_safe(result),
        tables_as_records={"counts": _proportion_summary(
            [{"group": "sample", "successes": result["successes"], "nobs": result["nobs"]}])},
        deterministic_interpretation=interpretation,
    )


def two_proportion_test_counts_tool(data: pd.DataFrame | None, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare two independent proportions from counts typed by the user.

    Use this tool when the user provides the counts of both groups directly (no dataset is needed
    or read). Required inputs are the integers `successes_a`, `nobs_a`, `successes_b`, `nobs_b`
    (successes not above observations, observations at least 1); optional inputs are `alpha` and
    `alternative`. The z test is not defined when the pooled proportion is 0 or 1 and is
    unreliable with fewer than five successes or failures in a group. Do not use it for dataset
    columns (use the dataset variant).

    It calls the existing deterministic `two_proportion_test` and returns both proportions, their
    difference (A minus B) with its confidence interval (`ci_low`, `ci_high`, unpooled standard
    error), statistic, p-value and the decision.
    """
    result = two_proportion_test(arguments["successes_a"], arguments["nobs_a"], arguments["successes_b"],
                                 arguments["nobs_b"], alpha=arguments["alpha"], alternative=arguments["alternative"])
    interpretation = (f"{interpret_test_result(result)} Group A: {result['successes_a']}/{result['nobs_a']}; "
                      f"group B: {result['successes_b']}/{result['nobs_b']}; counts provided by the user.")
    return AgentToolResult(
        capability_id="two_proportion_test_counts",
        key_metrics=json_safe(result),
        tables_as_records={"counts": _proportion_summary([
            {"group": "A", "successes": result["successes_a"], "nobs": result["nobs_a"]},
            {"group": "B", "successes": result["successes_b"], "nobs": result["nobs_b"]}])},
        deterministic_interpretation=interpretation,
    )


def one_proportion_test_dataset_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Test the proportion of a chosen event in a dataset column against a target proportion.

    Use this tool when the outcome is a column of the validated user dataset. Required inputs are
    `outcome_col`, `success_value` (the event level chosen by the user, matched with its exact
    type: nothing is guessed, 1 is not assumed to mean a defect) and `target_prop` strictly
    between 0 and 1; optional inputs are `alpha` and `alternative`. Successes are the rows equal
    to the event; observations are the rows with a non-missing outcome (missing rows are excluded
    and reported). Do not use it for counts typed by the user (use the counts variant).

    The counts are computed deterministically here and passed to the existing
    `one_proportion_test`; the result reports the counts used.
    """
    successes, nobs = outcome_counts(data, arguments["outcome_col"], arguments["success_value"])
    result = one_proportion_test(successes, nobs, target_prop=arguments["target_prop"], alpha=arguments["alpha"],
                                 alternative=arguments["alternative"])
    excluded = int(data[arguments["outcome_col"]].isna().sum())
    interpretation = (f"{interpret_test_result(result)} Event '{arguments['success_value']}' in column "
                      f"'{arguments['outcome_col']}': {successes} out of {nobs} valid observations "
                      f"({excluded} rows with a missing outcome excluded).")
    return AgentToolResult(
        capability_id="one_proportion_test_dataset",
        key_metrics=json_safe({**result, "rows_excluded_missing_outcome": excluded}),
        tables_as_records={"counts": _proportion_summary(
            [{"group": str(arguments["success_value"]), "successes": successes, "nobs": nobs}])},
        deterministic_interpretation=interpretation,
    )


def two_proportion_test_dataset_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare the proportion of a chosen event between two groups of a dataset.

    Use this tool when the outcome and the groups are columns of the validated user dataset.
    Required inputs are `outcome_col`, `success_value` (the event level chosen by the user,
    matched with its exact type and never guessed), `group_col` and the two distinct levels
    `group_a` and `group_b`; optional inputs are `alpha` and `alternative`. Successes are the rows
    of a group equal to the event; observations are its rows with a non-missing outcome (missing
    rows are excluded and reported). Do not use it for counts typed by the user (use the counts
    variant).

    The counts are computed deterministically here and passed to the existing
    `two_proportion_test`; the result reports the counts used for each group and the confidence
    interval of the difference A minus B (`ci_low`, `ci_high`, unpooled standard error).
    """
    outcome_col, group_col, event = arguments["outcome_col"], arguments["group_col"], arguments["success_value"]
    sa, na = outcome_counts(data, outcome_col, event, group_col, arguments["group_a"])
    sb, nb = outcome_counts(data, outcome_col, event, group_col, arguments["group_b"])
    result = two_proportion_test(sa, na, sb, nb, alpha=arguments["alpha"], alternative=arguments["alternative"])
    selected = data[group_col].isin([arguments["group_a"], arguments["group_b"]])
    excluded = int(data.loc[selected, outcome_col].isna().sum())
    interpretation = (f"{interpret_test_result(result)} Event '{event}' in '{outcome_col}': group "
                      f"'{arguments['group_a']}' {sa}/{na}, group '{arguments['group_b']}' {sb}/{nb} "
                      f"({excluded} rows with a missing outcome excluded).")
    return AgentToolResult(
        capability_id="two_proportion_test_dataset",
        key_metrics=json_safe({**result, "rows_excluded_missing_outcome": excluded}),
        tables_as_records={"counts": _proportion_summary([
            {"group": str(arguments["group_a"]), "successes": sa, "nobs": na},
            {"group": str(arguments["group_b"]), "successes": sb, "nobs": nb}])},
        deterministic_interpretation=interpretation,
    )
