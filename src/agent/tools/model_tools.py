from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.checks_models import categorical_encoding
from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent import chart_reading as reading
from src.agent.tools.figure_reading import (
    GROUP_NULLS,
    INTERACTION_NULLS,
    RESIDUAL_NULLS,
    group_box_reading,
    interaction_reading,
    nulls,
    residual_figure_reading,
    with_reading,
)
from src.agent.tools.graphics_tools import _measures, _xy_label
from src.stats.anova import (
    interpret_one_way_anova,
    interpret_two_way_anova,
    run_one_way_anova,
    run_two_way_anova,
)
from src.stats.regression import (
    interpret_regression_result,
    run_multiple_linear_regression,
    run_simple_linear_regression,
)


ANOVA_ASSUMPTIONS = (" The ANOVA assumptions (approximately normal residuals, homogeneous variances, "
                     "independent observations) are not verified automatically: see the residual diagnostic charts.")


TRUE_FALSE_NOTE = (" '{column}' holds true/false values: true was read as 1 and false as 0, so the mean of each group "
                   "is the share of true in it.")


def one_way_anova_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Compare the mean of one numeric response across two or more independent groups (one-way ANOVA + Tukey).

    Use this tool only for differences in group means when the user names a numeric
    `response_col` and a `group_col` with at least two levels and at least two observations per
    level; optional input is `alpha`. Rows with missing or non-numeric values are excluded and
    reported; group levels are treated as text. Do not use it for paired or repeated measures,
    for two-factor designs (use the two-way tool) or when all groups have zero variance.

    It calls the existing deterministic `run_one_way_anova` (which includes the Tukey post-hoc
    table) and returns the ANOVA table, group summary, Tukey comparisons, F statistic, p-value and
    decision; the fitted model and residuals stay in the local artifact. It adds the boxes of the box
    plot by group (`group_shape`, the 20 most numerous groups), the ratio between the largest and
    smallest standard deviation, what the residual charts draw (`residual_curve`: median and quartiles
    of the residuals of every group; residuals beyond 2 and 3 residual standard deviations; Q-Q
    quantiles of the residuals in `qq_quantiles`), `shape_measures` and a reading in plain visual words
    (a description: no test of the residuals).
    """
    y_col, group_col = arguments["response_col"], arguments["group_col"]
    true_false = pd.api.types.is_bool_dtype(data[y_col])
    if true_false:  # as a 0/1 column: the formula reads a true/false column as two columns and fails
        data = data.assign(**{str(y_col): data[y_col].astype(float)}) if isinstance(y_col, str) else data
    result = run_one_way_anova(data, y_col, group_col, alpha=arguments["alpha"])
    table = result["anova_table"]
    between = table[table["term"] == "C(group)"].iloc[0]
    within = table[table["term"] == "Residual"].iloc[0]
    prepared = result["prepared_data"]
    figure = group_box_reading(prepared["y"], prepared["group"], "anova")
    residual = residual_figure_reading(result["fitted"], result["residuals"], int(result["model"].df_resid),
                                       groups=prepared["group"])
    metrics = json_safe({"n": result["n"], "groups": result["groups"], "alpha": result["alpha"],
                         "p_value": result["p_value"], "decision": result["decision"], "f_statistic": between["F"],
                         "df_between": between["df"], "df_within": within["df"], **figure["metrics"],
                         **residual["metrics"]})
    tables = {**figure["tables"], **residual["tables"]}
    tables["shape_measures"] = figure["tables"]["shape_measures"] + residual["measures"]
    return AgentToolResult(
        capability_id="one_way_anova",
        key_metrics=metrics,
        tables_as_records={"anova_table": frame_records(table), "group_summary": frame_records(result["group_summary"]),
                           "tukey_table": frame_records(result["tukey_table"]), **tables},
        null_reasons=nulls(metrics, {**GROUP_NULLS, **RESIDUAL_NULLS}),
        deterministic_interpretation=with_reading(interpret_one_way_anova(result) + ANOVA_ASSUMPTIONS + TUKEY_NOTE
                                                  + (TRUE_FALSE_NOTE.format(column=y_col) if true_false else ""),
                                                  figure["sentences"] + residual["sentences"]),
        artifacts={"result": result, "preview": data[[y_col, group_col]].dropna(), "y_col": y_col,
                   "group_col": group_col},
    )


TUKEY_NOTE = (" In the Tukey table of the pairs of groups, meandiff is the mean of group2 minus the mean of group1, "
              "and lower and upper are the ends of its confidence interval.")


def two_way_anova_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Evaluate two categorical factors (optionally with their interaction) on one numeric response.

    Use this tool only when the user names a numeric `response_col` and two different factor
    columns `factor_a` and `factor_b`; optional inputs are `alpha` and `include_interaction`
    (default true). Validation requires at least two levels per factor, an estimable design
    (no missing factor cells for the interaction model, residual degrees of freedom) and
    reports unbalanced designs; missing cells are never invented. Do not use it for one factor
    (use the one-way tool) or for repeated measures.

    It calls the existing deterministic `run_two_way_anova` and returns the ANOVA table, the
    per-term decisions (technical term names plus a readable label) and the interpretation. It adds
    what the interaction chart draws: the mean of every cell (`cell_means`; a cell of one value gets
    no mean), the lines of `factor_b` across the levels of `factor_a` (`interaction_lines`), whether
    they are roughly parallel, cross or neither, whether the effect of `factor_a` changes direction,
    what the residual charts draw (`residual_curve`: a smooth line of the residuals against the
    fitted values with their spread in thirds, or median and quartiles of each column when the fitted
    values are fewer than 5; residuals beyond 2 and 3 residual standard deviations; `qq_quantiles` of
    the residuals), `shape_measures` and a reading in plain visual words (a description, not a test).
    """
    y_col, factor_a, factor_b = arguments["response_col"], arguments["factor_a"], arguments["factor_b"]
    result = run_two_way_anova(data, y_col, factor_a, factor_b, alpha=arguments["alpha"],
                               include_interaction=arguments["include_interaction"])

    def labelled(frame: pd.DataFrame) -> list[dict[str, Any]]:
        frame = frame.copy()
        frame.insert(1, "label", frame["term"].astype(str).str.replace("factor_a", factor_a, regex=False)
                     .str.replace("factor_b", factor_b, regex=False))
        return frame_records(frame)

    table = result["anova_table"]
    residual = table[table["term"] == "Residual"].iloc[0]
    figure = interaction_reading(data, y_col, factor_a, factor_b)
    residuals = residual_figure_reading(result["fitted"], result["residuals"], int(result["model"].df_resid))
    metrics = json_safe({"n": result["n"], "alpha": result["alpha"], "factor_a": factor_a, "factor_b": factor_b,
                         "factor_a_levels": result["factor_a_levels"], "factor_b_levels": result["factor_b_levels"],
                         "include_interaction": result["include_interaction"], "residual_df": residual["df"],
                         **figure["metrics"], **residuals["metrics"]})
    tables = {**figure["tables"], **residuals["tables"]}
    tables["shape_measures"] = figure["tables"]["shape_measures"] + residuals["measures"]
    interpretation = interpret_two_way_anova(result) + ANOVA_ASSUMPTIONS
    return AgentToolResult(
        capability_id="two_way_anova",
        key_metrics=metrics,
        tables_as_records={"anova_table": labelled(table), "decisions": labelled(result["decisions"]), **tables},
        null_reasons=nulls(metrics, {**INTERACTION_NULLS, **RESIDUAL_NULLS}),
        deterministic_interpretation=with_reading(interpretation, figure["sentences"] + residuals["sentences"]),
        artifacts={"result": result, "preview": data[[y_col, factor_a, factor_b]].dropna(), "y_col": y_col,
                   "factor_a": factor_a, "factor_b": factor_b},
    )


def _regression_metrics(result: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return json_safe({**result["metrics"], "y_col": result["y_col"], "x_cols": result["x_cols"], **extra})


def simple_linear_regression_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Fit a simple linear regression of one numeric response on one numeric predictor.

    Use this tool only when the user names a numeric response `y_col` and a different numeric
    predictor `x_col`; optional input is `alpha`. Validation requires at least three complete
    finite pairs, a non-constant X and a non-degenerate fit. Rows with missing or non-numeric
    values are excluded and reported. The result describes an association conditional on the
    model and never proves causality; residual plots must be read before trusting it.

    It calls the existing deterministic `run_simple_linear_regression` and returns metrics (R²,
    adjusted R², RMSE, MAE), the coefficient table with confidence intervals and the
    interpretation; the fitted model, predictions and residuals stay in the local artifact. It adds
    what the panel charts draw: the shape of the cloud of Y against X and whether the straight line
    follows it (`xy_curve`, a smooth curve in 10 equidistant X positions, from 10 pairs), the
    residuals against the fitted values (`residual_curve`, a smooth line with the spread in thirds,
    from 20 residuals), residuals beyond 2 and 3 residual standard deviations, the Q-Q quantiles of
    the residuals (`qq_quantiles`), `shape_measures` and a reading in plain visual words (a
    description: no test of the residuals).
    """
    y_col, x_col = arguments["y_col"], arguments["x_col"]
    result = run_simple_linear_regression(data, y_col, x_col, alpha=arguments["alpha"])
    prepared = result["prepared_data"]
    xy, label, turning = _xy_label(prepared[x_col].to_numpy(dtype=float), prepared[y_col].to_numpy(dtype=float))
    curve = xy.get("curve") or {}
    residual = residual_figure_reading(result["predictions"], result["residuals"], int(result["model"].df_resid))
    metrics = _regression_metrics(result, xy_reading=reading.SHORT_LABELS[label], turning_x=turning,
                                  n_off_trend=reading.declared_counts(xy, label)["n_off_trend"], **residual["metrics"])
    measures = _measures({"xi of Y on X": xy.get("xi"), "share explained by the LOWESS curve": curve.get("curve_explained"),
                          "max change of r leaving out one point": xy.get("r_change_one_point"),
                          "r without that point": xy.get("r_without_point")})
    return AgentToolResult(
        capability_id="simple_linear_regression",
        key_metrics=metrics,
        tables_as_records={"coefficients": frame_records(result["coef_table"]),
                           "xy_curve": frame_records(curve["table"]) if curve else [], **residual["tables"],
                           "shape_measures": measures + residual["measures"]},
        null_reasons=nulls(metrics, {**RESIDUAL_NULLS, **XY_NULLS}),
        deterministic_interpretation=with_reading(interpret_regression_result(result), [
            *reading.regression_xy_sentences(xy, label, turning, y_col, x_col), *residual["sentences"]]),
        artifacts={"result": result, "y_col": y_col, "x_col": x_col},
    )


XY_NULLS = {"turning_x": "The curve has no turning point.",
            "n_off_trend": "Not stated by the reading (too few pairs for the smooth curve, or too many points far from "
                           "it to be called isolated)."}


def multiple_linear_regression_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Fit a multiple linear regression of one numeric response on predictors chosen by the user.

    Use this tool only when the user names a numeric response `y_col` and an explicit list
    `x_cols` of up to ten predictors, all kept in the model (to choose among candidate columns use
    `multiple_regression_selection`); optional input is `alpha`.
    Categorical or boolean predictors are encoded with dummy variables (`drop_first=True`): the
    reference level and the encoded columns are declared in the result. Validation blocks constant
    or colliding predictors, perfect collinearity and too few observations after encoding. The
    result describes associations conditional on the model and never proves causality.

    It calls the existing deterministic `run_multiple_linear_regression` and returns metrics, the
    coefficient table, the VIF table (computed by the existing code on the predictor columns
    without intercept: read it with caution), the declared encoding and the interpretation. It adds
    what the residual charts draw (`residual_curve`: a smooth line of the residuals against the
    fitted values with their spread in thirds, or median and quartiles of each column when the fitted
    values are fewer than 5), residuals beyond 2 and 3 residual standard deviations, the Q-Q quantiles
    of the residuals (`qq_quantiles`), `shape_measures` and a reading in plain visual words (a
    description: no test of the residuals).
    """
    result = run_multiple_linear_regression(data, arguments["y_col"], arguments["x_cols"], alpha=arguments["alpha"])
    vif = result["vif_table"]
    warnings = []
    if not vif["vif"].dropna().empty and (vif["vif"].dropna() > 5).any():
        warnings.append("Some variables have VIF > 5: possible multicollinearity to investigate.")
    encoding = categorical_encoding(result["prepared_data"], arguments["x_cols"])
    note = ""
    if encoding:
        note = " Non-numeric predictors encoded with dummies (drop_first=True): " + "; ".join(
            f"{item['variable']} (reference '{item['reference_level']}')" for item in encoding) + "."
    if vif["vif"].isna().all():
        note += " The VIF cannot be calculated with a single predictor."
    residual = residual_figure_reading(result["predictions"], result["residuals"], int(result["model"].df_resid))
    metrics = _regression_metrics(result, **residual["metrics"])
    return AgentToolResult(
        capability_id="multiple_linear_regression",
        key_metrics=metrics,
        tables_as_records={"coefficients": frame_records(result["coef_table"]), "vif": frame_records(vif),
                           "encoding": json_safe(encoding), **residual["tables"], "shape_measures": residual["measures"]},
        warnings=warnings,
        null_reasons=nulls(metrics, RESIDUAL_NULLS),
        deterministic_interpretation=with_reading(interpret_regression_result(result) + note, residual["sentences"]),
        artifacts={"result": result, "y_col": arguments["y_col"], "x_cols": arguments["x_cols"]},
    )
