"""Local rendering of validated artifacts with the existing visualization modules (never sent to a model)."""
from __future__ import annotations

import logging
from typing import Any, Callable

import pandas as pd

from src.agent.artifacts import ArtifactEntry
from src.doe.analysis import encode_two_level_factors
from src.visualization import doe_plots, eda_plots, model_plots, quality_plots, stats_plots


def _same_bars(figure: Any, bins: dict[str, float] | None) -> Any:
    """The bars of the `histogram_bins` table sent with the result (chart reading plan, D2)."""
    if bins:
        figure.update_traces(xbins=bins, selector={"type": "histogram"})
    return figure


def _normality(n: dict[str, Any]) -> dict[str, Any]:
    return {"histogram": _same_bars(stats_plots.plot_histogram_with_normal(n["series"], n["column"]), n.get("bins")),
            "qq_plot": stats_plots.plot_qq(n["series"], n["column"])}


def _group_box(n: dict[str, Any]) -> dict[str, Any]:
    return {"plot": stats_plots.plot_group_box(n["plot_data"], n["value_col"], n["group_col"])}


def _paired(n: dict[str, Any]) -> dict[str, Any]:
    pairs = n["pairs"]
    return {"before_after": stats_plots.plot_before_after(pairs[n["before_col"]], pairs[n["after_col"]],
                                                          before_name=n["before_col"], after_name=n["after_col"])}


def _anova_diagnostics(result: dict[str, Any], title: str) -> dict[str, Any]:
    return {"residuals_vs_fitted": model_plots.plot_residuals_vs_fitted(result["fitted"], result["residuals"],
                                                                         title=f"{title} residuals vs fitted"),
            "qq_residuals": model_plots.plot_qq_residuals(result["residuals"], title=f"{title} residual Q-Q plot")}


def _one_way(n: dict[str, Any]) -> dict[str, Any]:
    return {"boxplot": model_plots.plot_anova_box(n["preview"], n["y_col"], n["group_col"]),
            **_anova_diagnostics(n["result"], "ANOVA")}


def _two_way(n: dict[str, Any]) -> dict[str, Any]:
    preview, y = n["preview"], n["y_col"]
    return {"main_effect_a": model_plots.plot_main_effects(preview, y, n["factor_a"]),
            "main_effect_b": model_plots.plot_main_effects(preview, y, n["factor_b"]),
            "interaction": model_plots.plot_interaction(preview, y, n["factor_a"], n["factor_b"]),
            **_anova_diagnostics(n["result"], "ANOVA")}


def _regression(n: dict[str, Any]) -> dict[str, Any]:
    result = n["result"]
    figures: dict[str, Any] = {}
    if result["model_name"] == "Simple linear regression":
        figures["regression_line"] = model_plots.plot_regression_line(
            result["prepared_data"], result["x_cols"][0], result["y_col"], result["predictions"])
    figures["residuals_vs_fitted"] = model_plots.plot_residuals_vs_fitted(result["predictions"], result["residuals"])
    figures["observed_vs_predicted"] = model_plots.plot_observed_vs_predicted(result["target"], result["predictions"])
    figures["qq_residuals"] = model_plots.plot_qq_residuals(result["residuals"])
    return figures


def _logistic(n: dict[str, Any]) -> dict[str, Any]:
    if not n.get("event_shares"):
        return {}
    return {"event_shares": model_plots.plot_logistic_event_shares(pd.DataFrame(n["event_shares"]), n["x_col"])}


def _imr(n: dict[str, Any]) -> dict[str, Any]:
    chart_i, chart_mr = quality_plots.plot_imr_chart(n["result"])
    return {"i_chart": chart_i, "mr_chart": chart_mr}


def _xbar(n: dict[str, Any]) -> dict[str, Any]:
    chart_x, chart_r = quality_plots.plot_xbar_r_chart(n["result"])
    return {"xbar_chart": chart_x, "r_chart": chart_r}


def _capability(n: dict[str, Any]) -> dict[str, Any]:
    return {"capability_histogram": _same_bars(quality_plots.plot_capability_histogram(n["result"], n["value_col"]),
                                               n.get("bins")),
            "qq_plot": stats_plots.plot_qq(n["result"]["values"], n["value_col"])}


def _doe_main(n: dict[str, Any]) -> dict[str, Any]:
    _, mappings = encode_two_level_factors(n["data"], n["factor_cols"])
    return {"main_effects": doe_plots.plot_main_effects(n["data"], n["response_col"], n["factor_cols"], mappings)}


def _doe_interactions(n: dict[str, Any]) -> dict[str, Any]:
    _, mappings = encode_two_level_factors(n["data"], n["factor_cols"])
    top = n["interactions"].iloc[0]
    return {"main_effects": doe_plots.plot_main_effects(n["data"], n["response_col"], n["factor_cols"], mappings),
            "interaction": doe_plots.plot_interaction_effect(n["data"], n["response_col"], top["factor_a"],
                                                             top["factor_b"], mappings),
            "pareto_effects": doe_plots.plot_effects_pareto(n["combined"])}


RENDERERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "normality_shapiro": _normality,
    "normality_anderson": _normality,
    "correlation_matrix": lambda n: {"correlation_heatmap": eda_plots.plot_correlation_heatmap(n["data"], n["columns"])},
    "two_sample_ttest": _group_box,
    "mann_whitney_test": _group_box,
    "paired_ttest": _paired,
    "wilcoxon_test": _paired,
    "one_way_anova": _one_way,
    "two_way_anova": _two_way,
    "simple_linear_regression": _regression,
    "multiple_linear_regression": _regression,
    "multiple_regression_selection": lambda n: _regression(n) if n.get("result") else {},
    "chi_square_test_dataset": lambda n: {"column_shares": stats_plots.plot_chi_square_shares(
        pd.DataFrame(n["column_shares"]), n["row_col"], n["col_col"])},
    "logistic_regression": _logistic,
    "logistic_regression_selection": _logistic,
    "pareto_analysis": lambda n: {"pareto_chart": quality_plots.plot_pareto_chart(n["table"])},
    "imr_chart": _imr,
    "xbar_r_chart": _xbar,
    "p_chart": lambda n: {"p_chart": quality_plots.plot_p_chart(n["result"])},
    "c_chart": lambda n: {"c_chart": quality_plots.plot_c_chart(n["result"], n["count_col"])},
    "normal_capability": _capability,
    "cause_effect_matrix": lambda n: {"cem_heatmap": quality_plots.plot_cem_heatmap(n["matrix"]),
                                      "cem_ranking": quality_plots.plot_cem_ranking(n["scores"])},
    "fmea_rpn": lambda n: {"rpn_ranking": quality_plots.plot_fmea_rpn(n["ranked"]),
                           "severity_occurrence": quality_plots.plot_fmea_severity_occurrence(n["ranked"])},
    "doe_full_factorial_2level_design": lambda n: {"run_order": doe_plots.plot_doe_run_order(n["plan"])},
    "doe_main_effects": _doe_main,
    "doe_two_factor_interactions": _doe_interactions,
    "doe_linear_model": lambda n: {"residuals": doe_plots.plot_doe_residuals(n["fit"]["predictions"]),
                                   "observed_vs_predicted": doe_plots.plot_doe_observed_vs_predicted(n["fit"]["predictions"])},
    "doe_response_optimization": lambda n: {"optimization": doe_plots.plot_optimization_candidates(n["optimum"]["best_predicted"])},
}
for _chart in ("histogram_chart", "boxplot_chart", "bar_chart", "scatter_chart", "line_chart", "correlation_heatmap"):
    RENDERERS[_chart] = lambda n: {"chart": n["figure"]}


def figures_for(entry: ArtifactEntry) -> dict[str, Any]:
    """Figures of a validated artifact, built once from its native objects (empty when none apply)."""
    if entry.figures is None:
        renderer = RENDERERS.get(entry.capability_id)
        try:
            entry.figures = renderer(entry.native) if renderer and entry.native else {}
        except Exception:
            logging.getLogger("sixsigma.agent").exception("Figure rendering failed: %s", entry.capability_id)
            entry.figures = {}
    return entry.figures


TABLE_TITLES = {"shape_measures": "Technical measures behind the reading"}


def table_title(name: str) -> str:
    return TABLE_TITLES.get(name, name)


def tables_for(entry: ArtifactEntry) -> dict[str, pd.DataFrame]:
    """Validated tables of an artifact as DataFrames (the evidence payload; the DOE plan is offered as a download)."""
    return {name: pd.DataFrame(rows) for name, rows in entry.payload.get("tables_as_records", {}).items()}


def panel_details(payload: dict[str, Any], notes: list[str] | None = None) -> list[str]:
    """Complete interpretation, then every warning and limitation of the result and its validation notes."""
    interpretation = payload.get("deterministic_interpretation") or ""
    warnings = [str(item) for item in [*payload.get("warnings", []), *payload.get("limitations", []), *(notes or [])]]
    return ([interpretation] if interpretation else []) + ["- " + item for item in dict.fromkeys(warnings) if item]
