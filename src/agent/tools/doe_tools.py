from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent.tools.figure_reading import RESIDUAL_NULLS, residual_figure_reading, with_reading
from src.doe.analysis import (
    calculate_main_effects,
    calculate_two_factor_interactions,
    combined_effects_table,
    encode_two_level_factors,
    fit_doe_linear_model,
    interpret_doe_effects,
    optimize_doe_response,
)
from src.doe.design import generate_full_factorial_2level, summarize_doe_plan


PREVIEW_ROWS = 10
LOW_ALIASES = {"low", "lo", "basso", "-", "minus", "min", "level_low"}
HIGH_ALIASES = {"high", "hi", "alto", "+", "plus", "max", "level_high"}


def _complete_count(data: pd.DataFrame, response: str, factors: list[str]) -> int:
    y = pd.to_numeric(data[response], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return int((y.notna() & data[factors].notna().all(axis=1)).sum())


def _mapping_rows(data: pd.DataFrame, factors: list[str]) -> list[dict[str, Any]]:
    """Declared low/high assignment of every factor and how it was decided (never silent)."""
    _, mappings = encode_two_level_factors(data, factors)
    rows = []
    for factor, info in mappings.items():
        levels = {str(level).strip().lower() for level in info["mapping"]}
        numeric = pd.to_numeric(pd.Series(list(info["mapping"])), errors="coerce")
        if set(numeric.dropna().astype(float)) == {-1.0, 1.0} and numeric.notna().all():
            basis = "existing -1/+1 coding"
        elif levels & LOW_ALIASES and levels & HIGH_ALIASES:
            basis = "recognized low/high labels"
        else:
            basis = "alphabetical/numeric order of the levels"
        rows.append({"factor": factor, "low_level": info["low_level"], "high_level": info["high_level"], "basis": basis})
    return json_safe(rows)


def _mapping_note(rows: list[dict[str, Any]]) -> str:
    fallback = [row["factor"] for row in rows if row["basis"].startswith("alphabetical")]
    note = " Level assignment (effect = high mean − low mean): " + "; ".join(
        f"{row['factor']}: low = {row['low_level']}, high = {row['high_level']}" for row in rows) + "."
    if fallback:
        note += (" For " + ", ".join(fallback) + " the high level was assigned by alphabetical/numeric order: "
                 "check that it matches the experimental meaning.")
    return note


def doe_full_factorial_2level_design_tool(data: pd.DataFrame | None, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Generate a two-level full factorial DOE plan from factors and levels given by the user.

    Use this tool only when the user provides the factors: 2 to 8 objects `{name, low, high}` with
    unique names and two different levels each; optional inputs are `replicates` (1-10, default 2),
    `randomize` (default true) and `seed` (0-999999, default 42), the same defaults as the DOE page.
    The plan has at most 2560 runs. No dataset is read and no measurement is invented: the plan
    contains experimental settings only, the responses must be measured and supplied later by the
    user. Do not use it to analyse an executed experiment.

    It calls the existing deterministic `generate_full_factorial_2level` and `summarize_doe_plan`.
    The result reports the settings used and a short preview; the complete plan stays in the local
    artifact (download as CSV/Excel) and never replaces the loaded dataset.
    """
    factors = arguments["factors"]
    plan = generate_full_factorial_2level(factors, arguments["replicates"], arguments["randomize"], arguments["seed"])
    summary = summarize_doe_plan(plan)
    randomized = arguments["randomize"]
    metrics = {**summary, "randomized": randomized, "seed": arguments["seed"] if randomized else None}
    reasons = {} if randomized else {"seed": "Plan not randomized: the seed is not used."}
    interpretation = (
        f"2-level full factorial plan: {summary['n_factors']} factors, {summary['n_unique_treatment_combinations']} "
        f"combinations and {summary['n_runs']} total runs ({summary['n_replicates']} replicates, "
        f"{'randomized with seed ' + str(arguments['seed']) if randomized else 'not randomized'}). "
        "The plan contains experimental settings, not measurements: the responses must be measured by the user before the analysis."
    )
    return AgentToolResult(
        capability_id="doe_full_factorial_2level_design",
        key_metrics=json_safe(metrics),
        tables_as_records={"factors": json_safe(factors), "plan_preview": frame_records(plan.head(PREVIEW_ROWS))},
        null_reasons=reasons,
        deterministic_interpretation=interpretation,
        artifacts={"plan": plan, "factors": pd.DataFrame(factors), "summary": summary},
    )


def doe_main_effects_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Estimate the main effects of two-level factors in an executed experiment.

    Use this tool only for a measured experiment in the validated user dataset: required inputs are
    the numeric `response_col` and `factor_cols` (1 to 8 columns with exactly two levels, also in the
    complete rows). The effect is mean(high) minus mean(low); the low/high assignment of each factor
    is reported with its basis (existing -1/+1 coding, recognised labels, or alphabetical order) and
    must be checked by the user. Service columns (run order, standard order, replicate, coded columns),
    colliding names and perfectly confounded factors are refused, never silently removed. With few
    replicates this is screening, not definitive inference. Do not use it to generate a plan.

    It calls the existing deterministic `calculate_main_effects` and returns the ranked effects and
    the declared level assignment.
    """
    response, factors = arguments["response_col"], arguments["factor_cols"]
    main = calculate_main_effects(data, response, factors)
    mapping = _mapping_rows(data, factors)
    top = main.iloc[0]
    metrics = {"n_observations": _complete_count(data, response, factors), "n_factors": len(factors),
               "top_factor": str(top["factor"]), "top_effect": float(top["effect"])}
    interpretation = (interpret_doe_effects(main, None) + _mapping_note(mapping))
    return AgentToolResult(
        capability_id="doe_main_effects",
        key_metrics=json_safe(metrics),
        tables_as_records={"main_effects": frame_records(main), "level_mapping": mapping},
        deterministic_interpretation=interpretation,
        artifacts={"main_effects": main, "response_col": response, "factor_cols": list(factors), "data": data.copy()},
    )


def doe_two_factor_interactions_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Estimate two-factor interaction effects and the combined effects ranking of an executed experiment.

    Use this tool only for a measured experiment in the validated user dataset: required inputs are
    the numeric `response_col` and at least two `factor_cols` (up to 8, exactly two levels each, also
    in the complete rows). Interactions are estimated from coded product columns; the ranking combines
    them with the main effects as in the DOE page. The same refusals as for the main effects apply
    (service columns, name collisions, confounded factors). With few replicates this is screening.

    It calls the existing deterministic `calculate_two_factor_interactions`, `calculate_main_effects`
    and `combined_effects_table` and returns the interactions, the combined ranking and the declared
    low/high assignment.
    """
    response, factors = arguments["response_col"], arguments["factor_cols"]
    interactions = calculate_two_factor_interactions(data, response, factors)
    main = calculate_main_effects(data, response, factors)
    combined = combined_effects_table(main, interactions)
    mapping = _mapping_rows(data, factors)
    top = interactions.iloc[0]
    metrics = {"n_observations": _complete_count(data, response, factors), "n_factors": len(factors),
               "n_interactions": int(len(interactions)), "top_interaction": str(top["interaction"]),
               "top_interaction_effect": float(top["effect"])}
    return AgentToolResult(
        capability_id="doe_two_factor_interactions",
        key_metrics=json_safe(metrics),
        tables_as_records={"interactions": frame_records(interactions), "combined_effects": frame_records(combined),
                           "level_mapping": mapping},
        deterministic_interpretation=interpret_doe_effects(main, interactions) + _mapping_note(mapping),
        artifacts={"main_effects": main, "interactions": interactions, "combined": combined, "response_col": response,
                   "factor_cols": list(factors), "data": data.copy()},
    )


def doe_linear_model_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Fit an OLS model on the coded factors of an executed two-level experiment.

    Use this tool only for a measured experiment in the validated user dataset: required inputs are
    the numeric `response_col` and `factor_cols` (1 to 8 two-level columns); optional input is
    `include_interactions` (default true, two-factor interactions). Rank-deficient (aliased) designs
    are refused. The confidence intervals are fixed at 95% by the existing implementation (no alpha
    parameter is accepted). A saturated model has no residual degrees of freedom: effects are
    descriptive and p-values, standard errors and intervals are not available (reported as null with
    an explicit reason, never as reliable values).

    It calls the existing deterministic `fit_doe_linear_model` and returns the coefficients, the
    diagnostics (R², adjusted R², RMSE, degrees of freedom, saturation) and the predictions table. It
    adds what the residual chart draws (`residual_curve`: a smooth line of the residuals against the
    fitted values with their spread in thirds, or median and quartiles of each column when the fitted
    values are fewer than 5), residuals beyond 2 and 3 residual standard deviations, the normal
    quantiles of the residuals (`qq_quantiles`; the panel draws no Q-Q plot), `shape_measures` and a
    reading in plain visual words (a description: no test of the residuals). A saturated model gets no
    residual reading, only a sentence that says so.
    """
    response, factors = arguments["response_col"], arguments["factor_cols"]
    include = arguments["include_interactions"]
    fit = fit_doe_linear_model(data, response, factors, include)
    diagnostics = fit["diagnostics"]
    inference = diagnostics["residual_df"] > 0
    metrics = {**diagnostics, "inference_available": bool(inference), "include_interactions": include,
               "confidence_level": 0.95}
    predictions = fit["predictions"]
    residual = residual_figure_reading(predictions["predicted"], predictions["residual"], int(diagnostics["residual_df"]),
                                       plot=None)
    metrics = json_safe({**metrics, **residual["metrics"]})
    reasons = {key: "Zero residual degrees of freedom: value not defined." for key in ("r_squared", "adjusted_r_squared")
               if metrics.get(key) is None}
    reasons.update({key: RESIDUAL_NULLS[key] if inference else "Saturated model: no residuals to read."
                    for key in residual["metrics"] if metrics.get(key) is None})
    warnings = []
    if not inference:
        warnings.append("The model is saturated or has no residual degrees of freedom: the effects are useful as screening, "
                        "but p-values, standard errors and confidence intervals are neither available nor reliable.")
    r2 = metrics.get("r_squared")
    interpretation = (
        f"OLS model on the coded factors ({diagnostics['n_parameters']} parameters on {diagnostics['n_observations']} "
        f"observations, {diagnostics['residual_df']} residual degrees of freedom"
        + (f", R² = {r2:.3f}" if isinstance(r2, float) else "")
        + f", RMSE = {diagnostics['rmse']:.4g}). "
        + ("The confidence intervals are at 95% (fixed in the implementation)." if inference
           else "Inference not available (saturated model).")
        + (" The model includes the two-factor interactions." if include else " The model includes only main effects.")
    )
    return AgentToolResult(
        capability_id="doe_linear_model",
        key_metrics=metrics,
        tables_as_records={"coefficients": frame_records(fit["coefficients"]),
                           "predictions": frame_records(fit["predictions"]), **residual["tables"],
                           "shape_measures": residual["measures"]},
        warnings=warnings,
        null_reasons=reasons,
        deterministic_interpretation=with_reading(interpretation, residual["sentences"]),
        artifacts={"fit": fit, "response_col": response, "factor_cols": list(factors), "data": data.copy()},
    )


def doe_response_optimization_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Rank factor settings for an explicit objective using the observed runs and the fitted DOE model.

    Use this tool only for a measured experiment in the validated user dataset: required inputs are
    the numeric `response_col`, `factor_cols` (1 to 8 two-level columns) and an explicit `objective`
    chosen by the user (`maximize`, `minimize` or `target`, with a finite `target` only for the target
    objective); optional input is `include_interactions` (default true). The grid is limited to the
    design levels (2^k combinations). The existing implementation refits the model internally with
    the same settings. Predicted settings are estimates of that model, not a confirmed optimum, and
    no response is simulated.

    It calls the existing deterministic `optimize_doe_response` and returns the best observed runs
    and the best predicted combinations (top five of each, labelled as observed or predicted).
    """
    response, factors = arguments["response_col"], arguments["factor_cols"]
    objective, target, include = arguments["objective"], arguments["target"], arguments["include_interactions"]
    optimum = optimize_doe_response(data, response, factors, objective, target, include)
    observed, predicted = optimum["best_observed"], optimum["best_predicted"]

    def settings(row: pd.Series) -> str:
        return ", ".join(f"{factor} = {row[factor]}" for factor in factors)

    best_o, best_p = observed.iloc[0], predicted.iloc[0]
    metrics = {"objective": objective, "target": target, "best_observed_response": float(best_o[response]),
               "best_predicted_response": float(best_p["predicted_response"]), "n_candidates": int(len(predicted)),
               "include_interactions": include}
    reasons = {} if objective == "target" else {"target": "No target: the objective is to maximize or minimize."}
    interpretation = (
        f"Objective: {objective}{f' (target {target:g})' if objective == 'target' else ''}. "
        f"Best observed combination: {settings(best_o)}, observed response {best_o[response]:.4g}. "
        f"Best combination predicted by the model: {settings(best_p)}, predicted response {best_p['predicted_response']:.4g}. "
        "The predicted combinations are estimates of the OLS model (refitted internally), not an optimum confirmed "
        "experimentally; no response was simulated."
    )
    return AgentToolResult(
        capability_id="doe_response_optimization",
        key_metrics=json_safe(metrics),
        tables_as_records={"best_observed": frame_records(observed.head(5)), "best_predicted": frame_records(predicted.head(5))},
        null_reasons=reasons,
        deterministic_interpretation=interpretation,
        artifacts={"optimum": optimum, "response_col": response, "factor_cols": list(factors), "data": data.copy()},
    )
