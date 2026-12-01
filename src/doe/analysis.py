from __future__ import annotations

from itertools import combinations, product
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm


class DOEAnalysisError(ValueError):
    """Raised when DOE analysis inputs are not valid."""


def _clean_series(series: pd.Series) -> pd.Series:
    return series.dropna()


def infer_two_level_factors(df: pd.DataFrame, response_col: str | None = None) -> list[str]:
    """Return columns that have exactly two non-null levels and can be DOE factors."""
    candidates: list[str] = []
    for col in df.columns:
        if col == response_col:
            continue
        n_levels = df[col].dropna().nunique()
        if n_levels == 2:
            candidates.append(col)
    return candidates


def encode_two_level_factors(
    df: pd.DataFrame,
    factor_cols: Iterable[str],
    prefer_existing_coding: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Encode selected 2-level factors as -1/+1.

    Numeric factors already coded as {-1, +1} are kept as-is. Other factors are encoded
    by sorting their two unique values and mapping the first to -1 and the second to +1.
    """
    encoded = pd.DataFrame(index=df.index)
    mappings: dict[str, dict[str, object]] = {}

    for col in factor_cols:
        values = list(pd.Series(df[col].dropna().unique()))
        if len(values) != 2:
            raise DOEAnalysisError(f"Factor '{col}' must have exactly two non-null levels.")

        numeric_values = pd.to_numeric(pd.Series(values), errors="coerce")
        is_minus_plus = prefer_existing_coding and set(numeric_values.dropna().astype(float)) == {-1.0, 1.0}

        if is_minus_plus and numeric_values.notna().all():
            mapping = {values[0]: float(values[0]), values[1]: float(values[1])}
        else:
            # Prefer common DOE labels before falling back to alphabetical sorting.
            normalized = {str(v).strip().lower(): v for v in values}
            low_aliases = ["low", "lo", "basso", "-", "minus", "min", "level_low"]
            high_aliases = ["high", "hi", "alto", "+", "plus", "max", "level_high"]
            low_value = next((normalized[a] for a in low_aliases if a in normalized), None)
            high_value = next((normalized[a] for a in high_aliases if a in normalized), None)
            if low_value is not None and high_value is not None and low_value != high_value:
                sorted_values = [low_value, high_value]
            else:
                try:
                    sorted_values = sorted(values)
                except TypeError:
                    sorted_values = sorted(values, key=lambda x: str(x))
            mapping = {sorted_values[0]: -1.0, sorted_values[1]: 1.0}

        safe_name = _safe_factor_name(col)
        encoded[safe_name] = df[col].map(mapping).astype(float)
        mappings[col] = {
            "encoded_column": safe_name,
            "low_level": next(k for k, v in mapping.items() if v == -1.0),
            "high_level": next(k for k, v in mapping.items() if v == 1.0),
            "mapping": mapping,
        }

    return encoded, mappings


def _safe_factor_name(col: str) -> str:
    name = "".join(ch if ch.isalnum() else "_" for ch in str(col)).strip("_")
    if not name:
        name = "factor"
    if name[0].isdigit():
        name = f"x_{name}"
    return name


def _response_and_encoded(
    df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
) -> tuple[pd.Series, pd.DataFrame, dict[str, dict[str, object]], pd.DataFrame]:
    if response_col not in df.columns:
        raise DOEAnalysisError("The selected response is not present in the dataset.")
    if not factor_cols:
        raise DOEAnalysisError("Select at least one DOE factor.")

    y = pd.to_numeric(df[response_col], errors="coerce")
    encoded, mappings = encode_two_level_factors(df, factor_cols)
    data = pd.concat([y.rename(response_col), encoded], axis=1).dropna()
    if data.shape[0] < 3:
        raise DOEAnalysisError("At least 3 complete observations are required to analyze the DOE.")
    return data[response_col], data[encoded.columns], mappings, data


def calculate_main_effects(df: pd.DataFrame, response_col: str, factor_cols: list[str]) -> pd.DataFrame:
    """Calculate main effects as mean(high) - mean(low)."""
    y, encoded, mappings, data = _response_and_encoded(df, response_col, factor_cols)
    rows = []
    for original_col, info in mappings.items():
        enc_col = info["encoded_column"]
        low_mean = data.loc[data[enc_col] == -1.0, response_col].mean()
        high_mean = data.loc[data[enc_col] == 1.0, response_col].mean()
        effect = high_mean - low_mean
        rows.append(
            {
                "factor": original_col,
                "low_level": info["low_level"],
                "high_level": info["high_level"],
                "mean_low": low_mean,
                "mean_high": high_mean,
                "effect": effect,
                "absolute_effect": abs(effect),
            }
        )
    out = pd.DataFrame(rows).sort_values("absolute_effect", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def calculate_two_factor_interactions(df: pd.DataFrame, response_col: str, factor_cols: list[str]) -> pd.DataFrame:
    """Estimate two-factor interaction effects using coded product columns."""
    y, encoded, mappings, data = _response_and_encoded(df, response_col, factor_cols)
    if len(factor_cols) < 2:
        raise DOEAnalysisError("At least two factors are required to estimate interactions.")

    rows = []
    safe_to_original = {info["encoded_column"]: original for original, info in mappings.items()}
    for a, b in combinations(encoded.columns, 2):
        product_col = encoded[a] * encoded[b]
        temp = pd.DataFrame({"y": y, "interaction": product_col}).dropna()
        low_mean = temp.loc[temp["interaction"] == -1.0, "y"].mean()
        high_mean = temp.loc[temp["interaction"] == 1.0, "y"].mean()
        effect = high_mean - low_mean
        rows.append(
            {
                "interaction": f"{safe_to_original[a]}:{safe_to_original[b]}",
                "factor_a": safe_to_original[a],
                "factor_b": safe_to_original[b],
                "mean_product_low": low_mean,
                "mean_product_high": high_mean,
                "effect": effect,
                "absolute_effect": abs(effect),
            }
        )
    out = pd.DataFrame(rows).sort_values("absolute_effect", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def build_doe_model_matrix(
    df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
    include_interactions: bool = True,
) -> tuple[pd.Series, pd.DataFrame, dict[str, str], dict[str, dict[str, object]]]:
    """Create y and X matrix for DOE OLS model."""
    y, encoded, mappings, data = _response_and_encoded(df, response_col, factor_cols)
    x = encoded.copy()
    term_labels = {info["encoded_column"]: original for original, info in mappings.items()}

    if include_interactions:
        for a, b in combinations(encoded.columns, 2):
            term = f"{a}__x__{b}"
            x[term] = encoded[a] * encoded[b]
            term_labels[term] = f"{term_labels[a]}:{term_labels[b]}"

    x = sm.add_constant(x, has_constant="add")
    term_labels["const"] = "Intercept"
    return y, x, term_labels, mappings


def fit_doe_linear_model(
    df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
    include_interactions: bool = True,
) -> dict[str, object]:
    """Fit an OLS DOE model on coded factors."""
    y, x, term_labels, mappings = build_doe_model_matrix(df, response_col, factor_cols, include_interactions)
    model = sm.OLS(y, x).fit()
    predictions = model.predict(x)
    residuals = y - predictions

    coef_rows = []
    conf = model.conf_int(alpha=0.05)
    for term in model.params.index:
        coef_rows.append(
            {
                "term": term_labels.get(term, term),
                "technical_term": term,
                "coefficient": model.params[term],
                "effect_equivalent": np.nan if term == "const" else 2 * model.params[term],
                "std_error": model.bse.get(term, np.nan),
                "t_value": model.tvalues.get(term, np.nan),
                "p_value": model.pvalues.get(term, np.nan),
                "ci_low": conf.loc[term, 0],
                "ci_high": conf.loc[term, 1],
            }
        )

    coef_table = pd.DataFrame(coef_rows)
    n_obs = int(model.nobs)
    n_parameters = int(len(model.params))
    residual_df = int(model.df_resid)
    saturated = residual_df <= 0

    diagnostics = {
        "n_observations": n_obs,
        "n_parameters": n_parameters,
        "residual_df": residual_df,
        "r_squared": float(model.rsquared) if np.isfinite(model.rsquared) else np.nan,
        "adjusted_r_squared": float(model.rsquared_adj) if np.isfinite(model.rsquared_adj) else np.nan,
        "rmse": float(np.sqrt(np.mean(np.square(residuals)))) if len(residuals) else np.nan,
        "saturated_or_no_error_df": saturated,
    }

    predictions_df = pd.DataFrame(
        {
            "observed": y,
            "predicted": predictions,
            "residual": residuals,
        }
    )

    return {
        "model": model,
        "coefficients": coef_table,
        "diagnostics": diagnostics,
        "predictions": predictions_df,
        "term_labels": term_labels,
        "mappings": mappings,
        "x_matrix": x,
        "y": y,
    }


def combined_effects_table(main_effects: pd.DataFrame, interactions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combine main and interaction effects for a single Pareto chart/table."""
    main = main_effects[["factor", "effect", "absolute_effect"]].rename(columns={"factor": "term"})
    main["type"] = "Main effect"
    if interactions is None or interactions.empty:
        combined = main
    else:
        inter = interactions[["interaction", "effect", "absolute_effect"]].rename(columns={"interaction": "term"})
        inter["type"] = "Interaction"
        combined = pd.concat([main, inter], ignore_index=True)
    combined = combined.sort_values("absolute_effect", ascending=False).reset_index(drop=True)
    combined.insert(0, "rank", range(1, len(combined) + 1))
    return combined


def optimize_doe_response(
    df: pd.DataFrame,
    response_col: str,
    factor_cols: list[str],
    objective: str = "maximize",
    target: float | None = None,
    include_interactions: bool = True,
) -> dict[str, pd.DataFrame]:
    """Return best observed and model-predicted DOE settings.

    objective: 'maximize', 'minimize', or 'target'.
    """
    if objective not in {"maximize", "minimize", "target"}:
        raise DOEAnalysisError("Objective must be 'maximize', 'minimize' or 'target'.")
    if objective == "target" and target is None:
        raise DOEAnalysisError("Enter a target for target optimization.")

    observed = df[factor_cols + [response_col]].dropna().copy()
    observed[response_col] = pd.to_numeric(observed[response_col], errors="coerce")
    observed = observed.dropna(subset=[response_col])

    if objective == "maximize":
        observed_ranked = observed.sort_values(response_col, ascending=False)
    elif objective == "minimize":
        observed_ranked = observed.sort_values(response_col, ascending=True)
    else:
        observed_ranked = observed.assign(distance_to_target=(observed[response_col] - float(target)).abs()).sort_values(
            "distance_to_target"
        )

    model_result = fit_doe_linear_model(df, response_col, factor_cols, include_interactions=include_interactions)
    mappings = model_result["mappings"]
    encoded_combinations = list(product([-1.0, 1.0], repeat=len(factor_cols)))
    pred_rows = []
    for levels in encoded_combinations:
        row = {}
        for original_col, level in zip(factor_cols, levels):
            info = mappings[original_col]
            row[original_col] = info["low_level"] if level == -1.0 else info["high_level"]
        pred_rows.append(row)
    grid = pd.DataFrame(pred_rows)
    _, x_grid, term_labels, _ = build_doe_model_matrix(grid.assign(**{response_col: 0.0}), response_col, factor_cols, include_interactions)
    grid["predicted_response"] = model_result["model"].predict(x_grid)

    if objective == "maximize":
        predicted_ranked = grid.sort_values("predicted_response", ascending=False)
    elif objective == "minimize":
        predicted_ranked = grid.sort_values("predicted_response", ascending=True)
    else:
        predicted_ranked = grid.assign(distance_to_target=(grid["predicted_response"] - float(target)).abs()).sort_values(
            "distance_to_target"
        )

    return {
        "best_observed": observed_ranked.reset_index(drop=True),
        "best_predicted": predicted_ranked.reset_index(drop=True),
    }


def interpret_doe_effects(main_effects: pd.DataFrame, interactions: pd.DataFrame | None = None) -> str:
    """Create a concise interpretation of DOE effect tables."""
    if main_effects.empty:
        return "No main effects were calculated."
    top = main_effects.iloc[0]
    msg = (
        f"The largest main effect in absolute value is '{top['factor']}' "
        f"with an estimated effect of {top['effect']:.4g}. "
        "The effect is calculated as the mean at the high level minus the mean at the low level."
    )
    if interactions is not None and not interactions.empty:
        top_i = interactions.iloc[0]
        msg += (
            f" The largest interaction in absolute value is '{top_i['interaction']}' "
            f"with an estimated effect of {top_i['effect']:.4g}."
        )
    msg += " Without sufficient replicates, these results should be read as effect screening, not as definitive inference."
    return msg
