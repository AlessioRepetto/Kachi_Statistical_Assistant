"""Binary logistic regression with complete-case likelihood-ratio comparisons."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, stats
from scipy.optimize import linprog
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationError, PerfectSeparationWarning


VIF_LIMIT = 5
MODEL_COLUMN_LIMIT = 10
MAX_CATEGORY_LEVELS = 30
MAX_ENCODED_PREDICTORS = 30


class LogisticFitError(ValueError):
    def __init__(self, message: str, *, columns: tuple[str, ...] = (),
                 blocked_by_vif: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.columns = columns
        self.blocked_by_vif = blocked_by_vif


@dataclass
class LogisticData:
    frame: pd.DataFrame
    target: np.ndarray
    design: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    terms: dict[str, list[str]]
    encoding: list[dict[str, Any]]
    vif: list[dict[str, Any]]


def numeric_predictor(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _plain_level(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def binary_levels(series: pd.Series) -> list:
    """The two observed finite scalar labels of an outcome, in their original types."""
    levels = [_plain_level(value) for value in series.dropna().unique()]
    if len(levels) == 2 and all(
        type(level) in (str, bool, int, float)
        and (not isinstance(level, str) or level.strip())
        and (not isinstance(level, float) or np.isfinite(level))
        for level in levels
    ):
        return levels
    return []


def _same_level(left: Any, right: Any) -> bool:
    left, right = _plain_level(left), _plain_level(right)
    return (isinstance(left, bool) == isinstance(right, bool) and left == right)


def check_binary_outcome(series: pd.Series, event: Any) -> None:
    levels = binary_levels(series)
    if not levels:
        raise LogisticFitError(f"Response `{series.name}` must have exactly 2 observed outcome values.")
    if not any(_same_level(level, event) for level in levels):
        raise LogisticFitError(f"The event {event!r} is not a level of `{series.name}` with the same type.")


def complete_logistic_rows(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return data[columns].replace([np.inf, -np.inf], np.nan).dropna()


def prepare_logistic_data(data: pd.DataFrame, y_col: str, x_cols: list[str], event: Any) -> LogisticData:
    check_binary_outcome(data[y_col], event)
    columns = [y_col, *x_cols]
    if not 1 <= len(x_cols) <= MODEL_COLUMN_LIMIT or len(set(columns)) != len(columns):
        raise LogisticFitError(f"Choose 1 to {MODEL_COLUMN_LIMIT} distinct predictors, different from the response.")
    frame = complete_logistic_rows(data, columns).reset_index(drop=True)
    if frame.empty:
        raise LogisticFitError("There are no complete rows for " + ", ".join(f"`{column}`" for column in columns) + ".")
    target = frame[y_col].map(lambda value: _same_level(value, event)).to_numpy(dtype=float)
    if np.unique(target).size != 2:
        names = ", ".join(f"`{column}`" for column in x_cols)
        raise LogisticFitError(f"Only 1 outcome class remains in `{y_col}` on complete rows for {names}.")

    terms, encoding, parts = {}, [], []
    for column in x_cols:
        values = frame[column]
        levels = values.nunique()
        if levels < 2:
            raise LogisticFitError(f"Predictor `{column}` is constant on the complete rows.")
        if numeric_predictor(values):
            part = values.to_frame()
        else:
            if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.is_timedelta64_dtype(values):
                raise LogisticFitError(f"Predictor `{column}` must be numeric or categorical. Choose a derived column for dates.")
            if levels > MAX_CATEGORY_LEVELS:
                raise LogisticFitError(f"Predictor `{column}` has {levels} levels (maximum {MAX_CATEGORY_LEVELS}).")
            labels = values.astype(str)
            if labels.nunique() != levels:
                raise LogisticFitError(f"Levels of `{column}` become indistinguishable as text.")
            part = pd.get_dummies(labels, prefix=column, drop_first=True, dtype=float)
            encoding.append({"variable": column, "reference_level": min(labels),
                             "encoded_columns": part.columns.tolist()})
        terms[column] = part.columns.tolist()
        parts.append(part)

    predictors = pd.concat(parts, axis=1)
    if not predictors.columns.is_unique or "const" in predictors:
        raise LogisticFitError("Predictor names conflict after encoding or conflict with the intercept name `const`.")
    if predictors.shape[1] > MAX_ENCODED_PREDICTORS:
        raise LogisticFitError(f"The model has {predictors.shape[1]} encoded predictors (maximum {MAX_ENCODED_PREDICTORS}).")
    if len(frame) <= predictors.shape[1] + 1:
        raise LogisticFitError("There are insufficient complete observations for the encoded model.")

    values = predictors.to_numpy(dtype=float)
    centers = values.mean(axis=0)
    scales = values.std(axis=0)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise LogisticFitError("The scale of at least 1 predictor cannot be represented numerically.")
    standardized = (values - centers) / scales
    # Removing the means gives the same VIF as projecting each term on the others with an intercept.
    _, singular, directions = linalg.svd(standardized, full_matrices=False)
    tolerance = np.finfo(float).eps * max(standardized.shape) * singular[0]
    if singular[-1] <= tolerance:
        dependent = np.any(np.abs(directions[singular <= tolerance]) > np.sqrt(np.finfo(float).eps), axis=0)
        involved = tuple(column for column, names in terms.items()
                         if any(dependent[predictors.columns.get_loc(name)] for name in names))
        written = ", ".join(f"`{name}`" for name in involved)
        raise LogisticFitError(f"Perfectly collinear predictors on the complete rows: {written}.", columns=involved,
                               blocked_by_vif=involved)

    vif_values = np.maximum(1, len(frame) * ((directions.T / singular) ** 2).sum(axis=1))
    vif = [{"variable": term, "vif": float(value)} for term, value in zip(predictors.columns, vif_values)]
    blocked = tuple(row["variable"] for row in vif if row["vif"] >= VIF_LIMIT)
    if blocked:
        involved = tuple(column for column, names in terms.items() if any(name in blocked for name in names))
        written = ", ".join(f"`{name}`" for name in blocked)
        raise LogisticFitError(f"VIF is at least {VIF_LIMIT} for {written}.", columns=involved, blocked_by_vif=blocked)

    design = np.column_stack((np.ones(len(frame)), standardized))
    return LogisticData(frame, target, design, centers, scales, terms, encoding, vif)


def _separating_columns(data: LogisticData) -> tuple[str, ...]:
    """A separating direction gives every row a nonnegative signed margin and at least 1 a positive margin."""
    margins = data.design * (2 * data.target - 1)[:, None]
    optimum = linprog(-margins.mean(axis=0), A_ub=-margins, b_ub=np.zeros(len(margins)),
                      bounds=(-1, 1), method="highs-ds")
    if not optimum.success:
        raise LogisticFitError("The model could not be checked for separation.")
    # A numerical zero at the linear solver's default dual feasibility tolerance is no certificate.
    tolerance = 1e-7
    if -optimum.fun <= tolerance:
        return ()
    names = [name for terms in data.terms.values() for name in terms]
    included = {name for name, value in zip(names, optimum.x[1:]) if abs(value) > tolerance}
    return tuple(column for column, terms in data.terms.items() if included.intersection(terms))


def _fit(target: np.ndarray, design: np.ndarray, columns: tuple[str, ...]):
    shown = ", ".join(f"`{column}`" for column in columns)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationWarning)
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            model = sm.Logit(target, design).fit(disp=False)
        if not model.mle_retvals["converged"] or not np.isfinite(model.params).all() or not np.isfinite(model.llf):
            raise LogisticFitError(f"The logistic model did not converge for {shown}.", columns=columns)
        return model
    except (PerfectSeparationError, PerfectSeparationWarning) as exc:
        raise LogisticFitError(f"Perfect or quasi separation for predictors {shown}.", columns=columns) from exc
    except (ConvergenceWarning, RuntimeWarning, np.linalg.LinAlgError) as exc:
        raise LogisticFitError(f"The logistic model did not converge to a finite estimate for {shown}.", columns=columns) from exc


def _coefficients(data: LogisticData, model, alpha: float) -> list[dict[str, Any]]:
    # Map coefficients and covariance from the standardized scale back to the original units.
    unscale = np.diag([1.0, *(1 / data.scales)])
    unscale[0, 1:] = -data.centers / data.scales
    beta = unscale @ model.params
    standard_errors = np.sqrt(np.diag(unscale @ model.cov_params() @ unscale.T))
    z_values = beta / standard_errors
    half_width = stats.norm.isf(alpha / 2) * standard_errors
    with np.errstate(over="ignore", under="ignore"):
        odds = np.exp(np.column_stack((beta, beta - half_width, beta + half_width)))
    if not np.isfinite(z_values).all() or not np.isfinite(odds).all() or (odds <= 0).any():
        shown = ", ".join(f"`{column}`" for column in data.terms)
        raise LogisticFitError(f"Odds ratios or their intervals cannot be estimated as finite positive values for {shown}.")
    names = ["const", *(term for terms in data.terms.values() for term in terms)]
    return [{"term": term, "coefficient": float(coefficient), "std_error": float(se), "z": float(z),
             "p_value": float(2 * stats.norm.sf(abs(z))), "odds_ratio": float(ratio),
             "ci_low": float(low), "ci_high": float(high)}
            for term, coefficient, se, z, (ratio, low, high) in zip(names, beta, standard_errors, z_values, odds)]


def fit_logistic(data: LogisticData, alpha: float) -> tuple:
    separating = _separating_columns(data)
    if separating:
        shown = ", ".join(f"`{column}`" for column in separating)
        raise LogisticFitError(f"Perfect or quasi separation for predictors {shown}.", columns=separating)
    model = _fit(data.target, data.design, tuple(data.terms))
    return model, _coefficients(data, model, alpha)


def _event_shares(data: LogisticData, fitted: np.ndarray, column: str) -> list[dict[str, Any]]:
    values = data.frame[column]
    groups = values if numeric_predictor(values) else values.astype(str)
    if numeric_predictor(values) and values.nunique() > 10:
        groups = pd.qcut(values, 10, duplicates="drop")
    aggregates = (pd.DataFrame({"group": groups, "event": data.target, "fitted": fitted})
                  .groupby("group", observed=True, sort=True)
                  .agg(n=("event", "size"), observed_share=("event", "mean"), predicted_share=("fitted", "mean"))
                  .reset_index())
    aggregates["group"] = aggregates["group"].astype(str)
    return aggregates.to_dict("records")


def run_logistic_regression(data: pd.DataFrame, y_col: str, x_cols: list[str], event: Any,
                            alpha: float = 0.05) -> dict:
    prepared = prepare_logistic_data(data, y_col, x_cols, event)
    model, coefficients = fit_logistic(prepared, alpha)
    n = len(prepared.target)
    events = int(prepared.target.sum())
    p = events / n
    ll_null = events * np.log(p) + (n - events) * np.log1p(-p)
    ll_full = float(model.llf)
    lr = float(max(0, 2 * (ll_full - ll_null)))
    dof = prepared.design.shape[1] - 1
    metrics = {"n": n, "events": events, "non_events": n - events, "rows_excluded": len(data) - n,
               "llr_statistic": lr, "llr_dof": dof, "llr_p_value": float(stats.chi2.sf(lr, dof)),
               "mcfadden_r2": lr / (-2 * ll_null), "converged": True}

    columns = []
    offset = 1
    for column, terms in prepared.terms.items():
        size = len(terms)
        if size == dof:
            reduced_ll = ll_null
        else:
            reduced = np.delete(prepared.design, slice(offset, offset + size), axis=1)
            remaining = tuple(name for name in x_cols if name != column)
            reduced_ll = _fit(prepared.target, reduced, remaining).llf
        statistic = float(max(0, 2 * (ll_full - reduced_ll)))
        columns.append({"column": column, "lr_statistic": statistic, "dof": size,
                        "p_value": float(stats.chi2.sf(statistic, size)),
                        "mcfadden_r2_added": statistic / (-2 * ll_null)})
        offset += size

    return {"metrics": metrics, "coefficients": coefficients, "columns": columns, "encoding": prepared.encoding,
            "vif": prepared.vif, "event_shares": _event_shares(prepared, model.predict(), x_cols[0])}
