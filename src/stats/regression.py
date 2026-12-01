from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def calculate_correlation_matrix(data: pd.DataFrame, columns: list[str], method: str = "pearson") -> dict:
    if len(columns) < 2:
        raise ValueError("Select at least two numeric columns.")
    df = data[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 3:
        raise ValueError("At least 3 complete observations are required.")
    corr = df.corr(method=method)

    pvals = pd.DataFrame(np.nan, index=columns, columns=columns)
    for c1 in columns:
        for c2 in columns:
            if c1 == c2:
                pvals.loc[c1, c2] = 0.0
                continue
            x = df[c1]
            y = df[c2]
            if method == "pearson":
                _, p = stats.pearsonr(x, y)
            elif method == "spearman":
                _, p = stats.spearmanr(x, y)
            else:
                _, p = stats.kendalltau(x, y)
            pvals.loc[c1, c2] = p
    return {"correlation": corr, "p_values": pvals, "n": int(len(df)), "method": method}


def run_simple_linear_regression(data: pd.DataFrame, y_col: str, x_col: str, alpha: float = 0.05) -> dict:
    df = data[[y_col, x_col]].copy()
    df[y_col] = _clean_numeric(df[y_col])
    df[x_col] = _clean_numeric(df[x_col])
    df = df.dropna()
    if len(df) < 3:
        raise ValueError("At least 3 complete observations are required.")
    if df[x_col].nunique() < 2:
        raise ValueError("Variable X must have at least two distinct values.")

    X = sm.add_constant(df[[x_col]].astype(float), has_constant="add")
    y = df[y_col].astype(float)
    model = sm.OLS(y, X).fit()
    pred = model.predict(X)

    coef_table = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.values,
        "std_error": model.bse.values,
        "t_value": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_low": model.conf_int(alpha=alpha)[0].values,
        "ci_high": model.conf_int(alpha=alpha)[1].values,
    })
    metrics = {
        "n": int(len(df)),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "alpha": alpha,
    }
    return {
        "model_name": "Simple linear regression",
        "y_col": y_col,
        "x_cols": [x_col],
        "prepared_data": df,
        "design_matrix": X,
        "target": y,
        "predictions": pd.Series(pred, index=df.index, name="predicted"),
        "residuals": pd.Series(model.resid, index=df.index, name="residuals"),
        "model": model,
        "coef_table": coef_table,
        "metrics": metrics,
    }


def prepare_multiple_regression_data(data: pd.DataFrame, y_col: str, x_cols: list[str]) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    if not x_cols:
        raise ValueError("Select at least one X variable.")
    if y_col in x_cols:
        raise ValueError("The response variable Y cannot also be among the Xs.")
    df = data[[y_col] + x_cols].copy().dropna()
    df[y_col] = _clean_numeric(df[y_col])
    df = df.dropna(subset=[y_col])
    if len(df) < 5:
        raise ValueError("At least 5 complete observations are required for a minimal multiple regression.")

    y = df[y_col].astype(float)
    X_raw = df[x_cols].copy()
    numeric_cols = X_raw.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in x_cols if c not in numeric_cols]

    X_parts = []
    if numeric_cols:
        X_parts.append(X_raw[numeric_cols].apply(pd.to_numeric, errors="coerce"))
    if categorical_cols:
        dummies = pd.get_dummies(X_raw[categorical_cols].astype(str), drop_first=True, dtype=float)
        X_parts.append(dummies)
    X = pd.concat(X_parts, axis=1) if X_parts else pd.DataFrame(index=df.index)
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    valid = pd.concat([y, X], axis=1).dropna()
    y = valid[y_col].astype(float)
    X = valid.drop(columns=[y_col]).astype(float)
    if X.empty:
        raise ValueError("No valid X variable after data preparation.")
    if len(y) <= X.shape[1] + 1:
        raise ValueError("Insufficient observations relative to the number of predictors after encoding.")
    X = sm.add_constant(X, has_constant="add")
    return y, X, df.loc[y.index]


def calculate_vif(X: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in X.columns if c != "const"]
    if len(cols) < 2:
        return pd.DataFrame({"variable": cols, "vif": [np.nan] * len(cols)})
    X_no_const = X[cols].astype(float)
    vif_rows = []
    for idx, col in enumerate(X_no_const.columns):
        try:
            vif = variance_inflation_factor(X_no_const.values, idx)
        except Exception:
            vif = np.nan
        vif_rows.append({"variable": col, "vif": float(vif) if pd.notna(vif) else np.nan})
    return pd.DataFrame(vif_rows)


def run_multiple_linear_regression(data: pd.DataFrame, y_col: str, x_cols: list[str], alpha: float = 0.05) -> dict:
    y, X, prepared = prepare_multiple_regression_data(data, y_col, x_cols)
    model = sm.OLS(y, X).fit()
    pred = model.predict(X)

    conf = model.conf_int(alpha=alpha)
    coef_table = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.values,
        "std_error": model.bse.values,
        "t_value": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_low": conf[0].values,
        "ci_high": conf[1].values,
    })
    metrics = {
        "n": int(len(y)),
        "n_predictors_after_encoding": int(X.shape[1] - 1 if "const" in X.columns else X.shape[1]),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "alpha": alpha,
    }
    return {
        "model_name": "Multiple linear regression",
        "y_col": y_col,
        "x_cols": x_cols,
        "prepared_data": prepared,
        "design_matrix": X,
        "target": y,
        "predictions": pd.Series(pred, index=y.index, name="predicted"),
        "residuals": pd.Series(model.resid, index=y.index, name="residuals"),
        "model": model,
        "coef_table": coef_table,
        "metrics": metrics,
        "vif_table": calculate_vif(X),
    }


def metrics_to_dataframe(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame([metrics]).T.reset_index().rename(columns={"index": "metric", 0: "value"})


def interpret_regression_result(result: dict) -> str:
    metrics = result["metrics"]
    coef = result["coef_table"].copy()
    alpha = metrics.get("alpha", 0.05)
    significant = coef[(coef["term"] != "const") & (coef["p_value"] < alpha)]["term"].tolist()
    base = (
        f"The model has R²={metrics['r_squared']:.3f} and adjusted R²={metrics['adj_r_squared']:.3f}. "
        f"The mean absolute error is MAE={metrics['mae']:.3g} and RMSE={metrics['rmse']:.3g}. "
    )
    if significant:
        base += "Predictors statistically significant at the selected alpha level: " + ", ".join(map(str, significant)) + ". "
    else:
        base += "No predictor is statistically significant at the selected alpha level. "
    base += "The regression indicates associations conditional on the model and does not demonstrate causality. Always check residuals, outliers and collinearity."
    return base
