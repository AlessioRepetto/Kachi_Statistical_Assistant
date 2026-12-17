from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.compared_numbers import apart


def _clean_numeric(series: pd.Series) -> pd.Series:
    """Return a numeric series without missing/infinite values."""
    x = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return x.astype(float)


def summarize_distribution(series: pd.Series) -> dict:
    """Summarize a numeric distribution."""
    x = _clean_numeric(series)
    if x.empty:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "max": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
        }

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    return {
        "n": int(x.count()),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else np.nan,
        "min": float(x.min()),
        "q1": float(q1),
        "q3": float(q3),
        "max": float(x.max()),
        "iqr": float(q3 - q1),
        "skewness": float(x.skew()) if len(x) > 2 else np.nan,
        "kurtosis": float(x.kurtosis()) if len(x) > 3 else np.nan,
    }


def run_shapiro_test(series: pd.Series, alpha: float = 0.05) -> dict:
    """Run Shapiro-Wilk normality test.

    SciPy recommends caution for p-values when n > 5000. For that case we test
    the first 5000 ordered non-missing values and return a warning.
    """
    x = _clean_numeric(series)
    if len(x) < 3:
        return {
            "test_name": "Shapiro-Wilk",
            "statistic": np.nan,
            "p_value": np.nan,
            "alpha": alpha,
            "decision": "Insufficient data",
            "warning": "At least 3 non-missing numeric observations are required.",
        }

    warning = None
    x_test = x
    if len(x) > 5000:
        x_test = x.iloc[:5000]
        warning = (
            "The sample contains more than 5000 observations. The Shapiro-Wilk p-value "
            "may be inaccurate; a subset of 5000 observations is used."
        )

    stat, p_value = stats.shapiro(x_test)
    decision = "Reject normality" if p_value < alpha else "Do not reject normality"
    return {
        "test_name": "Shapiro-Wilk",
        "statistic": float(stat),
        "p_value": float(p_value),
        "alpha": alpha,
        "decision": decision,
        "warning": warning,
    }


# Stephens' critical values for the normal case with estimated mean and variance
# (same table SciPy used for `critical_values`, removed in SciPy 1.19).
_ANDERSON_SIGNIFICANCE_PCT = np.array([15.0, 10.0, 5.0, 2.5, 1.0])
_ANDERSON_A_VALUES = np.array([0.561, 0.631, 0.752, 0.873, 1.035])


def _anderson_statistic(x: np.ndarray) -> float:
    """A-squared statistic; `method` is passed when SciPy supports it so no deprecation path is used."""
    if "method" in inspect.signature(stats.anderson).parameters:
        return float(stats.anderson(x, dist="norm", method="interpolate").statistic)
    return float(stats.anderson(x, dist="norm").statistic)


def run_anderson_test(series: pd.Series) -> pd.DataFrame:
    """Run Anderson-Darling normality test and return critical values."""
    x = _clean_numeric(series)
    if len(x) < 8:
        return pd.DataFrame()
    n = len(x)
    statistic = _anderson_statistic(np.asarray(x, dtype=float))
    critical_values = np.round(_ANDERSON_A_VALUES / (1.0 + 0.75 / n + 2.25 / n / n), 3)
    return pd.DataFrame(
        {
            "significance_level_pct": _ANDERSON_SIGNIFICANCE_PCT,
            "critical_value": critical_values,
            "statistic": statistic,
            "reject_normality": statistic > critical_values,
        }
    )


def interpret_normality_result(test_result: dict, summary: dict) -> str:
    """Create a concise business-friendly normality interpretation."""
    n = summary.get("n", 0)
    p = test_result.get("p_value", np.nan)
    alpha = test_result.get("alpha", 0.05)

    if n < 3 or np.isnan(p):
        return "There is not enough data to assess normality."

    parts = []
    shown, level = apart(p, alpha, 4)  # never two values that read the same with opposite decisions
    if p < alpha:
        parts.append(
            f"The Shapiro-Wilk test has p-value = {shown}, below alpha = {level}: "
            "the hypothesis of normality is rejected."
        )
    else:
        parts.append(
            f"The Shapiro-Wilk test has p-value = {shown}, not below alpha = {level}: "
            "there is not enough statistical evidence to reject normality."
        )

    if n > 300:
        parts.append(
            "With large samples, even small deviations from the normal can be significant; "
            "it is advisable to also look at the histogram and the Q-Q plot."
        )

    skew = summary.get("skewness", np.nan)
    if not np.isnan(skew) and abs(skew) > 1:
        direction = "positive" if skew > 0 else "negative"
        parts.append(f"The skewness is {direction} and fairly pronounced ({skew:.2f}).")

    return " ".join(parts)
