from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

from src.utils.compared_numbers import apart


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


def _alternative_to_scipy(alternative: str) -> str:
    mapping = {
        "Two-sided": "two-sided",
        "Greater": "greater",
        "Less": "less",
        "two-sided": "two-sided",
        "greater": "greater",
        "less": "less",
    }
    return mapping.get(alternative, "two-sided")


def _alternative_to_statsmodels(alternative: str) -> str:
    """statsmodels proportions_ztest names the one-sided alternatives 'larger' and 'smaller'."""
    return {"greater": "larger", "less": "smaller"}.get(alternative, alternative)


def mean_confidence_interval(x: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    x = _clean_numeric(x)
    if len(x) < 2:
        return (np.nan, np.nan)
    mean = x.mean()
    se = stats.sem(x)
    tcrit = stats.t.ppf((1 + confidence) / 2, df=len(x) - 1)
    return float(mean - tcrit * se), float(mean + tcrit * se)


def proportion_confidence_interval(successes: int, nobs: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson interval of a share (the application's method; the course's normal approximation fails near 0 and 1)."""
    low, high = proportion_confint(successes, nobs, alpha=1 - confidence, method="wilson")
    return float(low), float(high)


def difference_confidence_interval(x1: pd.Series, x2: pd.Series, equal_var: bool = False,
                                   confidence: float = 0.95) -> tuple[float, float]:
    """Interval of the difference of two means (first minus second): pooled standard deviation with n1 + n2 - 2
    degrees of freedom, or Welch's standard error with the Welch-Satterthwaite degrees of freedom."""
    n1, n2, v1, v2 = len(x1), len(x2), x1.var(ddof=1), x2.var(ddof=1)
    difference = float(x1.mean() - x2.mean())
    if equal_var:
        df = n1 + n2 - 2
        se = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df * (1 / n1 + 1 / n2))
    else:
        se = math.sqrt(v1 / n1 + v2 / n2)
        df = se ** 4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) if se > 0 else n1 + n2 - 2
    half = stats.t.ppf((1 + confidence) / 2, df=df) * se
    return difference - half, difference + half


def paired_difference_confidence_interval(before: pd.Series, after: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    pairs = pd.concat([before, after], axis=1).dropna()
    if len(pairs) < 2:
        return (np.nan, np.nan)
    diff = pairs.iloc[:, 1].astype(float) - pairs.iloc[:, 0].astype(float)
    return mean_confidence_interval(diff, confidence=confidence)


def one_sample_ttest(series: pd.Series, target: float, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    x = _clean_numeric(series)
    if len(x) < 2:
        raise ValueError("At least 2 non-missing numeric observations are required.")

    alt = _alternative_to_scipy(alternative)
    res = stats.ttest_1samp(x, popmean=target, alternative=alt)
    ci_low, ci_high = mean_confidence_interval(x, confidence=1 - alpha)
    std = x.std(ddof=1)
    cohen_d = (x.mean() - target) / std if std > 0 else np.nan

    return {
        "test_name": "One-sample t-test",
        "n": int(len(x)),
        "sample_mean": float(x.mean()),
        "sample_std": float(std),
        "target": float(target),
        "difference": float(x.mean() - target),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "alpha": alpha,
        "alternative": alt,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "cohen_d": float(cohen_d) if not np.isnan(cohen_d) else np.nan,
        "decision": "Reject H0" if res.pvalue < alpha else "Do not reject H0",
    }


def two_sample_ttest(
    data: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_a: object,
    group_b: object,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    equal_var: bool = False,
) -> dict:
    subset = data[[value_col, group_col]].dropna()
    x1 = _clean_numeric(subset.loc[subset[group_col] == group_a, value_col])
    x2 = _clean_numeric(subset.loc[subset[group_col] == group_b, value_col])
    if len(x1) < 2 or len(x2) < 2:
        raise ValueError("At least 2 numeric observations are required for each group.")

    alt = _alternative_to_scipy(alternative)
    test = stats.ttest_ind(x1, x2, equal_var=equal_var, alternative=alt)
    levene = stats.levene(x1, x2, center="median")
    pooled_sd = math.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x2) - 1) * x2.var(ddof=1)) / (len(x1) + len(x2) - 2))
    cohen_d = (x1.mean() - x2.mean()) / pooled_sd if pooled_sd > 0 else np.nan
    ci_low, ci_high = difference_confidence_interval(x1, x2, equal_var=equal_var, confidence=1 - alpha)

    return {
        "test_name": "Welch two-sample t-test" if not equal_var else "Two-sample t-test",
        "group_a": group_a,
        "group_b": group_b,
        "n_a": int(len(x1)),
        "n_b": int(len(x2)),
        "mean_a": float(x1.mean()),
        "mean_b": float(x2.mean()),
        "std_a": float(x1.std(ddof=1)),
        "std_b": float(x2.std(ddof=1)),
        "difference_mean_a_minus_b": float(x1.mean() - x2.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "alpha": alpha,
        "alternative": alt,
        "equal_var": equal_var,
        "levene_statistic": float(levene.statistic),
        "levene_p_value": float(levene.pvalue),
        "cohen_d": float(cohen_d) if not np.isnan(cohen_d) else np.nan,
        "decision": "Reject H0" if test.pvalue < alpha else "Do not reject H0",
    }


def paired_ttest(before: pd.Series, after: pd.Series, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    pairs = pd.concat([before, after], axis=1).dropna()
    if len(pairs) < 2:
        raise ValueError("At least 2 complete pairs are required.")
    x_before = pd.to_numeric(pairs.iloc[:, 0], errors="coerce")
    x_after = pd.to_numeric(pairs.iloc[:, 1], errors="coerce")
    valid = pd.concat([x_before, x_after], axis=1).dropna()
    x_before = valid.iloc[:, 0].astype(float)
    x_after = valid.iloc[:, 1].astype(float)
    if len(valid) < 2:
        raise ValueError("At least 2 complete numeric pairs are required.")

    alt = _alternative_to_scipy(alternative)
    res = stats.ttest_rel(x_after, x_before, alternative=alt)
    diff = x_after - x_before
    ci_low, ci_high = mean_confidence_interval(diff, confidence=1 - alpha)
    cohen_dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan

    return {
        "test_name": "Paired t-test",
        "n_pairs": int(len(diff)),
        "mean_before": float(x_before.mean()),
        "mean_after": float(x_after.mean()),
        "mean_difference_after_minus_before": float(diff.mean()),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "alpha": alpha,
        "alternative": alt,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "cohen_dz": float(cohen_dz) if not np.isnan(cohen_dz) else np.nan,
        "decision": "Reject H0" if res.pvalue < alpha else "Do not reject H0",
    }


def mann_whitney_test(data: pd.DataFrame, value_col: str, group_col: str, group_a: object, group_b: object, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    subset = data[[value_col, group_col]].dropna()
    x1 = _clean_numeric(subset.loc[subset[group_col] == group_a, value_col])
    x2 = _clean_numeric(subset.loc[subset[group_col] == group_b, value_col])
    if len(x1) < 1 or len(x2) < 1:
        raise ValueError("Observations are required in both groups.")
    alt = _alternative_to_scipy(alternative)
    res = stats.mannwhitneyu(x1, x2, alternative=alt)
    return {
        "test_name": "Mann-Whitney U test",
        "group_a": group_a,
        "group_b": group_b,
        "n_a": int(len(x1)),
        "n_b": int(len(x2)),
        "median_a": float(x1.median()),
        "median_b": float(x2.median()),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "alpha": alpha,
        "alternative": alt,
        "decision": "Reject H0" if res.pvalue < alpha else "Do not reject H0",
    }


def wilcoxon_test(before: pd.Series, after: pd.Series, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    pairs = pd.concat([before, after], axis=1).dropna()
    x_before = pd.to_numeric(pairs.iloc[:, 0], errors="coerce")
    x_after = pd.to_numeric(pairs.iloc[:, 1], errors="coerce")
    valid = pd.concat([x_before, x_after], axis=1).dropna()
    if len(valid) < 1:
        raise ValueError("Complete numeric pairs are required.")
    diff = valid.iloc[:, 1].astype(float) - valid.iloc[:, 0].astype(float)
    if (diff == 0).all():
        raise ValueError("All differences are equal to zero: Wilcoxon is not applicable.")
    alt = _alternative_to_scipy(alternative)
    res = stats.wilcoxon(diff, alternative=alt, zero_method="wilcox")
    return {
        "test_name": "Wilcoxon signed-rank test",
        "n_pairs": int(len(diff)),
        "median_difference_after_minus_before": float(diff.median()),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "alpha": alpha,
        "alternative": alt,
        "decision": "Reject H0" if res.pvalue < alpha else "Do not reject H0",
    }


def one_proportion_test(successes: int, nobs: int, target_prop: float, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    if nobs <= 0 or successes < 0 or successes > nobs:
        raise ValueError("Check the successes and the number of observations.")
    alt = _alternative_to_scipy(alternative)
    # Standard error under H0 (from the target), coherent with the Wilson interval below.
    stat, p_value = proportions_ztest(count=successes, nobs=nobs, value=target_prop, prop_var=target_prop,
                                      alternative=_alternative_to_statsmodels(alt))
    ci_low, ci_high = proportion_confidence_interval(successes, nobs, confidence=1 - alpha)
    observed = successes / nobs
    return {
        "test_name": "One proportion z-test",
        "successes": int(successes),
        "nobs": int(nobs),
        "observed_proportion": float(observed),
        "target_proportion": float(target_prop),
        "difference": float(observed - target_prop),
        "statistic": float(stat),
        "p_value": float(p_value),
        "alpha": alpha,
        "alternative": alt,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "decision": "Reject H0" if p_value < alpha else "Do not reject H0",
    }


def two_proportion_test(successes_a: int, nobs_a: int, successes_b: int, nobs_b: int, alpha: float = 0.05, alternative: str = "two-sided") -> dict:
    if min(nobs_a, nobs_b) <= 0 or successes_a < 0 or successes_b < 0 or successes_a > nobs_a or successes_b > nobs_b:
        raise ValueError("Check the successes and the sample sizes of the two groups.")
    alt = _alternative_to_scipy(alternative)
    stat, p_value = proportions_ztest(count=np.array([successes_a, successes_b]), nobs=np.array([nobs_a, nobs_b]),
                                      alternative=_alternative_to_statsmodels(alt))
    p_a = successes_a / nobs_a
    p_b = successes_b / nobs_b
    # Interval of the difference with the unpooled standard error (course 03a, 7.3); the test pools under H0.
    half = stats.norm.ppf(1 - alpha / 2) * math.sqrt(p_a * (1 - p_a) / nobs_a + p_b * (1 - p_b) / nobs_b)
    return {
        "test_name": "Two proportion z-test",
        "successes_a": int(successes_a),
        "nobs_a": int(nobs_a),
        "successes_b": int(successes_b),
        "nobs_b": int(nobs_b),
        "proportion_a": float(p_a),
        "proportion_b": float(p_b),
        "difference_a_minus_b": float(p_a - p_b),
        "ci_low": float(p_a - p_b - half),
        "ci_high": float(p_a - p_b + half),
        "statistic": float(stat),
        "p_value": float(p_value),
        "alpha": alpha,
        "alternative": alt,
        "decision": "Reject H0" if p_value < alpha else "Do not reject H0",
    }


def chi_square_category(series: pd.Series) -> bool:
    """Categorical values, booleans and numeric binary codes can define contingency table levels."""
    dtype = series.dtype
    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        return False
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
        return series.replace([np.inf, -np.inf], np.nan).nunique() <= 2
    return True


def chi_square_counts(data: pd.DataFrame, row_col: str, col_col: str, max_levels: int = 30) -> pd.DataFrame:
    if row_col == col_col:
        raise ValueError("Choose a different column for each axis of the table.")
    for column in (row_col, col_col):
        if not chi_square_category(data[column]):
            raise ValueError(f"Column `{column}` must be categorical, boolean or a numeric binary code.")
    pairs = data[[row_col, col_col]].replace([np.inf, -np.inf], np.nan).dropna()
    labels = pairs.astype(str)
    for column in (row_col, col_col):
        levels = pairs[column].nunique()
        if not 2 <= levels <= max_levels:
            raise ValueError(f"Column `{column}` must have 2 to {max_levels} observed levels on complete rows (found {levels}).")
        if labels[column].nunique() != levels:
            raise ValueError(f"Levels of `{column}` become indistinguishable as text.")
    return pd.crosstab(labels[row_col], labels[col_col])


def chi_square_levels(data: pd.DataFrame, row_col: str, col_col: str) -> dict[str, dict]:
    """For each column of the table, the original value (with its own type) behind every label of `chi_square_counts`,
    from the same complete pairs and the same conversion to text."""
    pairs = data[[row_col, col_col]].replace([np.inf, -np.inf], np.nan).dropna()
    out = {}
    for column in (row_col, col_col):
        labels = pairs[column].astype(str)
        first = ~labels.duplicated()
        out[column] = {label: value.item() if hasattr(value, "item") else value
                       for label, value in zip(labels[first], pairs[column][first])}
    return out


def chi_square_sparse(min_expected: float, share_cells_expected_below_5: float) -> bool:
    """Expected counts too small for the chi-square approximation to be relied on."""
    return min_expected < 1 or share_cells_expected_below_5 > 0.20


def chi_square_test(data: pd.DataFrame, row_col: str, col_col: str, alpha: float = 0.05) -> dict:
    observed = chi_square_counts(data, row_col, col_col)
    values = observed.to_numpy()
    n = int(values.sum())
    statistic, p_value, dof, expected = stats.chi2_contingency(values, correction=False)
    row_share = values.sum(axis=1, keepdims=True) / n
    col_share = values.sum(axis=0, keepdims=True) / n
    residuals = (values - expected) / np.sqrt(expected * (1 - row_share) * (1 - col_share))
    shares = values / values.sum(axis=0, keepdims=True)
    min_expected = float(expected.min())
    below_5 = float((expected < 5).mean())
    cramers_v = math.sqrt(statistic / (n * (min(values.shape) - 1)))
    # A perfectly associated table can round slightly above the mathematical bound.
    if 1.0 < cramers_v <= 1.0 + 8 * math.ulp(1.0):
        cramers_v = 1.0
    metrics = {"chi2": float(statistic), "dof": int(dof), "p_value": float(p_value),
               "cramers_v": cramers_v, "n": n,
               "rows_excluded_missing": len(data) - n, "min_expected": min_expected,
               "share_cells_expected_below_5": below_5,
               "decision": "Reject independence" if p_value < alpha else "Do not reject independence"}
    tables = {
        name: [{"row_level": row, "col_level": col, value_name: matrix[i, j].item()}
               for i, row in enumerate(observed.index) for j, col in enumerate(observed.columns)]
        for name, value_name, matrix in (("observed", "count", values), ("expected", "count", expected),
                                         ("residuals", "adjusted_residual", residuals), ("column_shares", "share", shares))
    }
    return {"metrics": metrics, "tables": tables, "sparse": chi_square_sparse(min_expected, below_5)}


def result_to_dataframe(result: dict) -> pd.DataFrame:
    """Convert a flat result dictionary to a two-column dataframe for display."""
    return pd.DataFrame([{"metric": key, "value": value} for key, value in result.items()])


def interpret_test_result(result: dict, context: str | None = None) -> str:
    """Create a concise interpretation from a test result dictionary."""
    p = result.get("p_value", np.nan)
    alpha = result.get("alpha", 0.05)
    decision = result.get("decision", "")
    test_name = result.get("test_name", "Statistical test")

    if np.isnan(p):
        return "The test did not produce an interpretable p-value. Check the data and assumptions."

    conclusion = (
        "the null hypothesis is rejected" if p < alpha else "the null hypothesis is not rejected"
    )
    shown, level = apart(p, alpha, 4)  # never two values that read the same with opposite decisions
    text = f"{test_name}: p-value = {shown}. With alpha = {level}, {conclusion}."

    if context:
        text += f" {context}"
    elif p < alpha:
        text += " The result suggests a statistically significant difference, to be interpreted together with effect size and practical relevance."
    else:
        text += " The result does not provide sufficient statistical evidence of a difference, but this does not prove that the groups are equivalent."

    return text
