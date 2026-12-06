from __future__ import annotations

import numpy as np
import pandas as pd

from src.stats.hypothesis_tests import mean_confidence_interval, proportion_confidence_interval


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a descriptive summary for numeric columns, with the 95% interval of the mean (t) and, for a column
    holding only 0 and 1, the 95% interval of the share of 1 (Wilson)."""
    numeric_df = df.select_dtypes(include=np.number)

    rows = []
    for col in numeric_df.columns:
        s = numeric_df[col]
        non_missing = s.dropna()

        if non_missing.empty:
            rows.append(
                {
                    "column": col,
                    "count": 0,
                    "missing": int(s.isna().sum()),
                    "mean": np.nan,
                    "median": np.nan,
                    "std": np.nan,
                    "variance": np.nan,
                    "min": np.nan,
                    "q1": np.nan,
                    "q3": np.nan,
                    "max": np.nan,
                    "iqr": np.nan,
                    "skewness": np.nan,
                    "kurtosis": np.nan,
                    "mean_ci_low": np.nan,
                    "mean_ci_high": np.nan,
                    "share_ci_low": np.nan,
                    "share_ci_high": np.nan,
                }
            )
            continue

        q1 = non_missing.quantile(0.25)
        q3 = non_missing.quantile(0.75)
        mean_low, mean_high = mean_confidence_interval(non_missing)
        binary = bool(non_missing.isin([0, 1]).all())
        share_low, share_high = (proportion_confidence_interval(int(non_missing.sum()), int(non_missing.count()))
                                 if binary else (np.nan, np.nan))

        rows.append(
            {
                "column": col,
                "count": int(non_missing.count()),
                "missing": int(s.isna().sum()),
                "mean": float(non_missing.mean()),
                "median": float(non_missing.median()),
                "std": float(non_missing.std(ddof=1)) if len(non_missing) > 1 else np.nan,
                "variance": float(non_missing.var(ddof=1)) if len(non_missing) > 1 else np.nan,
                "min": float(non_missing.min()),
                "q1": float(q1),
                "q3": float(q3),
                "max": float(non_missing.max()),
                "iqr": float(q3 - q1),
                "skewness": float(non_missing.skew()) if len(non_missing) > 2 else np.nan,
                "kurtosis": float(non_missing.kurtosis()) if len(non_missing) > 3 else np.nan,
                "mean_ci_low": mean_low,
                "mean_ci_high": mean_high,
                "share_ci_low": share_low,
                "share_ci_high": share_high,
            }
        )

    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a descriptive summary for categorical-like columns."""
    categorical_cols = df.select_dtypes(exclude=np.number).columns
    rows = []

    for col in categorical_cols:
        s = df[col]
        non_missing = s.dropna()

        if non_missing.empty:
            top_category = None
            top_frequency = 0
            top_percentage = np.nan
        else:
            counts = non_missing.value_counts()
            top_category = counts.index[0]
            top_frequency = int(counts.iloc[0])
            top_percentage = float(top_frequency / len(non_missing) * 100)

        rows.append(
            {
                "column": col,
                "count": int(non_missing.count()),
                "missing": int(s.isna().sum()),
                "n_unique": int(non_missing.nunique()),
                "top_category": top_category,
                "top_frequency": top_frequency,
                "top_percentage": top_percentage,
            }
        )

    return pd.DataFrame(rows)


def grouped_numeric_summary(df: pd.DataFrame, numeric_col: str, group_col: str,
                            second_group_col: str | None = None) -> pd.DataFrame:
    """Summarize a numeric column by groups; with a second group column, by each combination of the two."""
    groups = [group_col] if second_group_col is None else [group_col, second_group_col]
    grouped = (
        df[[numeric_col, *groups]]
        .dropna()
        .groupby(groups if second_group_col is not None else group_col)[numeric_col]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )
    return grouped
