from __future__ import annotations

import numpy as np
import pandas as pd


def infer_column_types(df: pd.DataFrame) -> pd.DataFrame:
    """Infer broad column types useful for the app UI."""
    rows = []

    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)

        if pd.api.types.is_bool_dtype(series):
            inferred = "boolean"
        elif pd.api.types.is_numeric_dtype(series):
            inferred = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            inferred = "datetime"
        else:
            inferred = "categorical"

        rows.append(
            {
                "column": col,
                "dtype": dtype,
                "inferred_type": inferred,
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_pct": float(series.isna().mean() * 100),
                "unique_values": int(series.nunique(dropna=True)),
            }
        )

    return pd.DataFrame(rows)


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing values by column."""
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing": [int(df[col].isna().sum()) for col in df.columns],
            "missing_pct": [float(df[col].isna().mean() * 100) for col in df.columns],
        }
    )
    return summary.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def detect_duplicate_rows(df: pd.DataFrame) -> dict:
    """Return duplicate row count and percentage."""
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = float(duplicate_count / len(df) * 100) if len(df) else 0.0
    return {"duplicate_rows": duplicate_count, "duplicate_pct": duplicate_pct}


def detect_constant_columns(df: pd.DataFrame) -> list[str]:
    """Return columns with one or zero distinct non-null values."""
    return [col for col in df.columns if df[col].nunique(dropna=True) <= 1]


def detect_quasi_constant_columns(df: pd.DataFrame, threshold: float = 0.98) -> list[dict]:
    """Detect columns where the most frequent value dominates."""
    results = []

    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue

        top_freq = series.value_counts(normalize=True).iloc[0]
        if top_freq >= threshold:
            results.append(
                {
                    "column": col,
                    "top_value_share": float(top_freq * 100),
                    "threshold_pct": threshold * 100,
                }
            )

    return results


def detect_iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Detect potential outliers in numeric columns using the IQR rule."""
    rows = []
    numeric_cols = df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())

        rows.append(
            {
                "column": col,
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "lower_limit": float(lower),
                "upper_limit": float(upper),
                "outlier_count": outlier_count,
                "outlier_pct": float(outlier_count / len(series) * 100),
            }
        )

    return pd.DataFrame(rows)


def generate_data_quality_messages(df: pd.DataFrame) -> list[str]:
    """Generate simple data quality messages for the user."""
    messages = []

    if df.empty:
        return ["The dataset is empty."]

    missing_summary = summarize_missing_values(df)
    high_missing = missing_summary[missing_summary["missing_pct"] >= 20]
    if not high_missing.empty:
        cols = ", ".join(high_missing["column"].head(5).astype(str))
        messages.append(
            f"Some columns have at least 20% missing values: {cols}."
        )

    duplicate_info = detect_duplicate_rows(df)
    if duplicate_info["duplicate_rows"] > 0:
        messages.append(
            f"There are {duplicate_info['duplicate_rows']} duplicate rows "
            f"({duplicate_info['duplicate_pct']:.1f}%)."
        )

    constant_cols = detect_constant_columns(df)
    if constant_cols:
        messages.append(
            "There are constant or empty columns: " + ", ".join(constant_cols[:5]) + "."
        )

    quasi_constant = detect_quasi_constant_columns(df)
    if quasi_constant:
        cols = ", ".join(item["column"] for item in quasi_constant[:5])
        messages.append(
            f"Some columns are quasi-constant and may be of little information: {cols}."
        )

    if not messages:
        messages.append("No evident data quality problems emerged in the initial profiling.")

    return messages
