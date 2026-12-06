from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.data.profiling import (
    detect_constant_columns,
    detect_duplicate_rows,
    detect_iqr_outliers,
    detect_quasi_constant_columns,
    generate_data_quality_messages,
    infer_column_types,
    summarize_missing_values,
)
from src.eda.descriptive import categorical_summary, grouped_numeric_summary, numeric_summary


def numeric_summary_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Summarize every numeric column in a validated user-provided dataset.

    Use this tool for descriptive statistics only after validation confirms a
    non-empty DataFrame with at least one usable numeric column. It requires no
    column parameter and does not summarize categorical columns, compare groups,
    infer causes, or alter missing observations. The dataset is expected to have
    rows as observations and named columns as variables.

    The tool calls the existing deterministic `numeric_summary` function and
    returns a serializable result with one summary-table record per numeric column,
    including the 95% interval of the mean (t) and, for a column holding only 0 and 1,
    the 95% interval of the share of 1 (Wilson; empty for the other columns).
    """
    summary = numeric_summary(data)
    interpretation = (
        f"Descriptive summary calculated for {len(summary)} numeric columns. "
        "Missing values remain excluded from the calculations and are reported in the table."
    )
    return AgentToolResult(
        capability_id="numeric_summary",
        key_metrics={"row_count": int(len(data)), "numeric_column_count": int(len(summary))},
        tables_as_records={"numeric_summary": frame_records(summary)},
        deterministic_interpretation=interpretation,
    )


def data_quality_profile_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Profile the quality of the whole validated user-provided dataset.

    Use this tool when the request concerns data quality: inferred column types,
    missing values, duplicate rows, constant and quasi-constant columns. It takes
    no parameters and reads all columns of a non-empty DataFrame with unique column
    names. It does not repair, impute, delete or convert any observation, and it
    does not judge whether the data are suitable for a specific statistical method.

    It calls the existing deterministic profiling functions (the same ones as the
    Data Overview page) and returns counts, per-column tables and the existing
    quality messages. Percentages are computed on the number of dataset rows.
    """
    types = infer_column_types(data)
    missing = summarize_missing_values(data)
    duplicates = detect_duplicate_rows(data)
    constant = detect_constant_columns(data)
    quasi_constant = detect_quasi_constant_columns(data)
    messages = generate_data_quality_messages(data)
    metrics = {
        "row_count": int(len(data)),
        "column_count": int(len(data.columns)),
        "duplicate_rows": duplicates["duplicate_rows"],
        "duplicate_pct": duplicates["duplicate_pct"],
        "columns_with_missing": int((missing["missing"] > 0).sum()),
        "constant_column_count": len(constant),
        "quasi_constant_column_count": len(quasi_constant),
    }
    interpretation = (
        f"Quality profile on {metrics['row_count']} rows and {metrics['column_count']} columns "
        "(percentages are calculated on the number of rows). " + " ".join(messages)
    )
    return AgentToolResult(
        capability_id="data_quality_profile",
        key_metrics=json_safe(metrics),
        tables_as_records={
            "column_types": frame_records(types),
            "missing_values": frame_records(missing),
            "quality_messages": [{"message": message} for message in messages],
            "constant_columns": [{"column": str(column)} for column in constant],
            "quasi_constant_columns": json_safe(quasi_constant),
        },
        deterministic_interpretation=interpretation,
    )


def categorical_summary_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Summarize the non-numeric columns of a validated user-provided dataset.

    Use this tool for descriptive statistics of categorical-like columns (text,
    categories, booleans, dates): count, missing values, number of distinct values
    and the most frequent category. It takes no parameters; a request that names
    columns is applied as a local projection of those non-numeric columns. It does
    not summarize numeric columns, compare groups, test hypotheses or modify values.

    It calls the existing deterministic `categorical_summary` function and returns
    one table record per column. Missing values are excluded from the percentages.
    """
    summary = categorical_summary(data)
    interpretation = (
        f"Descriptive summary of {len(summary)} non-numeric columns: for each one the count, "
        "missing values, number of distinct values and most frequent category are reported. "
        "Missing values are excluded from the percentages."
    )
    return AgentToolResult(
        capability_id="categorical_summary",
        key_metrics={"row_count": int(len(data)), "categorical_column_count": int(len(summary))},
        tables_as_records={"categorical_summary": frame_records(summary)},
        deterministic_interpretation=interpretation,
    )


def grouped_numeric_summary_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Summarize one numeric column separately for each level of a grouping column.

    Use this tool for descriptive statistics by group. Required inputs are
    `numeric_col` (a numeric column) and `group_col` (a different column whose
    values define the groups); both must be named by the user. Rows with a missing
    value in either column are excluded and the exclusion is reported. It is not a
    hypothesis test and does not compare the groups statistically.

    With `label_col` and `counted_label` it runs, through `src/agent/counted_label.py`, on the rows of that
    column whose value is the label the user named (the number and the share of those rows for each group); the result also
    gives the label, its rows and the table `label_counts`.

    With `group_col_2` (optional, a third different column) the table has one row for each combination of the
    two group columns that occurs in the data, for example each line within each shift; a combination with no
    valid row is absent from the table.

    It calls the existing deterministic `grouped_numeric_summary` function and
    returns count, mean, median, standard deviation, minimum and maximum per group.
    """
    numeric_col, group_col, second = arguments["numeric_col"], arguments["group_col"], arguments.get("group_col_2")
    groups = [group_col] if second is None else [group_col, second]
    grouped = grouped_numeric_summary(data, numeric_col, group_col, second)
    used = int(data[[numeric_col, *groups]].dropna().shape[0])
    excluded = int(len(data) - used)
    by = f"'{group_col}'" if second is None else f"'{group_col}' and '{second}'"
    interpretation = (
        f"Statistics of '{numeric_col}' by {by}: {len(grouped)} groups calculated on {used} valid rows"
        f" ({excluded} rows excluded because of missing values). The summary is descriptive and does not statistically compare the groups."
    )
    return AgentToolResult(
        capability_id="grouped_numeric_summary",
        key_metrics={"rows_used": used, "rows_excluded": excluded, "group_count": int(len(grouped))},
        tables_as_records={"grouped_summary": frame_records(grouped)},
        deterministic_interpretation=interpretation,
    )


def iqr_outliers_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Count potential outliers per numeric column with the IQR rule (1.5 x IQR).

    Use this tool when the request concerns unusual or extreme values of numeric
    columns. It takes no parameters and checks every numeric column of the validated
    dataset; a request that names columns is applied as a local projection of those
    numeric columns. Observations are never deleted or corrected. The existing
    implementation returns thresholds and counts per column: it does NOT identify
    which rows are anomalous and does not establish why a value is extreme.

    It calls the existing deterministic `detect_iqr_outliers` function and returns
    one record per column with Q1, Q3, IQR, limits, outlier count and percentage
    (computed on the non-missing values of that column).
    """
    table = detect_iqr_outliers(data)
    flagged = table[table["outlier_count"] > 0]
    total = int(table["outlier_count"].sum())
    if flagged.empty:
        detail = "no column has values beyond the thresholds"
    else:
        detail = "; ".join(f"{row.column}: {int(row.outlier_count)} values ({row.outlier_pct:.1f}%)"
                           for row in flagged.itertuples())
    interpretation = (
        f"IQR rule (thresholds Q1 − 1.5·IQR and Q3 + 1.5·IQR) on {len(table)} numeric columns: {detail}. "
        "The result reports thresholds and counts per column, not the rows involved; a value outside the thresholds "
        "is not automatically an error and its cause must be investigated."
    )
    return AgentToolResult(
        capability_id="iqr_outliers",
        key_metrics={"columns_checked": int(len(table)), "columns_with_outliers": int(len(flagged)),
                     "total_outliers_flagged": total},
        tables_as_records={"iqr_outliers": frame_records(table)},
        deterministic_interpretation=interpretation,
    )
