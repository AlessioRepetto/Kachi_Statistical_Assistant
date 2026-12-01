from __future__ import annotations

from io import BytesIO, StringIO
from typing import Optional

import pandas as pd

from src.data.dates import AUTO, DateColumnReport, recognise_date_columns


SUPPORTED_EXCEL_EXTENSIONS = {".xlsx", ".xls"}
SUPPORTED_CSV_EXTENSIONS = {".csv"}


def load_csv_file(
    uploaded_file,
    sep: str = ",",
    decimal: str = ".",
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load a CSV file uploaded through Streamlit."""
    try:
        return pd.read_csv(uploaded_file, sep=sep, decimal=decimal, encoding=encoding)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, sep=sep, decimal=decimal, encoding="latin-1")


def get_excel_sheet_names(uploaded_file) -> list[str]:
    """Return sheet names from an Excel file uploaded through Streamlit."""
    uploaded_file.seek(0)
    excel_file = pd.ExcelFile(uploaded_file)
    return excel_file.sheet_names


def load_excel_file(
    uploaded_file,
    sheet_name: str | int = 0,
    header: int = 0,
) -> pd.DataFrame:
    """Load an Excel file uploaded through Streamlit."""
    uploaded_file.seek(0)
    return pd.read_excel(uploaded_file, sheet_name=sheet_name, header=header)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with simple, stripped, non-empty column names."""
    cleaned = df.copy()
    new_columns = []

    for i, col in enumerate(cleaned.columns):
        name = str(col).strip()
        if name == "" or name.lower().startswith("unnamed"):
            name = f"column_{i + 1}"
        new_columns.append(name)

    # Ensure uniqueness while preserving readability.
    seen: dict[str, int] = {}
    unique_columns = []
    for col in new_columns:
        if col not in seen:
            seen[col] = 0
            unique_columns.append(col)
        else:
            seen[col] += 1
            unique_columns.append(f"{col}_{seen[col]}")

    cleaned.columns = unique_columns
    return cleaned


def convert_object_columns(df: pd.DataFrame, *, date_format: str = AUTO, ambiguous: str = "keep_text",
                           derived=(), choices=None) -> pd.DataFrame:
    """Try to convert object columns to numeric when clearly possible, and to dates when one format reads them all."""
    return convert_object_columns_with_report(df, date_format=date_format, ambiguous=ambiguous, derived=derived,
                                              choices=choices)[0]


def convert_object_columns_with_report(df: pd.DataFrame, *, date_format: str = AUTO, ambiguous: str = "keep_text",
                                       derived=(), choices=None) -> tuple[pd.DataFrame, list[DateColumnReport]]:
    """The conversion above with the report of the date recognition (`src/data/dates.py`)."""
    converted = df.copy()
    still_text = []

    for col in converted.select_dtypes(include=["object", "string"]).columns:
        original = converted[col]

        numeric_candidate = pd.to_numeric(original, errors="coerce")
        numeric_share = numeric_candidate.notna().mean()

        if numeric_share > 0.95:
            converted[col] = numeric_candidate
            continue

        still_text.append(col)

    return recognise_date_columns(converted, columns=still_text, date_format=date_format, ambiguous=ambiguous,
                                  derived=derived, choices=choices)
