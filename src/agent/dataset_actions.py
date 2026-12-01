"""Dataset loading and preparation reused from the Data Upload workflow, with the changes declared explicitly."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from src.data.dates import AUTO, ColumnChoice, DateColumnReport, date_report_lines, recognise_date_columns
from src.data.loading import (
    SUPPORTED_CSV_EXTENSIONS,
    SUPPORTED_EXCEL_EXTENSIONS,
    clean_column_names,
    convert_object_columns_with_report,
    get_excel_sheet_names,
    load_csv_file,
    load_excel_file,
)


SUPPORTED_EXTENSIONS = tuple(sorted(SUPPORTED_CSV_EXTENSIONS | SUPPORTED_EXCEL_EXTENSIONS))
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
DATE_OPTIONS_HINT = ("Dates are read with the initial options; to choose the date format or the order of an ambiguous "
                     "day and month, upload the file in the “Dataset” panel.")


def file_kind(file_name: str) -> str | None:
    lowered = file_name.lower()
    if any(lowered.endswith(extension) for extension in SUPPORTED_CSV_EXTENSIONS):
        return "csv"
    if any(lowered.endswith(extension) for extension in SUPPORTED_EXCEL_EXTENSIONS):
        return "excel"
    return None


def excel_sheets(uploaded_file) -> list[str]:
    return get_excel_sheet_names(uploaded_file)


def read_uploaded_dataset(uploaded_file, *, sep: str = ",", decimal: str = ".", encoding: str = "utf-8",
                          sheet_name: str | int = 0, header: int = 0) -> pd.DataFrame:
    """Parse a CSV/XLSX/XLS upload with the existing loaders only (no second parsing logic)."""
    kind = file_kind(uploaded_file.name)
    if kind == "csv":
        return load_csv_file(uploaded_file, sep=sep, decimal=decimal, encoding=encoding)
    if kind == "excel":
        return load_excel_file(uploaded_file, sheet_name=sheet_name, header=int(header))
    raise ValueError("Unsupported format: CSV, XLSX and XLS are allowed.")


def describe_preparation(original: pd.DataFrame, prepared: pd.DataFrame) -> dict[str, Any]:
    """What a preparation changed: renamed columns, converted types and cells that became missing."""
    renamed, converted, newly_missing = [], [], {}
    for position, (old_name, new_name) in enumerate(zip(original.columns, prepared.columns)):
        before, after = original.iloc[:, position], prepared.iloc[:, position]
        if str(old_name) != str(new_name):
            renamed.append({"from": str(old_name), "to": str(new_name)})
        if str(before.dtype) != str(after.dtype):
            converted.append({"column": str(new_name), "from": str(before.dtype), "to": str(after.dtype)})
        created = int(after.isna().sum() - before.isna().sum())
        if created > 0:
            newly_missing[str(new_name)] = created
    added = [str(name) for name in prepared.columns[len(original.columns):]]
    return {"rows": int(len(prepared)), "columns": int(len(prepared.columns)), "renamed": renamed,
            "converted": converted, "newly_missing": newly_missing, "added": added}


def prepare_dataset_with_report(data: pd.DataFrame, *, clean_names: bool, convert_types: bool, date_format: str = AUTO,
                                ambiguous: str = "keep_text", derived=(), choices=None, date_columns=(), date_parts=()
                                ) -> tuple[pd.DataFrame, dict[str, Any], list[DateColumnReport]]:
    """Copy of the dataset with the selected preparations, its summary and the report of the date recognition.

    `date_columns` and `date_parts` (asked in the chat) add the derived parts of those date columns of `data`."""
    date_columns, date_parts = tuple(date_columns or ()), tuple(date_parts or ())
    if bool(date_columns) != bool(date_parts):
        raise ValueError("To add derived date columns, name both the date columns and the parts to derive.")
    if not clean_names and not convert_types and not date_columns:
        raise ValueError("Select at least one preparation: column-name cleaning, type conversion or derived date "
                         "columns.")
    prepared = data.copy()
    if clean_names:
        prepared = clean_column_names(prepared)
    renamed = dict(zip(data.columns, prepared.columns))
    asked = {renamed[column]: ColumnChoice(derived=date_parts) for column in date_columns}
    reports: list[DateColumnReport] = []
    if convert_types:
        prepared, reports = convert_object_columns_with_report(prepared, date_format=date_format, ambiguous=ambiguous,
                                                               derived=derived, choices={**dict(choices or {}), **asked})
    elif asked:
        prepared, reports = recognise_date_columns(prepared, columns=[], choices=asked)
    not_dates = [column for column in asked if not pd.api.types.is_datetime64_any_dtype(prepared[column])]
    if not_dates:
        raise ValueError(f"'{not_dates[0]}' is not a column of dates, so no column can be derived from it. If it holds "
                         "dates written as text, ask also for the type conversion; the date format can be chosen in the "
                         "“Dataset” panel.")
    reports = [replace(report, by_choice=False) if report.column in asked and report.column not in (choices or {})
               else report for report in reports]
    summary = describe_preparation(data, prepared)
    summary.update(clean_names=clean_names, convert_types=convert_types)
    if convert_types or asked:
        summary["dates"] = date_report_lines(reports)  # fixed sentences: column names and formats, never values
    return prepared, summary, reports


def prepare_dataset(data: pd.DataFrame, *, clean_names: bool, convert_types: bool,
                    **date_options) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Copy of the dataset with the explicitly selected existing preparations applied; the original is untouched."""
    prepared, summary, _ = prepare_dataset_with_report(data, clean_names=clean_names, convert_types=convert_types,
                                                       **date_options)
    return prepared, summary


def format_preparation_summary(summary: dict[str, Any], *, dates: bool = True, hint: bool = True) -> str:
    """The changes of a prepared copy; `dates` adds the date sentences and `hint` where the date options are."""
    parts = [f"Prepared copy: {summary['rows']} rows × {summary['columns']} columns (the shared dataset was not modified)."]
    if summary["renamed"]:
        parts.append("Renamed columns: " + "; ".join(f"'{item['from']}' → '{item['to']}'" for item in summary["renamed"]) + ".")
    if summary["converted"]:
        parts.append("Converted types: " + "; ".join(
            f"'{item['column']}' ({item['from']} → {item['to']})" for item in summary["converted"]) + ".")
    if summary["newly_missing"]:
        parts.append("Cells that became missing because of the conversion: " + "; ".join(
            f"'{name}': {count}" for name, count in summary["newly_missing"].items()) + ".")
    if not (summary["renamed"] or summary["converted"] or summary.get("added")):
        parts.append("No change needed.")
    if dates and summary.get("dates"):
        parts.append("Dates: " + " ".join(summary["dates"]))
    if dates and hint and summary.get("convert_types"):
        parts.append(DATE_OPTIONS_HINT)
    return " ".join(parts)
