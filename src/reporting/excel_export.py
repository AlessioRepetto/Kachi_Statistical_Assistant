from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd


def _safe_sheet_name(name: str, used: set[str]) -> str:
    invalid = "[]:*?/\\"
    clean = "".join("_" if ch in invalid else ch for ch in name).strip() or "Sheet"
    clean = clean[:31]
    base = clean
    counter = 1
    while clean in used:
        suffix = f"_{counter}"
        clean = (base[: 31 - len(suffix)] + suffix)[:31]
        counter += 1
    used.add(clean)
    return clean


def _to_dataframe(value: Any) -> pd.DataFrame | None:
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        return value.copy()
    if isinstance(value, pd.Series):
        return value.to_frame()
    if isinstance(value, dict):
        return pd.DataFrame([value])
    if isinstance(value, list):
        try:
            return pd.DataFrame(value)
        except Exception:
            return pd.DataFrame({"value": [str(value)]})
    return pd.DataFrame({"value": [str(value)]})


def export_report_tables_to_excel(items: list[dict[str, Any]], project_metadata: dict[str, Any] | None = None) -> bytes:
    """Export report metadata and saved tables to an Excel workbook."""
    output = BytesIO()
    used_sheets: set[str] = set()
    metadata = project_metadata or {}

    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        summary_rows = [
            {"field": "title", "value": metadata.get("title", "Statistical Analysis Report")},
            {"field": "project_name", "value": metadata.get("project_name", "")},
            {"field": "author", "value": metadata.get("author", "")},
            {"field": "dataset_name", "value": metadata.get("dataset_name", "")},
            {"field": "context", "value": metadata.get("context", "")},
            {"field": "saved_analyses", "value": len(items)},
        ]
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name=_safe_sheet_name("Report summary", used_sheets), index=False)

        index_rows = []
        for idx, item in enumerate(items, start=1):
            index_rows.append(
                {
                    "analysis_id": idx,
                    "title": item.get("title", ""),
                    "module": item.get("module", ""),
                    "description": item.get("description", ""),
                    "interpretation": item.get("interpretation", ""),
                    "user_comment": item.get("user_comment", ""),
                    "timestamp": item.get("timestamp", ""),
                    "tables": ", ".join(item.get("tables", {}).keys()),
                    "figures": ", ".join(item.get("figures", {}).keys()),
                }
            )
        pd.DataFrame(index_rows).to_excel(writer, sheet_name=_safe_sheet_name("Analyses index", used_sheets), index=False)

        for idx, item in enumerate(items, start=1):
            tables = item.get("tables", {}) or {}
            if not tables:
                continue
            for table_name, value in tables.items():
                df = _to_dataframe(value)
                if df is None:
                    continue
                sheet = _safe_sheet_name(f"{idx}_{table_name}", used_sheets)
                df.to_excel(writer, sheet_name=sheet, index=True)

        workbook = writer.book
        header_format = workbook.add_format({"bold": True, "bg_color": "#F3F4F6", "border": 1})
        wrap_format = workbook.add_format({"text_wrap": True, "valign": "top"})
        for worksheet in writer.sheets.values():
            worksheet.freeze_panes(1, 0)
            worksheet.set_row(0, None, header_format)
            worksheet.set_column(0, 0, 22, wrap_format)
            worksheet.set_column(1, 20, 18, wrap_format)

    output.seek(0)
    return output.getvalue()
