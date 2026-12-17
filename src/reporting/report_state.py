from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

import streamlit as st


DEFAULT_METADATA = {
    "title": "Statistical Analysis Report",
    "project_name": "",
    "author": "",
    "dataset_name": "",
    "context": "",
}


def initialize_report_state() -> None:
    """Initialize report state in Streamlit session."""
    if "report_items" not in st.session_state:
        st.session_state["report_items"] = []
    if "report_metadata" not in st.session_state:
        st.session_state["report_metadata"] = DEFAULT_METADATA.copy()
    if "report_executive_summary" not in st.session_state:
        st.session_state["report_executive_summary"] = ""


def add_analysis_to_report(
    title: str,
    module: str,
    description: str,
    interpretation: str | None = None,
    tables: dict[str, Any] | None = None,
    figures: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    user_comment: str | None = None,
) -> None:
    """Add an analysis item to the current report state."""
    initialize_report_state()

    st.session_state["report_items"].append(
        {
            "title": title,
            "module": module,
            "description": description,
            "interpretation": interpretation,
            "tables": tables or {},
            "figures": figures or {},
            "metadata": metadata or {},
            "user_comment": user_comment or "",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    )


def clear_report_state() -> None:
    """Clear all report items."""
    initialize_report_state()
    st.session_state["report_items"] = []


def get_report_items() -> list[dict[str, Any]]:
    """Return report items."""
    initialize_report_state()
    return st.session_state["report_items"]


def report_item_id(item: dict[str, Any]) -> str:
    """Return the item's stable identifier, assigning one on first use; widget keys must follow the item, not its position."""
    return item.setdefault("id", uuid4().hex)


def remove_report_item(index: int) -> None:
    """Remove one report item by zero-based index."""
    initialize_report_state()
    items = st.session_state["report_items"]
    if 0 <= index < len(items):
        items.pop(index)


def move_report_item(index: int, direction: str) -> None:
    """Move a report item up or down."""
    initialize_report_state()
    items = st.session_state["report_items"]
    if direction == "up" and 0 < index < len(items):
        items[index - 1], items[index] = items[index], items[index - 1]
    elif direction == "down" and 0 <= index < len(items) - 1:
        items[index + 1], items[index] = items[index], items[index + 1]


def update_report_item_comment(index: int, comment: str) -> None:
    """Update the manual comment for a saved analysis."""
    initialize_report_state()
    items = st.session_state["report_items"]
    if 0 <= index < len(items):
        items[index]["user_comment"] = comment


def _fill_dataset_name() -> None:
    """Use the loaded file's name as dataset name whenever a file with another name is loaded, replacing any edit."""
    file_name = st.session_state.get("file_name") or ""
    if file_name and file_name != st.session_state.get("report_dataset_name_filled"):
        st.session_state["report_metadata"]["dataset_name"] = file_name
        st.session_state["report_dataset_name_filled"] = file_name


def get_report_metadata() -> dict[str, Any]:
    """Return project-level report metadata."""
    initialize_report_state()
    _fill_dataset_name()
    return st.session_state["report_metadata"]


def update_report_metadata(**kwargs: Any) -> None:
    """Update project-level report metadata."""
    initialize_report_state()
    st.session_state["report_metadata"].update(kwargs)


def get_executive_summary() -> str:
    """Return the executive summary text (plain text, written by the user or added by the assistant)."""
    initialize_report_state()
    return st.session_state["report_executive_summary"]


def set_executive_summary(text: str) -> None:
    """Save the executive summary as edited by the user (trailing spaces removed)."""
    initialize_report_state()
    st.session_state["report_executive_summary"] = text.rstrip()


def append_executive_summary(block: str) -> None:
    """Append a block at the end of the executive summary, after a blank line when there is already text."""
    initialize_report_state()
    current = st.session_state["report_executive_summary"].rstrip()
    st.session_state["report_executive_summary"] = f"{current}\n\n{block}" if current else block
