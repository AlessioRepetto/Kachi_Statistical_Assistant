from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.reporting.excel_export import export_report_tables_to_excel
from src.reporting.html_report import render_html_report
from src.reporting.report_state import (
    clear_report_state,
    get_executive_summary,
    get_report_items,
    get_report_metadata,
    initialize_report_state,
    move_report_item,
    remove_report_item,
    report_item_id,
    set_executive_summary,
    update_report_item_comment,
    update_report_metadata,
)

st.set_page_config(page_title="Report Builder", page_icon="📝", layout="wide")
initialize_report_state()

st.title("14 — Report Builder")
st.markdown(
    "Build a shareable report from the analyses saved on the other pages, "
    "with HTML export, Excel export, manual comments and a DMAIC project-style template."
)

items = get_report_items()
metadata = get_report_metadata()

st.subheader("Project metadata")
with st.form("report_metadata_form"):
    c1, c2 = st.columns(2)
    title = c1.text_input("Report title", value=metadata.get("title", "Statistical Analysis Report"))
    project_name = c2.text_input("Project name", value=metadata.get("project_name", ""))
    author = c1.text_input("Author", value=metadata.get("author", ""))
    dataset_name = c2.text_input("Dataset", value=metadata.get("dataset_name", ""))
    context = st.text_area(
        "Project context / objective",
        value=metadata.get("context", ""),
        placeholder="Example: cycle time reduction, defect analysis, improvement validation, DOE on process parameters...",
        height=100,
    )
    submitted = st.form_submit_button("Save report metadata")

if submitted:
    update_report_metadata(
        title=title,
        project_name=project_name,
        author=author,
        dataset_name=dataset_name,
        context=context,
    )
    st.success("Report metadata updated.")
    metadata = get_report_metadata()

st.divider()
st.subheader("Saved analyses")

if not items:
    st.info("There are no analyses saved in the report yet. Use the 'Add to report' button on the other pages.")
else:
    st.success(f"Saved analyses: {len(items)}")

    for i, item in enumerate(items):
        item_id = report_item_id(item)
        title_text = item.get("title", "Untitled analysis")
        module_text = item.get("module", "General")
        row = st.container(horizontal=True, wrap=False)
        box = row.container()
        if row.button("⬆️", key=f"move_up_{item_id}", help="Move up", disabled=i == 0):
            move_report_item(i, "up")
            st.rerun()
        if row.button("⬇️", key=f"move_down_{item_id}", help="Move down", disabled=i == len(items) - 1):
            move_report_item(i, "down")
            st.rerun()
        with row.popover("🗑️", help="Remove from report", key=f"remove_menu_{item_id}"):
            st.write(f"Remove “{title_text}” from the report?")
            if st.button("Remove from report", key=f"remove_{item_id}", type="primary"):
                remove_report_item(i)
                st.rerun()

        with box.expander(f"{i + 1}. {title_text} — {module_text}", expanded=False):
            st.write("**Description:**", item.get("description", ""))
            st.write("**Automatic interpretation:**", item.get("interpretation", ""))
            st.write("**Timestamp:**", item.get("timestamp", ""))
            st.write("**Saved tables:**", list((item.get("tables") or {}).keys()))
            st.write("**Saved charts:**", list((item.get("figures") or {}).keys()))

            comment = st.text_area(
                "Manual comment to include in the report",
                value=item.get("user_comment", ""),
                key=f"comment_{item_id}",
                height=80,
            )
            if st.button("Save comment", key=f"save_comment_{item_id}"):
                update_report_item_comment(i, comment)
                st.success("Comment updated.")

    with st.popover("Clear report", key="clear_report_menu"):
        st.write(
            "Remove the only saved analysis from the report?"
            if len(items) == 1
            else f"Remove all {len(items)} saved analyses from the report?"
        )
        if st.button("Clear report", key="clear_report_confirm", type="primary"):
            clear_report_state()
            st.rerun()

st.divider()
st.subheader("Executive summary")
with st.form("executive_summary_form"):
    summary_text = st.text_area(
        "Executive summary",
        value=get_executive_summary(),
        height=220,
        placeholder="Write the executive summary of the report. You can also ask the AI Assistant to add its "
                    "observations; all the text here can be edited.",
    )
    summary_submitted = st.form_submit_button("Save executive summary")

if summary_submitted:
    set_executive_summary(summary_text)
    st.success("Executive summary updated.")
st.caption("When the executive summary is empty, the HTML report has no Executive Summary section.")

st.divider()
st.subheader("Export")

export_metadata = metadata.copy()
export_metadata["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
html_report = render_html_report(items, export_metadata, executive_summary=get_executive_summary())
excel_bytes = export_report_tables_to_excel(items, export_metadata)

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        "Download HTML report",
        data=html_report.encode("utf-8"),
        file_name="sixsigma_analysis_report.html",
        mime="text/html",
        disabled=not items,
    )
with c2:
    st.download_button(
        "Download Excel tables",
        data=excel_bytes,
        file_name="sixsigma_analysis_tables.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        disabled=not items,
    )

with st.expander("HTML preview", expanded=False):
    st.components.v1.html(html_report, height=700, scrolling=True)

st.caption(
    "Note: the HTML export includes the tables and Plotly charts saved in the report. "
    "The Excel export contains metadata, analysis index and saved tables; charts are not exported to Excel."
)
