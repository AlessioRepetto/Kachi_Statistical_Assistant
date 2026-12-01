from __future__ import annotations

import re
from datetime import datetime
from html import escape
from typing import Any

import pandas as pd
from jinja2 import Environment, BaseLoader, select_autoescape


STREAMLIT_LIGHT_THEME_COLORS = {
    "#000001": "#0068c9",
    "#000002": "#83c9ff",
    "#000003": "#ff2b2b",
    "#000004": "#ffabab",
    "#000005": "#29b09d",
    "#000006": "#7defa1",
    "#000007": "#ff8700",
    "#000008": "#ffd16a",
    "#000009": "#6d3fc0",
    "#000010": "#d5dae5",
    "#000011": "#e4f5ff",
    "#000012": "#c7ebff",
    "#000013": "#a6dcff",
    "#000014": "#83c9ff",
    "#000015": "#60b4ff",
    "#000016": "#3d9df3",
    "#000017": "#1c83e1",
    "#000018": "#0068c9",
    "#000019": "#0054a3",
    "#000020": "#004280",
    "#000021": "#7d353b",
    "#000022": "#bd4043",
    "#000023": "#ff4b4b",
    "#000024": "#ff8c8c",
    "#000025": "#ffc7c7",
    "#000026": "#a6dcff",
    "#000027": "#60b4ff",
    "#000028": "#1c83e1",
    "#000029": "#0054a3",
    "#000030": "#004280",
    "#000032": "#29b09d",
    "#000033": "#ff2b2b",
    "#000034": "#0068c9",
    "#000035": "#e6eaf1",
    "#000036": "#808495",
    "#000037": "#262730",
    "#000038": "#ffffff",
    "#000039": "rgba(49, 51, 63, 0.1)",
    "#000040": "rgba(248, 249, 251, 1)",
}


HTML_TEMPLATE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ project.title }}</title>
  <style>
    :root {
      --ink: #1f2937;
      --muted: #6b7280;
      --line: #e5e7eb;
      --panel: #f9fafb;
      --accent: #355C7D;
      --accent-2: #D4A02A;
    }
    body {
      font-family: Arial, Helvetica, sans-serif;
      margin: 0;
      color: var(--ink);
      background: white;
      line-height: 1.48;
    }
    .cover {
      padding: 44px 56px 28px 56px;
      border-bottom: 5px solid var(--accent);
      background: linear-gradient(135deg, #f8fafc 0%, #ffffff 70%);
    }
    h1 { margin: 0 0 8px 0; font-size: 32px; }
    h2 { margin-top: 34px; padding-bottom: 6px; border-bottom: 2px solid var(--line); color: var(--accent); }
    h3 { margin-top: 26px; color: #243447; }
    .subtitle { color: var(--muted); font-size: 15px; margin-top: 6px; }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-top: 24px;
    }
    .meta-card {
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 12px 14px;
      background: white;
    }
    .meta-label { font-size: 11px; text-transform: uppercase; color: var(--muted); letter-spacing: .04em; }
    .meta-value { font-size: 14px; margin-top: 4px; font-weight: 600; }
    .content { padding: 22px 56px 48px 56px; }
    .summary-box, .note-box {
      border-left: 5px solid var(--accent-2);
      background: var(--panel);
      padding: 14px 16px;
      margin: 14px 0 20px 0;
      border-radius: 8px;
    }
    .item {
      page-break-inside: avoid;
      margin-bottom: 34px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--line);
    }
    .item-header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
    }
    .badge {
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      background: #eef2ff;
      color: var(--accent);
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }
    .timestamp { color: var(--muted); font-size: 12px; }
    table {
      border-collapse: collapse;
      width: 100%;
      margin: 10px 0 18px 0;
      font-size: 12px;
    }
    th, td {
      border: 1px solid var(--line);
      padding: 6px 8px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #f3f4f6; font-weight: 700; }
    .table-wrap { overflow-x: auto; }
    .figure { margin: 12px 0 18px 0; }
    .footer { color: var(--muted); font-size: 11px; margin-top: 40px; }
    @media print {
      .content { padding: 18px 42px; }
      .cover { padding: 36px 42px 24px 42px; }
      .item { page-break-inside: avoid; }
    }
  </style>
</head>
<body>
  <section class="cover">
    <h1>{{ project.title }}</h1>
    <div class="subtitle">Statistical analysis for Lean Six Sigma.</div>
    <div class="subtitle">Report generated with Kachi</div>
    <div class="meta-grid">
      <div class="meta-card"><div class="meta-label">Author</div><div class="meta-value">{{ project.author }}</div></div>
      <div class="meta-card"><div class="meta-label">Project</div><div class="meta-value">{{ project.project_name }}</div></div>
      <div class="meta-card"><div class="meta-label">Dataset</div><div class="meta-value">{{ project.dataset_name }}</div></div>
      <div class="meta-card"><div class="meta-label">Report date</div><div class="meta-value">{{ project.generated_at }}</div></div>
    </div>
  </section>

  <main class="content">
    {% if executive_summary %}
      <h2>Executive Summary</h2>
      <div class="summary-box">
        {{ executive_summary | safe }}
      </div>
    {% endif %}

    {% if project.context %}
      <h2>Project Context</h2>
      <p>{{ project.context }}</p>
    {% endif %}

    <h2>Analyses</h2>
    {% if items %}
      {% for item in items %}
        <section class="item">
          <div class="item-header">
            <h3>{{ loop.index }}. {{ item.title }}</h3>
            <span class="badge">{{ item.module }}</span>
          </div>
          <div class="timestamp">Saved at: {{ item.timestamp }}</div>
          {% if item.description %}<p><strong>Description.</strong> {{ item.description }}</p>{% endif %}
          {% if item.interpretation %}
            <div class="note-box"><strong>Interpretation.</strong><br>{{ item.interpretation | safe }}</div>
          {% endif %}
          {% if item.user_comment %}
            <p><strong>User comment.</strong> {{ item.user_comment }}</p>
          {% endif %}

          {% for table in item.tables %}
            <h4>{{ table.name }}</h4>
            <div class="table-wrap">{{ table.html | safe }}</div>
          {% endfor %}

          {% for fig in item.figures %}
            <h4>{{ fig.name }}</h4>
            <div class="figure">{{ fig.html | safe }}</div>
          {% endfor %}
        </section>
      {% endfor %}
    {% else %}
      <p>No analyses were saved in this report.</p>
    {% endif %}

    <h2>Appendix</h2>
    <p>This report is intended as a Lean Six Sigma project support document. Statistical conclusions should be evaluated together with process knowledge, data quality, assumptions and experimental design.</p>
    <div class="footer">Generated on {{ project.generated_at }}.</div>
  </main>
</body>
</html>
"""


def _dataframe_to_html(value: Any, max_rows: int = 250) -> str:
    """Convert a supported table-like object to safe HTML."""
    if value is None:
        return "<p><em>No data.</em></p>"

    if isinstance(value, pd.Series):
        df = value.to_frame()
    elif isinstance(value, pd.DataFrame):
        df = value.copy()
    elif isinstance(value, dict):
        df = pd.DataFrame([value])
    elif isinstance(value, list):
        df = pd.DataFrame(value)
    else:
        return f"<pre>{escape(str(value))}</pre>"

    if len(df) > max_rows:
        df = df.head(max_rows).copy()
        truncated = f"<p><em>Table truncated to first {max_rows} rows.</em></p>"
    else:
        truncated = ""

    html = df.to_html(index=True, classes="report-table", border=0, escape=True)
    return truncated + html


def _figure_to_html(value: Any, include_plotlyjs: bool | str = False) -> str:
    """Convert Plotly figures or string-like objects to embeddable HTML."""
    if value is None:
        return ""
    if hasattr(value, "to_html"):
        try:
            html = value.to_html(full_html=False, include_plotlyjs=include_plotlyjs)
        except TypeError:
            html = value.to_html(full_html=False)
        return _replace_streamlit_theme_colors(html)
    return f"<pre>{escape(str(value))}</pre>"


def _replace_streamlit_theme_colors(figure_html: str) -> str:
    """Resolve Streamlit's browser-only Plotly color placeholders for HTML export."""
    for placeholder, color in STREAMLIT_LIGHT_THEME_COLORS.items():
        figure_html = figure_html.replace(placeholder, color)
    return figure_html


def prepare_items_for_html(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize report state items for the Jinja HTML template."""
    prepared: list[dict[str, Any]] = []
    plotly_included = False

    for item in items:
        tables = []
        for name, value in item.get("tables", {}).items():
            tables.append({"name": str(name).replace("_", " ").title(), "html": _dataframe_to_html(value)})

        figures = []
        for name, value in item.get("figures", {}).items():
            include_js = "cdn" if not plotly_included else False
            figures.append({"name": str(name).replace("_", " ").title(), "html": _figure_to_html(value, include_js)})
            plotly_included = True

        prepared.append(
            {
                "title": item.get("title", "Untitled analysis"),
                "module": item.get("module", "General"),
                "description": item.get("description", ""),
                "interpretation": str(item.get("interpretation") or "").replace("\n", "<br>"),
                "user_comment": item.get("user_comment", ""),
                "timestamp": item.get("timestamp", ""),
                "tables": tables,
                "figures": figures,
            }
        )
    return prepared


def executive_summary_html(text: str) -> str:
    """Escaped HTML of the plain-text executive summary: blank lines separate paragraphs, single newlines become <br>."""
    if not text or not text.strip():
        return ""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
    return "".join("<p>" + "<br>".join(escape(line) for line in part.splitlines()) + "</p>" for part in paragraphs)


def render_html_report(
    items: list[dict[str, Any]],
    project_metadata: dict[str, Any] | None = None,
    executive_summary: str | None = None,
) -> str:
    """Render a complete HTML report."""
    metadata = project_metadata or {}
    project = {
        "title": metadata.get("title") or "Six Sigma Analysis Report",
        "author": metadata.get("author") or "Not specified",
        "project_name": metadata.get("project_name") or "Not specified",
        "dataset_name": metadata.get("dataset_name") or "Not specified",
        "context": metadata.get("context") or "",
        "generated_at": metadata.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    summary = executive_summary_html(executive_summary or "")

    env = Environment(loader=BaseLoader(), autoescape=select_autoescape(["html", "xml"]))
    template = env.from_string(HTML_TEMPLATE)
    return template.render(
        project=project,
        executive_summary=summary,
        items=prepare_items_for_html(items),
    )
