from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


GUIDE_PATH = Path(__file__).resolve().parents[2] / "USER_GUIDE.md"
TOPIC_MARKER = re.compile(r"<!--\s*help-topic:([a-z0-9_]+)\s*-->")
# Sections only the project mode consults: never in GUIDE_TOPICS, so never in the index the conversational prompts carry.
PROJECT_MARKER = re.compile(r"<!--\s*project-topic:([a-z0-9_]+)\s*-->")
ANY_MARKER = re.compile(r"<!--\s*(help|project)-topic:([a-z0-9_]+)\s*-->")
PROJECT_TOPICS = {"dmaic_project": "DMAIC project mode: buttons, Stop and Resume, FMEA and DOE tables"}


@dataclass(frozen=True)
class GuideTopic:
    id: str
    title: str
    summary: str

    def prompt_summary(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "summary": self.summary}


GUIDE_TOPICS = (
    GuideTopic("home", "Home", "Application navigation, recommended workflow, and dataset status."),
    GuideTopic("user_guide", "User Guide", "How to read and query the in-application guide."),
    GuideTopic("data_upload", "01 — Data Upload & Preparation", "CSV/Excel import, parsing, column cleaning, type conversion, and session data."),
    GuideTopic("data_overview", "02 — Data Overview", "Dataset profiling, missingness, duplicates, summaries, outliers, and grouped summaries."),
    GuideTopic("graphical_analysis", "03 — Graphical Analysis", "Histogram, box, bar, scatter, line, and correlation heatmap configuration."),
    GuideTopic("normality", "04 — Normality & Distribution Analysis", "Column selection, Shapiro-Wilk, Anderson-Darling, histogram, and Q-Q interpretation."),
    GuideTopic("hypothesis_tests", "05 — Hypothesis Tests", "Mean, paired, nonparametric, and proportion tests with their required inputs."),
    GuideTopic("anova", "06 — ANOVA", "One-way and two-way ANOVA, Tukey comparisons, interactions, and residual diagnostics."),
    GuideTopic("regression", "07 — Regression", "Correlation, simple/multiple regression, encoding, model metrics, residuals, and VIF."),
    GuideTopic("pareto", "08 — Pareto Analysis", "Raw-event and aggregated-count modes, column selection, and cumulative ranking."),
    GuideTopic("control_charts", "09 — Control Charts", "I-MR, Xbar-R, P, and C charts, ordering, subgroup structure, and signals."),
    GuideTopic("capability", "10 — Capability Analysis", "Measurement selection, LSL/USL/target, normality, stability, and index interpretation."),
    GuideTopic("cause_effect_matrix", "11 — Cause & Effect Matrix", "Manual CTQ/input matrix, weights, 0/1/3/9 relationships, and why uploaded data is not used."),
    GuideTopic("fmea", "12 — FMEA", "Manual risk table, severity/occurrence/detection scoring, RPN, ranking, and actions."),
    GuideTopic("doe", "13 — DOE", "Two-level design generation, experimental execution, DOE dataset analysis, effects, interactions, and optimization."),
    GuideTopic("report_builder", "14 — Report Builder", "Saving analyses, metadata, ordering, comments, preview, and HTML/Excel export."),
    GuideTopic("ai_assistant", "15 — AI Assistant", "Documented help, executable capabilities, safe request flow, examples, and limitations."),
    GuideTopic("periods_and_summary_tables", "Data per period and summary tables",
               "Period columns, the label to count, summary tables of values per period or unit, and their limits."),
    GuideTopic("statistical_assessment", "Statistical Assessment",
               "Start, the questions form, What I understood, the roles of the columns, what counts as your words."),
    GuideTopic("statistical_assessment_work", "Statistical Assessment: the work, the delivery and its limits",
               "Define, Measure and Analyze items, columns added, the delivery, Stop and Reset assessment, limits."),
)


GUIDE_TOPIC_REGISTRY = {topic.id: topic for topic in GUIDE_TOPICS}


def guide_prompt_payload() -> list[dict[str, Any]]:
    return [topic.prompt_summary() for topic in GUIDE_TOPICS]


def _sections(path: Path, kind: str) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    matches = list(ANY_MARKER.finditer(text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        if match.group(1) != kind:
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[match.group(2)] = text[start:end].strip()
    return sections


def load_guide_sections(path: Path = GUIDE_PATH) -> dict[str, str]:
    return _sections(path, "help")


# The old DMAIC project mode (dmaic_flow, off the page) keeps its own section apart from the user guide.
PROJECT_GUIDE_PATH = Path(__file__).resolve().parent / "dmaic_flow" / "project_mode_guide.md"


def load_project_sections(path: Path = PROJECT_GUIDE_PATH) -> dict[str, str]:
    """The sections of the guide the project mode alone consults."""
    return _sections(path, "project")


AVAILABILITY_SECTION = re.compile(r"\n### AI Assistant availability\n.*?(?=\n### |\Z)", re.DOTALL)


def derive_chat_availability(topic_id: str) -> str | None:
    """What the chat can do for a manual page, derived from the registries (operation -> page -> capability/action).

    Handwritten availability prose of the guide is never used as a source: it is replaced by this text."""
    from src.agent.actions import ACTION_PAGES, ACTIONS
    from src.agent.analysis_knowledge import MANUAL_PAGES, OPERATION_REGISTRY
    from src.agent.capability_registry import get_capability
    from src.agent.planning import OPERATION_CAPABILITY, STABILITY_BY_STRUCTURE, STRUCTURE_RESOLVED

    topic = GUIDE_TOPIC_REGISTRY.get(topic_id)
    if topic is None or not topic.title[:2].isdigit():
        return None
    number = topic.title[:2]
    executable: list[str] = []
    manual_only: list[str] = []
    table_input = False
    for operation, page in MANUAL_PAGES.items():
        if page[:2] != number:
            continue
        if operation in STRUCTURE_RESOLVED:
            names = [get_capability(item).name for item in STABILITY_BY_STRUCTURE.values() if get_capability(item)]
        else:
            capability = get_capability(OPERATION_CAPABILITY.get(operation))
            names = [capability.name] if capability else []
            table_input = table_input or bool(capability and capability.table_kind)
        if names:
            executable.extend(names)
        else:
            manual_only.append(OPERATION_REGISTRY[operation].method_name)
    actions = [action.name for action in ACTIONS if ACTION_PAGES.get(action.id) == number]
    if not (executable or manual_only or actions):
        return None
    lines = ["### Availability in the AI Assistant (derived from the registry)"]
    if executable:
        lines.append("- Executable in chat: " + ", ".join(dict.fromkeys(executable)) + ".")
    if manual_only:
        lines.append("- Only in the application, not executable in chat: " + ", ".join(dict.fromkeys(manual_only)) + ".")
    if actions:
        lines.append("- Actions available in chat (on explicit request): " + ", ".join(actions) + ".")
    if table_input:
        lines.append("- Uses a structured table provided by you in the assistant's “Structured data” panel, not the loaded dataset.")
    if executable:
        lines.append("- Analyses in chat use columns and parameters indicated by you and pass the same checks as the page.")
    return "\n".join(lines)


def render_application_help(topic_ids: list[str]) -> str | None:
    if not topic_ids or len(topic_ids) > 3:
        return None
    if any(topic_id not in GUIDE_TOPIC_REGISTRY for topic_id in topic_ids):
        return None
    try:
        sections = load_guide_sections()
    except OSError:
        return None
    if any(topic_id not in sections for topic_id in topic_ids):
        return None
    blocks = []
    for topic_id in topic_ids:
        block = AVAILABILITY_SECTION.sub("", "\n" + sections[topic_id]).strip()
        availability = derive_chat_availability(topic_id)
        blocks.append(block + ("\n\n" + availability if availability else ""))
    return "\n\n---\n\n".join(blocks)
