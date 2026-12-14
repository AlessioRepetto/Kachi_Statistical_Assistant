"""Deterministic composition of every factual reply: results, guidance and help.

No model call writes any of this text. The sources are: the final state and scope, the deterministic interpretations and
serialisable metrics of the validated wrappers, the coverage of the relevant question instances, reason codes expanded from
the approved knowledge, warnings/gaps/final requirements and, last, a single typed question or the offer that was
actually registered. Column names and levels chosen by the user are data: they are escaped and bounded, never executed
and never treated as instructions."""
from __future__ import annotations

import html
import re
from typing import Any

from src.agent.analysis_knowledge import OPERATION_REGISTRY, PHASE_TEXTS, QUESTION_REGISTRY, REASON_TEXTS
from src.agent.capability_registry import get_capability
from src.agent.coverage import CRITERION_TEXT, STATUS_LABELS
from src.agent.presentation import clean_text, humanize
from src.agent.schemas import MethodologicalRoute


MAX_NAME_CHARS = 80
DETAILS_LOCATION = ("The details with tables and charts are in the “Result” box below this answer: from there you can also "
                    "add them to the report.")
REQUIREMENT_TEXTS = {
    "group_col": "the variable that defines the groups to compare",
    "x_col": "the explanatory variable to consider", "x_cols": "the explanatory variables to consider",
    "order": "the column that defines the order of the observations",
    "data_structure": "how the observations are structured (individual measurements, subgroups, proportions or counts)",
    "criterion": CRITERION_TEXT,
}


def safe_name(value: Any, limit: int = MAX_NAME_CHARS) -> str:
    """A user-chosen name rendered as inert text: escaped, single line, bounded (it never changes the domain or the plan)."""
    text = re.sub(r"\s+", " ", html.escape(str(value), quote=False)).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def quoted(value: Any) -> str:
    return f"“{safe_name(value)}”"


# ------------------------------------------------------------------------------------------------------ results
def _status_block(synthesis: dict[str, Any]) -> str:
    lines = []
    completion = synthesis["completion"]
    if completion == "incomplete_after_failure":
        lines.append("Incomplete analysis: a calculation did not succeed and the following ones were not run. "
                     "Only the results already validated are reported.")
        if synthesis.get("failure"):
            lines.append(synthesis["failure"]["message"])
    elif completion == "partial_plan":
        lines.append("Partial analysis: some elements required by the objective were not evaluated.")
    for gap in synthesis["gaps"]:
        lines.append(f"Not executed — {gap['method']}: not available in the assistant "
                     f"(requirements: {gap['requirements']} Limitations: {gap['limits']})")
    for item in synthesis["skipped_steps"]:
        lines.append(f"Not executed — {OPERATION_REGISTRY[item['operation']].method_name}: {item['reason']}")
    return "\n".join(f"- {line}" for line in lines)


def requirement_text(requirement: dict[str, Any]) -> str:
    return REQUIREMENT_TEXTS.get(requirement["field"], requirement["field"].replace("_", " "))


def _coverage_block(synthesis: dict[str, Any]) -> str:
    entries = [entry for entry in synthesis.get("question_coverage") or [] if entry.get("framed", True)]
    if not entries:
        return ""
    lines = ["What this answer covers, question by question:"]
    for entry in entries:
        note = f" ({entry['note']})" if entry.get("note") else ""
        lines.append(f"{entry['title']}: {STATUS_LABELS[entry['status']]}{note}.")
    if synthesis.get("missing_criteria"):
        lines.append("Without a target, specification limits or a benchmark I cannot say whether the observed level is "
                     "acceptable or problematic.")
    open_items = [item for item in synthesis.get("open_requirements") or []]
    if open_items:
        lines.append("To continue I still need: " + "; ".join(dict.fromkeys(requirement_text(item) for item in open_items)) + ".")
        candidates = synthesis.get("role_candidates") or {}
        if any(item["kind"] == "ROLE" for item in open_items) and (candidates.get("explanatory") or candidates.get("identifiers")):
            hint = "the choice is yours"
            if candidates.get("explanatory"):
                hint += "; plausible columns: " + ", ".join(quoted(name) for name in candidates["explanatory"][:8])
            if candidates.get("identifiers"):
                hint += "; excluded because they are identifiers: " + ", ".join(quoted(name) for name in candidates["identifiers"][:4])
            lines.append(f"({hint})")
    return "\n".join(f"- {line}" for line in lines)


def _claim_notes(synthesis: dict[str, Any]) -> list[str]:
    """Limits that follow from the methods actually executed (not from a category and not from model prose)."""
    executed = synthesis["steps_executed"]
    categories = {getattr(get_capability(item["capability_id"]), "category", None) for item in executed}
    operations = {item["operation"] for item in executed}
    notes: list[str] = []
    if "design_factorial_experiment" in operations:
        notes.append("This is a plan of runs: it contains the settings of the experiments, not experimental results, "
                     "so it does not demonstrate effects, causes or the effectiveness of an intervention.")
    if operations & {"analyze_doe_main_effects", "analyze_doe_interactions", "fit_doe_model", "optimize_doe_response"}:
        notes.append("The effects and predictions hold under the model and the declared conditions: a model alone does not certify "
                     "randomization or the absence of confounding factors, and an optimization is a prediction under "
                     "the model, not proof that an intervention works.")
    if operations & {"assess_numeric_association", "fit_simple_regression", "fit_multiple_regression",
                     "select_regression_columns", "fit_logistic_regression", "select_logistic_columns",
                     "test_categorical_independence",
                     "compare_group_means_anova", "compare_two_group_means", "compare_two_group_distributions",
                     "analyze_two_factor_anova", "describe_numeric_by_group"}:
        notes.append("Observed differences and associations are hypotheses to investigate, not proven causes or interventions; "
                     "statistical significance alone does not say whether the difference matters in the process.")
    if "hypothesis_test" in categories and not notes:
        notes.append("Statistical significance is not the same as practical relevance.")
    return notes


def compose_results(synthesis: dict[str, Any]) -> str:
    """The reply to an executed (or partially executed) analysis, from validated evidence only."""
    executed = synthesis["steps_executed"]
    warnings = [clean_text(text) for text in synthesis["validation_warnings"]]
    for item in executed:
        warnings.extend(humanize(clean_text(text), item["arguments"]) for text in item["warnings"])
    if len(executed) == 1 and synthesis["completion"] == "complete":
        text = humanize(clean_text(executed[0]["deterministic_interpretation"]), executed[0]["arguments"])
    else:
        sections = []
        for item in executed:
            scope = f" on {', '.join(safe_name(name) for name in item['scope_columns'])}" if item["scope_columns"] else ""
            sections.append(f"**{OPERATION_REGISTRY[item['operation']].method_name}**{scope}: "
                            f"{humanize(clean_text(item['deterministic_interpretation']), item['arguments'])}")
        text = "\n\n".join(sections) or "No validated result is available."
    unique = list(dict.fromkeys(warning for warning in warnings if warning))
    if unique:
        text += "\n\nWarnings:\n" + "\n".join(f"- {warning}" for warning in unique)
    block = _status_block(synthesis)
    coverage = _coverage_block(synthesis)
    notes = _claim_notes(synthesis)
    caveats = [*synthesis.get("cross_step_caveats", []), *notes]
    return (text + ("\n\nAnalysis status:\n" + block if block else "")
            + ("\n\nQuestions of the request:\n" + coverage if coverage else "")
            + ("\n\nLimitations to consider:\n" + "\n".join(f"- {item}" for item in dict.fromkeys(caveats)) if caveats else ""))


# ------------------------------------------------------------------------------------------------------ guidance
def _phase_label(phase: str, english: bool) -> str:
    return PHASE_TEXTS[phase][1 if english else 0]


def render_route(route: MethodologicalRoute, *, english: bool = False) -> list[str]:
    """The route as text: phases in order, reason codes expanded from the approved knowledge, availability computed."""
    lines: list[str] = []
    for phase in route.phases:
        marker = {"DECLARED_CURRENT": " ← the phase you declared", "SUGGESTED_CURRENT": " ← a sensible starting point",
                  "CONTEXT": " (already behind)"}.get(phase.relation_to_current_phase, "")
        if english:
            marker = {"DECLARED_CURRENT": " ← the phase you declared", "SUGGESTED_CURRENT": " ← a sensible starting point",
                      "CONTEXT": " (already behind)"}.get(phase.relation_to_current_phase, "")
        lines.append(f"{_phase_label(phase.phase.value, english)}{marker}")
        for code in phase.reason_codes:
            lines.append(f"  • {REASON_TEXTS[code][1 if english else 0]}")
        if phase.operation_ids:
            names = ", ".join(OPERATION_REGISTRY[op].method_name for op in phase.operation_ids if op in OPERATION_REGISTRY)
            tag = {"REGISTERED": "executable by the assistant", "PARTIAL": "partly executable by the assistant",
                   "NOT_EXECUTABLE": "not executable by the assistant", "CONCEPTUAL": ""}[phase.availability]
            if english:
                tag = {"REGISTERED": "executable by the assistant", "PARTIAL": "partly executable by the assistant",
                       "NOT_EXECUTABLE": "not executable by the assistant", "CONCEPTUAL": ""}[phase.availability]
            lines.append(f"  • {'Methods' if english else 'Methods'}: {names}" + (f" ({tag})" if tag else ""))
        needs = {"criterion_missing": "a performance criterion (target, specifications or benchmark)",
                 "input_missing": "a dataset provided by you (CSV, XLSX or XLS)",
                 "role_missing": "the variables you will choose (groups or explanatory variables)"}
        if english:
            needs = {"criterion_missing": "a performance criterion (target, specifications or benchmark)",
                     "input_missing": "a dataset provided by you (CSV, XLSX or XLS)",
                     "role_missing": "the variables you will choose (groups or explanatory variables)"}
        required = [needs[item] for item in phase.requirements if item in needs]
        if required:
            lines.append(f"  • {'Needed' if english else 'Needed'}: " + "; ".join(required))
    return lines


def compose_guidance(*, outcome: str | None, phase: str | None, route: MethodologicalRoute | None, dataset_loaded: bool,
                     done: list[str], criterion_known: bool, offer_text: str | None, question: str | None,
                     english: bool = False, route_is_fallback: bool = False, notes: list[str] | None = None) -> str:
    """Orientation: problem understood, why this path, data needed, what can be checked, limits, the next step."""
    lines: list[str] = []
    if english:
        lines.append(f"The variable of interest is {quoted(outcome)}." if outcome
                     else "First the response variable (Y/CTQ) to monitor has to be defined.")
    else:
        lines.append(f"The problem concerns {quoted(outcome)}." if outcome
                     else "First the response variable (Y/CTQ) to monitor has to be defined.")
    if phase:
        lines.append((f"You are in the {phase} phase." if english else f"You are in the {phase} phase."))
    if route is not None:
        lines.append("Possible path (DMAIC), nothing has been executed:" if english
                     else "Proposed methodological path (DMAIC), nothing has been executed:")
        lines.extend(render_route(route, english=english))
        if route_is_fallback:
            lines.append("(Path built from approved local rules because the planning step was unavailable.)" if english
                         else "(Path built from approved local rules because the planning step was unavailable.)")
    lines.append("I have not run any analysis." if english else "I have not run any analysis.")
    lines.append(("The dataset is available." if english else "The dataset is available.") if dataset_loaded
                 else ("To run analyses I need a dataset you provide (CSV, XLSX or XLS)." if english
                       else "To run analyses I need a dataset you provide (CSV, XLSX or XLS)."))
    if done:
        lines.append(("Already done: " if english else "Already done: ") + "; ".join(done) + ".")
    if not criterion_known:
        lines.append("Without a target, specifications or a benchmark one cannot say whether the observed level is good or bad."
                     if english else
                     "Without a target, specifications or a benchmark one cannot say whether the observed level is good or bad.")
    lines.append("Associations and differences are hypotheses to investigate, not proven causes or interventions."
                 if english else
                 "Associations and differences are hypotheses to investigate, not proven causes or interventions.")
    for note in dict.fromkeys(notes or []):
        lines.append(("Note: " if english else "Note: ") + note)
    if question:
        lines.append(question)
    lines.append(offer_text if offer_text else (
        "Tell me which checks you want me to run." if english else "Tell me which checks you want me to run."))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------ help
def compose_help(approved_sources: str, session: dict[str, Any] | None) -> str:
    """Help is the approved sources themselves (guide sections, approved concepts, registry help) with the current state of
    the session; the model never rewrites it."""
    note = ""
    if session is not None:
        note = ("\n\nThe dataset is already loaded: you can ask me to run the analysis on your data." if session.get("dataset_loaded")
                else "\n\nTo run an analysis a dataset provided by you is needed (CSV, XLSX or XLS).")
    return approved_sources + note


STATE_LABELS = {"MISSING": "missing", "INVALID": "not valid", "AMBIGUOUS": "to be clarified", "SATISFIED": "satisfied",
                "NOT_APPLICABLE": "not applicable", "UNAVAILABLE": "not available"}


def requirement_rows(agent_state: dict[str, Any]) -> list[dict[str, str]]:
    """What the question still needs (or no longer needs), read from the same reconciled snapshot as the reply: the
    final requirements after a run, else the typed requirements of the clarification just asked. No ids, no enum names."""
    synthesis = agent_state.get("synthesis") or {}
    items = synthesis.get("requirements") or [item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                                              for item in agent_state.get("requirements") or []]
    rows = []
    for item in items:
        if item["state"] == "NOT_APPLICABLE":
            continue
        rows.append({"Item": requirement_text(item), "Status": STATE_LABELS[item["state"]]})
    return rows
