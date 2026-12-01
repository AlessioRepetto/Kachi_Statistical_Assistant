"""Deterministic formatting of values shown to the user (remediation D5): decimal point, four significant digits,
p-values below 0.001 as «< 0.001». Full precision always stays in the structured payload and in the flow details."""
from __future__ import annotations

import math
import re
from typing import Any

from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.capability_registry import CAPABILITIES, get_capability


SIGNIFICANT_DIGITS = 4
P_VALUE_FLOOR = 0.001


def format_number(value: Any) -> str:
    """Format a number with four significant digits and a decimal point (booleans and text are returned as text)."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "not available"
        if math.isinf(value):
            return "∞" if value > 0 else "−∞"
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.{SIGNIFICANT_DIGITS}g}"
    return str(value)


def format_p_value(value: float) -> str:
    """P-values below 0.001 are shown as «< 0.001»; others with four significant digits."""
    if value < P_VALUE_FLOOR:
        return "< 0.001"
    return format_number(float(value))


def join_names(items: list[str], limit: int = 15) -> str:
    """Comma-separated names, bounded: «a, b, c e altre 4»."""
    shown = list(items[:limit])
    rest = len(items) - len(shown)
    return ", ".join(shown) + (f" and {rest} more" if rest > 0 else "")


# ---------------------------------------------------------------- explanation payload (what the model may read)

MAX_TABLE_ROWS = 40
COMPLETION_LABELS = {"complete": "complete", "partial_plan": "partial", "incomplete_after_failure": "interrupted"}
CATEGORY_LABELS = {"descriptive": "descriptive statistics and data quality", "graphics": "exploratory charts",
                   "statistics": "normality, ANOVA, correlation and regression", "hypothesis_test": "hypothesis tests",
                   "quality": "control charts, capability, Pareto, C&E and FMEA", "doe": "design of experiments (DOE)"}
_RUNTIME_SENTENCE = re.compile(r"[^.\n]*\bruntime\b[^.\n]*\.?\s*", re.IGNORECASE)
_P_COLUMN = re.compile(r"(^|_)p(_?value)?($|_)|p-value", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Remove sentences that describe the internal runtime (figures kept locally, nothing sent to a model...)."""
    return re.sub(r" {2,}", " ", _RUNTIME_SENTENCE.sub(" ", text)).strip()


def format_cell(key: str, value: Any, arguments: dict[str, Any] | None = None) -> Any:
    """Format one metric or table cell: p-values with the «< 0.001» rule, other numbers with four digits."""
    if isinstance(value, str):
        return humanize(value, arguments)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return format_p_value(float(value)) if _P_COLUMN.search(key) and 0 <= value <= 1 else format_number(value)
    if isinstance(value, list):
        return [format_cell(key, item, arguments) for item in value]
    return value


def format_metrics(metrics: dict[str, Any], arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return {key: format_cell(key, value, arguments) for key, value in metrics.items() if value is not None}


def format_tables(tables: dict[str, list[dict[str, Any]]], arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    formatted: dict[str, Any] = {}
    for name, rows in tables.items():
        shown = [{key: format_cell(key, value, arguments) for key, value in row.items()} for row in rows[:MAX_TABLE_ROWS]]
        label = name.replace("_", " ")  # table names are internal identifiers: shown as plain words
        formatted[label] = {"rows": shown, "rows_total": len(rows)} if len(rows) > MAX_TABLE_ROWS else shown
    return formatted


def explanation_payload(synthesis: dict[str, Any], *, has_results: bool = False) -> dict[str, Any]:
    """Model-facing view of the deterministic synthesis: method names, columns, formatted values; no identifiers,
    raw parameters, flow states or runtime notes (those stay in the synthesis kept for the flow details)."""
    from src.agent.clarification import describe_arguments  # local: clarification imports this module

    results = []
    for item in synthesis["steps_executed"]:
        capability = get_capability(item["capability_id"])
        unavailable = {key: reason for key, reason in (item.get("null_reasons") or {}).items() if reason}
        results.append({
            "method": OPERATION_REGISTRY[item["operation"]].method_name,
            "columns": list(item["scope_columns"]),
            "settings": describe_arguments(capability, item["arguments"]) if capability else "",
            "metrics": format_metrics(item["key_metrics"], item["arguments"]),
            "unavailable_values": {key: humanize(reason, item["arguments"]) for key, reason in unavailable.items()},
            "tables": format_tables(item["tables_as_records"], item["arguments"]),
            "interpretation": humanize(clean_text(item["deterministic_interpretation"]), item["arguments"]),
            "warnings": [humanize(clean_text(text), item["arguments"]) for text in item["warnings"] if clean_text(text)],
            "limitations": [humanize(clean_text(text), item["arguments"]) for text in item["capability_limitations"]
                            if clean_text(text)],
        })
    payload: dict[str, Any] = {
        "analysis_goal": synthesis.get("analysis_goal"),
        "analysis_status": COMPLETION_LABELS.get(synthesis["completion"], synthesis["completion"]),
        "results": results,
        "not_executed": [{"method": gap["method"], "reason": "method not available in the AI Assistant",
                          "requirements": gap["requirements"], "limits": gap["limits"]} for gap in synthesis["gaps"]]
                        + [{"method": OPERATION_REGISTRY[item["operation"]].method_name, "reason": item["reason"]}
                           for item in synthesis["skipped_steps"]],
        "caveats": list(synthesis.get("cross_step_caveats", [])),
        "warnings": [clean_text(text) for text in synthesis.get("validation_warnings", []) if clean_text(text)],
        "information": [clean_text(text) for text in synthesis.get("information", []) if clean_text(text)],
        "failure": clean_text(synthesis["failure"]["message"]) if synthesis.get("failure") else None,
    }
    if synthesis.get("problem_frame"):
        payload["problem_frame"] = synthesis["problem_frame"]
    if synthesis.get("question_coverage") is not None:
        from src.agent.coverage import STATUS_LABELS  # local: coverage imports the capability registry

        payload["question_coverage"] = [{"question": entry["title"], "status": STATUS_LABELS[entry["status"]],
                                         "note": entry["note"]} for entry in synthesis["question_coverage"]]
        payload["open_questions"] = list(synthesis["open_questions"])
        payload["missing_criteria"] = list(synthesis["missing_criteria"])
        boundaries = synthesis["claim_boundaries"]
        payload["claim_boundaries"] = {"allowed": list(boundaries["allowed"]), "not_allowed": list(boundaries["not_allowed"])}
    if synthesis.get("answering_previous_result"):
        payload["answering_previous_result"] = True
    if has_results:
        payload["details_location"] = "The details with tables and charts are in the “Result” box below the answer."
    return payload


def out_of_scope_text() -> str:
    """Short refusal listing the families of analyses the assistant covers (derived from the registry)."""
    families = [CATEGORY_LABELS[category] for category in dict.fromkeys(item.category for item in CAPABILITIES)
                if category in CATEGORY_LABELS]
    return ("This request is outside the assistant's scope: I can deal with Six Sigma and quality analyses on the "
            "data you provide (" + "; ".join(families) + ") and explain the application's pages. I do not answer "
            "general questions outside this scope.")


ARGUMENT_LABELS = {"target": "target", "lsl": "LSL", "usl": "USL", "group_a": "group A", "group_b": "group B",
                   "success_value": "event", "target_prop": "target proportion", "successes": "successes",
                   "nobs": "observations", "successes_a": "successes A", "nobs_a": "observations A",
                   "successes_b": "successes B", "nobs_b": "observations B"}
PARAMETER_LABELS = {
    "alpha": "significance level", "alternative": "alternative hypothesis", "equal_var": "equal variances",
    "method": "method", "cpk_threshold": "Cpk threshold", "replicates": "replicates", "randomize": "randomization",
    "seed": "randomization seed", "include_interaction": "interaction", "include_interactions": "interactions",
}

CHOICE_LABELS = {"two-sided": "two-sided", "greater": "greater", "less": "less", "pearson": "Pearson",
                 "spearman": "Spearman", "kendall": "Kendall", "column": "order column",
                 "row_order": "rows already in chronological order"}


def capability_help_text(capability: Any) -> str:
    """Approved help source for an executable capability, with names and descriptions instead of identifiers."""
    inputs = []
    for spec in capability.parameters:
        if spec.required:
            requirement = "required"
        else:
            default = CHOICE_LABELS.get(spec.default, spec.default) if isinstance(spec.default, str) else spec.default
            requirement = "optional" + (f", default {format_number(default)}" if default is not None else "")
        choices = (" Allowed values: " + ", ".join(CHOICE_LABELS.get(item, item) for item in spec.choices) + "."
                   if spec.choices else "")
        inputs.append(f"- {spec.description} ({requirement}).{choices}")
    if capability.dataset_required:
        source = f"Dataset: at least {capability.dataset_contract.min_rows} rows."
    elif capability.table_kind:
        source = (f"Dataset: not required. A structured “{capability.table_kind}” table provided by you is needed "
                  "(assistant's “Structured data” panel).")
    else:
        source = "Dataset: not required; you provide the values."
    limits = "\n".join(f"- {clean_text(item)}" for item in capability.limitations if clean_text(item))
    return (f"{capability.name}\n\nPurpose: {capability.purpose}\n\n{source}\nWhat is needed:\n"
            + ("\n".join(inputs) or "No parameter required.") + f"\n\nLimitations:\n{limits}")


_SNAKE_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_PATSY_TERM = re.compile(r"C\(([^()]+)\)")
PARAMETER_NAMES = {spec.name for capability in CAPABILITIES for spec in capability.parameters if "_" in spec.name}


def humanize(text: str, arguments: dict[str, Any] | None = None) -> str:
    """Replace internal parameter names in a text with the user's own column names or a plain label (never a column)."""
    arguments = arguments or {}

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token not in PARAMETER_NAMES:
            return token  # a column name or ordinary word: left untouched
        value = arguments.get(token)
        if isinstance(value, str):
            return value
        return PARAMETER_LABELS.get(token) or ARGUMENT_LABELS.get(token) or token.replace("_", " ")

    return _SNAKE_TOKEN.sub(replace, _PATSY_TERM.sub(r"\1", text))


# ---------------------------------------------------------------- last plan, for the page (no identifiers, no state names)
STEP_STATE_LABELS = {"SUPPORTED": "executable", "NEEDS_INFORMATION": "clarification needed", "NOT_APPLICABLE": "not applicable",
                     "UNSUPPORTED": "not available in the assistant"}
PLAN_SUPPORT_LABELS = {"complete": "complete", "partial": "partial", "pending": "waiting for information",
                       "none": "not executable"}


def plan_view(summary: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """User-readable form of a plan summary: a sentence and one row per step (method, state, note)."""
    support = PLAN_SUPPORT_LABELS.get(str(summary.get("support")).lower(), "")
    rows = [{"Method": step["metodo"], "Status": STEP_STATE_LABELS.get(step["esito"], "not executable"),
             "Note": humanize(step.get("motivo") or "")} for step in summary.get("steps", [])]
    return (f"Plan of the last request: {support}." if support else "Plan of the last request."), rows
