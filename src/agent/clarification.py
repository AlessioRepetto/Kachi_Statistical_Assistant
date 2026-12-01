"""Clarification questions derived from the parameter contracts of the registered capabilities (remediation D4).

Only required parameters that are missing or invalid are asked; optional parameters use their default, which is
declared; proposed values are only the allowed ones (columns of the requested type, existing group levels, enumerated
choices). The model contributes nothing here except the recognised variables and the ambiguity between capabilities."""
from __future__ import annotations

from typing import Any

from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.capability_registry import CAPABILITIES, Capability, get_capability
from src.agent.contracts import ParameterSpec
from src.agent.framing import advance_text, outcome_question
from src.agent.planning import CAPABILITY_OPERATION, PROJECTION_OPERATIONS
from src.agent.presentation import ARGUMENT_LABELS, CHOICE_LABELS, PARAMETER_LABELS, format_number, join_names
from src.agent.schemas import IssueCode


MAX_GROUP_LEVELS = 30
CATEGORY_ORDER = ("descriptive", "graphics", "statistics", "hypothesis_test", "quality", "doe")
MODE_CATEGORIES = {"visual": ("graphics",), "descriptive": ("descriptive", "graphics"),
                   "inferential": ("hypothesis_test", "statistics"), "modeling": ("statistics",)}
EXAMPLES_PER_CATEGORY = 2
MAX_EXAMPLES = 6



def dataset_columns(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    return list(metadata.get("columns", [])) if isinstance(metadata, dict) else []


def column_options(spec: ParameterSpec, capability: Capability, columns: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Label and names of the columns allowed for `spec` (never all columns when the contract asks for a type)."""
    level_targets = {item.level_of for item in capability.parameters if item.level_of}
    if spec.kind == "numeric_column" or (spec.kind == "column_list" and spec.column_type == "numeric"):
        return "Available numeric columns", [c["name"] for c in columns if c.get("inferred_type") == "numeric"]
    if spec.name in level_targets:
        names = [c["name"] for c in columns if c.get("inferred_type") != "datetime"
                 and c.get("distinct_values", 0) <= MAX_GROUP_LEVELS]
        return "Columns with few distinct values, suitable for defining the groups", names
    return "Available columns", [c["name"] for c in columns]


def _options_text(label: str, names: list[str]) -> str:
    return f"{label}: {join_names(names)}." if names else "There are no columns in the dataset suitable for this request."


def _need(issue: dict[str, Any], spec: ParameterSpec | None, capability: Capability | None,
          columns: list[dict[str, Any]]) -> str:
    code = issue["code"]
    details = issue.get("details", {})
    if capability is not None and spec is None and issue.get("field") == "columns":
        kind = PROJECTION_OPERATIONS.get(CAPABILITY_OPERATION.get(capability.id))
        names = [c["name"] for c in columns if (c.get("inferred_type") == "numeric") == (kind == "numeric")]
        label = "Available numeric columns" if kind == "numeric" else "Available non-numeric columns"
        return f"{issue['message']} {_options_text(label, names)}" if kind else issue["message"]
    if spec is None or capability is None:
        return issue["message"]
    if code == IssueCode.MISSING_PARAMETER.value:
        text = spec.question
    elif code == IssueCode.INVALID_PARAMETER.value:
        generic = issue["message"].startswith("Parameter '")
        text = (f"The specified value is not valid. {spec.question}" if generic
                else f"{issue['message']} {spec.question}")
    elif issue["message"].strip() == spec.question.strip():
        text = spec.question
    else:
        text = f"{issue['message']} {spec.question}"
    extras = []
    if spec.choices:
        extras.append("Allowed values: " + ", ".join(CHOICE_LABELS.get(item, item) for item in spec.choices) + ".")
    if spec.kind in {"numeric_column", "column", "column_list"} and code != IssueCode.INVALID_PARAMETER.value:
        extras.append(_options_text(*column_options(spec, capability, columns)))
    levels = details.get("available_levels")
    if levels:
        extras.append("Available values: " + join_names(list(map(str, levels)), limit=20) + ".")
    return " ".join([text, *extras])


def defaults_statement(capability: Capability, supplied: set[str], asked: set[str]) -> str | None:
    """Declares the default of every labelled optional parameter the user did not provide."""
    parts = []
    for spec in capability.parameters:
        if spec.required or spec.default is None or spec.name in supplied or spec.name in asked:
            continue
        label = PARAMETER_LABELS.get(spec.name)
        if label is None:
            continue
        value = CHOICE_LABELS.get(spec.default, spec.default) if isinstance(spec.default, str) else spec.default
        parts.append(f"{label} {format_number(value)}")
    return "For the rest I will use the default values: " + "; ".join(parts) + "." if parts else None


def parameter_clarification(state: dict[str, Any]) -> str:
    """Question for the required parameters that are missing or invalid in the approved plan steps."""
    columns = dataset_columns(state.get("dataset_metadata", {}))
    plan = state.get("plan")
    lines: list[str] = []
    names: list[str] = []
    asked: dict[str, set[str]] = {}
    capabilities: dict[str, Capability] = {}
    for issue in state.get("validation_errors", []):
        step = plan.step(issue.get("step_id")) if plan and issue.get("step_id") else None
        capability = get_capability(step.capability_id if step else state.get("capability_id"))
        spec = {item.name: item for item in capability.parameters}.get(issue.get("field")) if capability else None
        line = "- " + _need(issue, spec, capability, columns)
        if line not in lines:
            lines.append(line)
        if capability is not None:
            if capability.name not in names:
                names.append(capability.name)
            key = step.step_id if step else "-"
            capabilities[key] = capability
            asked.setdefault(key, set()).add(issue.get("field") or "")
    intro = "To continue" + (f" with {' and '.join(names[:2])}" if names else "") + " I still need:"
    text = intro + "\n" + "\n".join(lines)
    key, capability = next(iter(capabilities.items()), (None, None))
    if capability is not None:
        supplied = set(state.get("step_collected", {}).get(key, {})) | set(state.get("collected_arguments", {}))
        defaults = defaults_statement(capability, supplied, asked.get(key, set()))
        if defaults:
            text += "\n" + defaults
    return text


def suggested_capabilities(variable_types: list[str], mode: str) -> list[str]:
    """Names of registered analyses that fit the recognised variables and the declared response mode."""
    categories = MODE_CATEGORIES.get(mode, CATEGORY_ORDER)
    names: list[str] = []
    for category in categories:
        added = 0
        for capability in CAPABILITIES:
            if capability.category != category or not capability.dataset_required:
                continue
            required = [item for item in capability.parameters
                        if item.required and item.kind in {"numeric_column", "column", "column_list"}]
            needed = sum(max(item.min_items, 1) if item.kind == "column_list" else 1 for item in required)
            numeric = sum(1 for item in required if item.kind == "numeric_column")
            if variable_types and (needed > len(variable_types) or numeric > variable_types.count("numeric")):
                continue
            names.append(capability.name)
            added += 1
            if mode != "visual" and added >= EXAMPLES_PER_CATEGORY:
                break
    return names[:MAX_EXAMPLES]


def goal_clarification(state: dict[str, Any]) -> str:
    """Question for an analysis request whose objective is unclear, built from the recognised variables and mode."""
    interpretation = state.get("interpretation", {}) or {}
    frame = state.get("problem_frame") or {}
    if frame.get("advance"):
        return advance_text(frame)
    if frame.get("broad") and not frame.get("primary_outcome"):
        return outcome_question(list(interpretation.get("target_variables", [])))
    columns = dataset_columns(state.get("dataset_metadata", {}))
    types = {c["name"]: c.get("inferred_type") for c in columns}
    stated = list(interpretation.get("target_variables", []))
    variables = [name for name in stated if name in types]
    unknown = [name for name in stated if types and name not in types]
    mode = interpretation.get("response_mode", "unspecified")
    options = suggested_capabilities([types[name] for name in variables], mode)
    prefix = (f"The dataset has no column {join_names(unknown)}. " if unknown else "")
    if variables:
        what = "which chart you want to see" if mode == "visual" else "what you want to know"
        text = prefix + f"I recognized {join_names(variables)}, but not {what}."
        return text + (" For example: " + ", ".join(options) + "." if options else "")
    text = prefix + "Which variable do you want to analyze and what do you want to know?"
    if options:
        text += " For example: " + ", ".join(options) + "."
    if columns:
        numeric = [c["name"] for c in columns if c.get("inferred_type") == "numeric"]
        other = [c["name"] for c in columns if c.get("inferred_type") != "numeric"]
        text += f" Numeric columns: {join_names(numeric, 10)}. Other columns: {join_names(other, 10)}."
    return text


def capability_choice_question(candidates: list[str]) -> str:
    names = [get_capability(item).name for item in candidates if get_capability(item)]
    return "Which analysis do you want to run: " + " or ".join(names) + "?"


def order_column_options(columns: list[dict[str, Any]]) -> str:
    names = [c["name"] for c in columns if c.get("inferred_type") in {"numeric", "datetime"}]
    return _options_text("Columns usable for the order (numeric or date/time)", names) if columns else ""


def describe_arguments(capability: Capability, arguments: dict[str, Any]) -> str:
    """Short English description of approved arguments: columns first, then labelled values (no internal names)."""
    columns: list[str] = []
    values: list[str] = []
    for spec in capability.parameters:
        if spec.name not in arguments or arguments[spec.name] is None:
            continue
        value = arguments[spec.name]
        if spec.kind in {"numeric_column", "column", "column_list"}:
            columns.extend(value if isinstance(value, list) else [value])
        elif spec.kind in {"scalar", "number", "integer", "probability"}:
            label = ARGUMENT_LABELS.get(spec.name) or PARAMETER_LABELS.get(spec.name)
            if label:
                values.append(f"{label} {format_number(value)}")
    parts = []
    if columns:
        parts.append("columns " + join_names([str(item) for item in dict.fromkeys(columns)], 6))
    return ", ".join([*parts, *values])


# ---------------------------------------------------------------- the work in progress, in the user's words
def _method_names(operations: list[str]) -> str:
    names = [OPERATION_REGISTRY[item].method_name for item in dict.fromkeys(operations) if item in OPERATION_REGISTRY]
    return join_names(names, 5)


def activity_lines(pending: Any) -> list[str]:
    """What the assistant is waiting for, derived only from the current pending request (a PendingRequest or its dump).

    No identifier, state name or plan id is shown; the sentences restate what was offered or asked."""
    if not pending:
        return []
    data = pending if isinstance(pending, dict) else pending.model_dump(mode="json")
    steps = data.get("plan_steps") or []
    operations = [step["operation"] for step in steps]
    methods = _method_names(operations) or (get_capability(data.get("capability_id")).name if get_capability(data.get("capability_id")) else "")
    awaiting = data.get("awaiting")
    if awaiting == "approval":
        return [f"Proposal waiting for your consent: {methods}. It has not been run yet; write “proceed” to run it.",
                *_what_is_still_to_say(data)]
    if awaiting == "confirmation":
        return [f"Waiting for your confirmation for: {methods}. Nothing has been run."]
    lines = []
    if awaiting == "dataset":
        lines.append(f"Waiting for a dataset for: {methods or 'the current request'}.")
    elif awaiting == "table":
        lines.append(f"Waiting for a structured table for: {methods or 'the current request'}.")
    elif awaiting == "goal" or awaiting == "capability":
        lines.append("Waiting for a clarification on the objective" + (f" ({methods})." if methods else "."))
    else:
        capability = get_capability(data.get("capability_id"))
        lines.append(f"Current request: {methods or 'analysis'}.")
        missing = []
        for name in data.get("missing_fields") or []:
            spec = next((item for item in (capability.parameters if capability else ()) if item.name == name), None)
            missing.append(PARAMETER_LABELS.get(name) or (spec.description if spec and spec.description else name.replace("_", " ")))
        if missing:
            lines.append("I still need: " + ", ".join(dict.fromkeys(missing)) + ".")
    lines.extend(_what_is_still_to_say(data))
    return lines


def _what_is_still_to_say(data: dict[str, Any]) -> list[str]:
    capability = get_capability(data.get("capability_id"))
    collected = data.get("collected_arguments") or {}
    given = describe_arguments(capability, collected) if capability and collected else ""
    return [f"Already specified: {given}."] if given else []


def replacement_notice(previous: Any, plan: Any) -> str | None:
    """Sentence that tells the user the work that was waiting is left aside because a new request took its place."""
    if not previous:
        return None
    data = previous if isinstance(previous, dict) else previous.model_dump(mode="json")
    old = _method_names([step["operation"] for step in data.get("plan_steps") or []])
    new = _method_names([step.operation for step in plan.steps]) if plan is not None else ""
    if not old or not new:
        return None
    return f"All right, I am setting aside the waiting work ({old}) and moving on to: {new}."
