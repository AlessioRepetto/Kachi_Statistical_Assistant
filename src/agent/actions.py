"""Whitelisted application actions (report, dataset preparation, downloads). They are not statistical evidence.

The model may only propose a registered action id with typed arguments; Python validates them (the chat also checks
that the request is quoted from the user's current message) and runs the action through ports supplied by the page.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from src.agent.artifacts import ArtifactEntry, ArtifactStore
from src.agent.capability_registry import get_capability
from src.agent.contracts import ParameterSpec
from src.agent.dataset_actions import format_preparation_summary, prepare_dataset
from src.agent.rendering import figures_for, tables_for
from src.data.dates import DERIVED_PARTS


MAX_REPORT_ITEMS_FROM_ASSISTANT = 50
DESIGN_CAPABILITY = "doe_full_factorial_2level_design"


class ActionRefused(Exception):
    """A user-correctable condition: the message is shown as a question/limit and nothing was changed."""


@dataclass
class ActionPorts:
    """Operations on the application state, injected by the page (the agent never touches Streamlit)."""

    report_items: Callable[[], list[dict[str, Any]]] | None = None
    report_add: Callable[[dict[str, Any]], None] | None = None
    report_metadata: Callable[[dict[str, Any]], None] | None = None
    report_comment: Callable[[int, str], None] | None = None
    report_move: Callable[[int, str], None] | None = None
    report_remove: Callable[[int], None] | None = None
    report_clear: Callable[[], None] | None = None
    report_summary_append: Callable[[str], None] | None = None
    prepared_get: Callable[[], tuple[pd.DataFrame, dict[str, Any]] | None] | None = None
    prepared_set: Callable[[pd.DataFrame, dict[str, Any]], None] | None = None
    prepared_clear: Callable[[], None] | None = None
    dataset_replace: Callable[[pd.DataFrame], None] | None = None


@dataclass
class ActionContext:
    data: pd.DataFrame | None
    artifacts: ArtifactStore | None
    ports: ActionPorts | None
    user_request: str = ""
    selector: dict[str, Any] | None = None


@dataclass(frozen=True)
class AppAction:
    id: str
    name: str
    description: str
    parameters: tuple[ParameterSpec, ...]
    executor: Callable[[ActionContext, dict[str, Any]], dict[str, Any]]

    def prompt_summary(self) -> dict[str, Any]:
        return {"id": self.id, "description": self.description,
                "parameters": [spec.prompt_summary() for spec in self.parameters]}


def _port(ports: ActionPorts | None, name: str):
    function = getattr(ports, name, None) if ports is not None else None
    if function is None:
        raise ActionRefused("This action is not available in the current context of the application.")
    return function


def _listing(store: ArtifactStore, limit: int = 10) -> str:
    return "; ".join(f"{item['id']} ({item['label']})" for item in store.summaries(limit=limit))


def resolve_selector(store: ArtifactStore, selector: dict[str, Any], user_request: str) -> ArtifactEntry:
    """Python resolution of the model's typed reference on the artifact store (never a textual-proximity guess)."""
    kind = selector.get("kind")
    if kind == "id":
        artifact_id = selector.get("artifact_id")
        entry = store.get(artifact_id) if isinstance(artifact_id, str) and artifact_id in user_request else None
        if entry is None:
            raise ActionRefused("The specified result does not exist in the session. Available: " + _listing(store) + ".")
        return entry
    if kind == "latest":
        latest = store.latest_plan_ids()
        if len(latest) == 1:
            return store.get(latest[0])
        raise ActionRefused("Which result do you want to use? " + _listing(store))
    if kind in {"latest_of_capability", "latest_of_category"}:
        wanted = selector.get("capability_id") if kind == "latest_of_capability" else selector.get("category")
        for key in reversed(store.ids()):
            entry = store.get(key)
            capability = get_capability(entry.capability_id)
            value = entry.capability_id if kind == "latest_of_capability" else (capability.category if capability else None)
            if value == wanted:
                return entry
        raise ActionRefused("There are no matching results in the session. Available: " + _listing(store) + ".")
    raise ActionRefused("I did not understand which result you mean. Available: " + _listing(store) + ".")


def _artifact(ctx: ActionContext, args: dict[str, Any], *, design_only: bool = False) -> ArtifactEntry:
    store = ctx.artifacts
    if store is None or not len(store):
        raise ActionRefused("There are no validated results available in the session: run an analysis first.")
    selector = ctx.selector
    artifact_id = args.get("artifact_id")
    if selector is None and isinstance(artifact_id, str):
        if artifact_id not in ctx.user_request:  # an identifier counts only if the user typed it
            raise ActionRefused("The specified result does not exist in the session. Available: " + _listing(store) + ".")
        selector = {"kind": "id", "artifact_id": artifact_id}
    if selector is not None:
        entry = resolve_selector(store, selector, ctx.user_request)
        if design_only and entry.capability_id != DESIGN_CAPABILITY:
            raise ActionRefused("The specified result is not a DOE plan.")
        return entry
    if design_only:
        for key in reversed(store.ids()):
            if store.get(key).capability_id == DESIGN_CAPABILITY:
                return store.get(key)
        raise ActionRefused("No DOE plan has been generated in the session.")
    return resolve_selector(store, {"kind": "latest"}, ctx.user_request)


def build_report_item(entry: ArtifactEntry, comment: str | None = None) -> dict[str, Any]:
    """Report entry built only from the validated payload and local artifact (never from model prose)."""
    capability = get_capability(entry.capability_id)
    payload = entry.payload
    tables = dict(tables_for(entry))
    if entry.capability_id == DESIGN_CAPABILITY and "plan" in entry.native:
        tables = {"doe_plan": entry.native["plan"], "factors": entry.native["factors"]}
    text = payload["deterministic_interpretation"]
    if payload.get("warnings"):
        text += "\n\nWarnings:\n" + "\n".join(f"- {item}" for item in payload["warnings"])
    if capability is not None:
        text += "\n\nLimitations:\n" + "\n".join(f"- {item}" for item in capability.limitations)
    return {
        "title": capability.name if capability else entry.capability_id,
        "module": "AI Assistant",
        "description": f"{entry.label} (validated result {entry.id})",
        "interpretation": text,
        "tables": tables,
        "figures": dict(figures_for(entry)),
        "metadata": {"assistant_artifact_id": entry.id, "capability_id": entry.capability_id,
                     "arguments": json.dumps(entry.arguments, ensure_ascii=False, default=str)},
        "user_comment": comment or "",
    }


def add_results(entries: list[ArtifactEntry], items: list[dict[str, Any]], add: Callable[[dict[str, Any]], None],
                comment: str | None = None) -> dict[str, list[ArtifactEntry]]:
    """The one rule that adds results to the report, for the result's button, «Add all» and the assistant: the results
    in the order given; those already in the report are skipped (their comment and place unchanged); every new item is
    prepared before any is written, then added at the end up to MAX_REPORT_ITEMS_FROM_ASSISTANT items of the
    assistant in the report. Returns the results added, already present and left out by the limit."""
    present = {(item.get("metadata") or {}).get("assistant_artifact_id") for item in items}
    unique = list({entry.id: entry for entry in entries}.values())
    new = [entry for entry in unique if entry.id not in present]
    try:
        prepared = [build_report_item(entry, comment) for entry in new]
    except Exception as exc:
        raise ActionRefused("A result could not be prepared for the report: nothing was added.") from exc
    mine = sum(1 for item in items if "assistant_artifact_id" in (item.get("metadata") or {}))
    room = max(0, MAX_REPORT_ITEMS_FROM_ASSISTANT - mine)
    for item in prepared[:room]:
        add(item)
    return {"added": new[:room], "present": [entry for entry in unique if entry.id in present], "left_out": new[room:]}


def _labels(entries: list[ArtifactEntry]) -> str:
    return ", ".join(f"“{entry.label}”" for entry in entries)


def added_message(outcome: dict[str, list[ArtifactEntry]]) -> str:
    """The outcome of an addition, in English like the other outcomes (the chat translates it)."""
    lines = []
    if outcome["added"]:
        lines.append(f"Added to the report: {_labels(outcome['added'])} (with tables, charts, warnings and limitations). "
                     "The report is visible and downloadable from the “Report” panel.")
    if outcome["present"]:
        lines.append(f"Already in the report, not added again: {_labels(outcome['present'])}.")
    if outcome["left_out"]:
        lines.append(f"Not added: {len(outcome['left_out'])} of the results asked for ({_labels(outcome['left_out'])}), "
                     f"because the report already holds {MAX_REPORT_ITEMS_FROM_ASSISTANT} items added by the assistant.")
    return "\n\n".join(lines)


def left_out_line(outcome: dict[str, list[ArtifactEntry]]) -> str | None:
    """The English line under the page's button when the limit left results out."""
    count = len(outcome["left_out"])
    return None if not count else (f"Not added: {count} of the results, because the report already holds "
                                   f"{MAX_REPORT_ITEMS_FROM_ASSISTANT} items added by the assistant.")


def report_add_result(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    items = _port(ctx.ports, "report_items")()
    add = _port(ctx.ports, "report_add")
    ids = (ctx.selector or {}).get("artifact_ids")  # the results the chat resolved, in the order of the chat
    if ids is None:
        entries = [_artifact(ctx, args)]
    else:
        entries = [ctx.artifacts.get(key) if ctx.artifacts is not None else None for key in ids]
        if not entries or any(entry is None for entry in entries):
            raise ActionRefused("A result asked for is no longer available in the session (removed or invalidated): "
                                "nothing was added.")
    outcome = add_results(entries, items, add, args.get("comment"))
    return {"message": added_message(outcome), "report_changed": bool(outcome["added"]),
            **({"ui": "report_panel"} if outcome["added"] else {})}


def _index(ctx: ActionContext, args: dict[str, Any]) -> int:
    items = _port(ctx.ports, "report_items")()
    position = args["item_index"]
    if not 1 <= position <= len(items):
        raise ActionRefused(f"The report contains {len(items)} items: specify a number from 1 to {len(items)}." if items
                            else "The report is empty.")
    return position - 1


def report_update_metadata(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    changes = {key: args[key] for key in ("title", "project_name", "author", "dataset_name", "context") if args.get(key)}
    if not changes:
        raise ActionRefused("Specify at least one metadata item to set: title, project name, author, dataset or context.")
    _port(ctx.ports, "report_metadata")(changes)
    return {"message": "Report metadata updated: " + ", ".join(changes) + ".", "report_changed": True}


def report_set_comment(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    position = _index(ctx, args)
    _port(ctx.ports, "report_comment")(position, args["comment"])
    return {"message": f"Comment saved for report item {position + 1}.", "report_changed": True}


def report_move_item(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    position = _index(ctx, args)
    size = len(_port(ctx.ports, "report_items")())
    if (args["direction"] == "up" and position == 0) or (args["direction"] == "down" and position == size - 1):
        raise ActionRefused("The item is already at the indicated extreme position.")
    _port(ctx.ports, "report_move")(position, args["direction"])
    return {"message": f"Item {position + 1} moved {'up' if args['direction'] == 'up' else 'down'}.",
            "report_changed": True}


def report_remove_item(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    position = _index(ctx, args)
    _port(ctx.ports, "report_remove")(position)
    return {"message": f"Item {position + 1} removed from the report.", "report_changed": True}


def report_clear(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    count = len(_port(ctx.ports, "report_items")())
    if not count:
        raise ActionRefused("The report is already empty.")
    _port(ctx.ports, "report_clear")()
    return {"message": f"Report cleared ({count} items removed).", "report_changed": True}


# The executive summary is plain text (the HTML report escapes it): the Markdown marks of a chat answer would show.
_RULE = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_LINE_MARK = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>\s?)")
_BULLET = re.compile(r"^(\s*)[*+]\s+")
_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_CODE = re.compile(r"`([^`\n]+)`")
_STRONG = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EMPHASIS = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")


def plain_text(text: str) -> str:
    """The text without Markdown marks (headings, rules, quotes, bold, italics, code, links): the words and the
    line breaks stay, a bullet becomes «- »."""
    lines = []
    for line in text.strip().splitlines():
        if _RULE.match(line):
            continue
        line = _BULLET.sub(r"\1- ", _LINE_MARK.sub("", line))
        line = _EMPHASIS.sub(r"\1", _STRONG.sub(r"\2", _CODE.sub(r"\1", _LINK.sub(r"\1 (\2)", line))))
        lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def summary_block(text: str) -> str:
    """The block added at the end of the executive summary, by the assistant's action or by the page's button."""
    return f"Assistant observations ({datetime.now():%Y-%m-%d %H:%M}):\n{plain_text(text)}"


def in_summary(text: str, summary: str) -> bool:
    """True while the summary holds the text as it would be added (spaces aside): the button is then off."""
    words = " ".join(plain_text(text).split())
    return bool(words) and words in " ".join(summary.split())


def report_append_summary(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    text = plain_text(args["text"])
    if not text:
        raise ActionRefused("The text to add to the executive summary is empty: nothing was added.")
    _port(ctx.ports, "report_summary_append")(summary_block(text))
    quoted = "\n".join("> " + line for line in text.splitlines())
    return {"message": f"Added to the executive summary:\n\n{quoted}\n\nYou can edit it on the Report Builder page; "
                       "it is included in the HTML export.", "report_changed": True, "ui": "report_panel"}


def report_show(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    count = len(_port(ctx.ports, "report_items")())
    return {"message": f"The report contains {count} items. Preview and HTML/Excel export are in the “Report” panel "
                       "(the HTML shows at most 250 rows per table; the Excel contains the tables but not the charts).",
            "ui": "report_panel"}


def prepare_dataset_preview(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    if ctx.data is None:
        raise ActionRefused("To prepare a dataset, first upload one (CSV, XLSX or XLS).")
    try:
        prepared, summary = prepare_dataset(ctx.data, clean_names=args["clean_column_names"],
                                            convert_types=args["convert_types"],
                                            date_columns=args.get("date_columns") or (),
                                            date_parts=args.get("date_parts") or ())
    except ValueError as exc:
        raise ActionRefused(str(exc)) from exc
    _port(ctx.ports, "prepared_set")(prepared, summary)
    return {"message": format_preparation_summary(summary) + " To use it, explicitly ask to apply the preparation "
                       "(or use the button in the “Dataset” panel); until you do, the analyses use the original dataset.",
            "ui": "dataset_panel"}


def apply_prepared_dataset(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    pending = _port(ctx.ports, "prepared_get")()
    if pending is None:
        raise ActionRefused("There is no prepared copy to apply: ask for the preparation preview first.")
    _port(ctx.ports, "dataset_replace")(pending[0])
    _port(ctx.ports, "prepared_clear")()
    return {"message": "The preparation was applied to the shared dataset. Pending arguments, evidence and results "
                       "linked to the previous dataset have been invalidated.", "dataset_replaced": True}


def discard_prepared_dataset(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    if _port(ctx.ports, "prepared_get")() is None:
        raise ActionRefused("There is no prepared copy to discard.")
    _port(ctx.ports, "prepared_clear")()
    return {"message": "Prepared copy discarded: the shared dataset is unchanged."}


def offer_download(ctx: ActionContext, args: dict[str, Any]) -> dict[str, Any]:
    if args["what"] == "dataset":
        if ctx.data is None:
            raise ActionRefused("There is no loaded dataset to download.")
        downloads = [{"kind": "dataset_csv", "label": "Current dataset (CSV)"}]
        message = "The current dataset is available in the “Download” panel (CSV)."
    else:
        entry = _artifact(ctx, args, design_only=True)
        downloads = [{"kind": "doe_plan_csv", "artifact_id": entry.id, "label": "DOE plan (CSV)"},
                     {"kind": "doe_plan_xlsx", "artifact_id": entry.id, "label": "DOE plan (Excel)"}]
        message = ("The DOE plan is available in the “Download” panel (CSV and Excel). It contains experimental settings, "
                   "not measurements, and does not replace the uploaded dataset.")
    return {"message": message, "downloads": downloads, "ui": "download_panel"}


def _spec_index(name: str = "item_index") -> ParameterSpec:
    return ParameterSpec(name, "integer", minimum=1, maximum=1000, description="Report item number (from 1).",
                         question="Which report item (number)?")


def _optional_text(name: str, description: str, maximum: int = 200) -> ParameterSpec:
    return ParameterSpec(name, "text", required=False, nullable=True, maximum=maximum, description=description,
                         question=f"Which value for “{name}”?")


ARTIFACT_ID = ParameterSpec("artifact_id", "text", required=False, nullable=True, maximum=40,
                            description="Identifier of the result, valid only if the user wrote it; in the other "
                                        "cases the result is indicated with artifact_selector.",
                            question="Which result do you want to use?")


ACTIONS = tuple((
    AppAction("report_add_result", "Add results to the report",
              "Adds validated results of the session to the report (tables, charts, warnings and limitations).",
              (ARTIFACT_ID, _optional_text("comment", "Optional manual comment of the item.", 1000)),
              report_add_result),
    AppAction("report_update_metadata", "Set the report metadata",
              "Sets the title, project name, author, dataset or context of the report.",
              (_optional_text("title", "Report title."), _optional_text("project_name", "Project name."),
               _optional_text("author", "Author."), _optional_text("dataset_name", "Dataset name."),
               _optional_text("context", "Project context/objective.", 2000)),
              report_update_metadata),
    AppAction("report_set_comment", "Comment on a report item", "Saves a manual comment on a report item.",
              (_spec_index(), ParameterSpec("comment", "text", maximum=1000, description="Comment text.",
                                            question="Which comment do you want to save?")),
              report_set_comment),
    AppAction("report_move_item", "Move a report item", "Moves a report item up or down.",
              (_spec_index(), ParameterSpec("direction", "choice", choices=("up", "down"),
                                            description="up (upwards) or down (downwards).",
                                            question="Do you want to move it up or down?")),
              report_move_item),
    AppAction("report_remove_item", "Remove a report item", "Removes a report item.", (_spec_index(),),
              report_remove_item),
    AppAction("report_clear", "Clear the report", "Removes all the items of the report.", (), report_clear),
    AppAction("report_show", "Show the report", "Shows the report preview and how to export it to HTML or Excel.", (),
              report_show),
    AppAction("report_append_summary", "Add observations to the executive summary",
              "Appends the assistant's observations at the end of the report's executive summary.",
              (ParameterSpec("text", "text", maximum=3000,
                             description="Complete text to add at the end of the executive summary.",
                             question="Which observations do you want to add to the executive summary?"),),
              report_append_summary),
    AppAction("prepare_dataset_preview", "Dataset preparation preview",
              "Creates a copy of the dataset with column-name cleaning and/or type conversion, declaring the changes; "
              "it does not change the shared dataset.",
              (ParameterSpec("clean_column_names", "boolean", required=False, default=False,
                             description="True applies the column-name cleaning.", question="Clean the column names?"),
               ParameterSpec("convert_types", "boolean", required=False, default=False,
                             description="True tries the automatic type conversion.", question="Convert the types?"),
               ParameterSpec("date_columns", "column_list", required=False, nullable=True, max_items=10,
                             description="Date columns of the dataset from which the parts in date_parts are derived.",
                             question="From which date columns do you want the derived columns?"),
               ParameterSpec("date_parts", "choice_list", required=False, nullable=True, choices=DERIVED_PARTS,
                             max_items=len(DERIVED_PARTS),
                             description=("Derived columns to add for each of date_columns. Periods: date (calendar "
                                          "date), week_start (week starting on Monday), month_start (month with its "
                                          "year), hour_start (hour with its date). Numbers that repeat: year, quarter, "
                                          "month, iso_week, day (day of the month), weekday, hour, minute."),
                             question="Which derived date columns do you want?")),
              prepare_dataset_preview),
    AppAction("apply_prepared_dataset", "Apply the preparation to the shared dataset",
              "Replaces the shared dataset with the prepared copy (invalidates arguments, evidence and results).", (),
              apply_prepared_dataset),
    AppAction("discard_prepared_dataset", "Discard the prepared copy", "Discards the prepared copy without modifying the dataset.", (),
              discard_prepared_dataset),
    AppAction("offer_download", "Make a download available",
              "Makes the current dataset (CSV) or the generated DOE plan (CSV/Excel) available in the Download panel.",
              (ParameterSpec("what", "choice", choices=("dataset", "doe_plan"), description="dataset or doe_plan.",
                             question="What do you want to download: the current dataset or the DOE plan?"), ARTIFACT_ID),
              offer_download),
))

# Manual page (number) each application action belongs to: drives the chat availability shown by the help.
ACTION_PAGES = {"report_add_result": "14", "report_update_metadata": "14", "report_set_comment": "14",
                "report_move_item": "14", "report_remove_item": "14", "report_clear": "14", "report_show": "14",
                "report_append_summary": "14",
                "prepare_dataset_preview": "01", "apply_prepared_dataset": "01", "discard_prepared_dataset": "01",
                "offer_download": "01"}

ACTION_REGISTRY = {action.id: action for action in ACTIONS}
if len(ACTION_REGISTRY) != len(ACTIONS):
    raise RuntimeError("Action ids must be unique.")


def actions_prompt_payload() -> list[dict[str, Any]]:
    return [action.prompt_summary() for action in ACTIONS]
