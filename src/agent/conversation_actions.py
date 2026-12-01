"""Report and dataset-preparation actions of the conversational workflow: native signatures, the user's request quoted
from the current message, the results asked for (or buttons to choose the one a reference leaves open), confirmed
removals, a confirmed replacement of the
dataset and downloads offered in the «Download» panel. No list of words decides: the model judges the meaning of the
message in any language and Python checks only that the words it quotes are there.

The existing whitelisted actions (`actions.py`) and their executor node are reused.
"""
from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from src.agent.actions import ACTION_REGISTRY, DESIGN_CAPABILITY, ActionContext
from src.agent.dataset_actions import format_preparation_summary
from src.agent.capability_registry import CAPABILITIES, get_capability
from src.agent.conversation_tools import USER_LANGUAGE, USER_LANGUAGE_SCHEMA, parameter_schema
from src.agent.data_context import _normalized
from src.agent.grounding import SUMMARY_NUMBERS_NOTE, ungrounded_numbers
from src.agent.nodes.execute_action import execute_action_node
from src.agent.schemas import ArtifactSelector, Issue, IssueCode, WorkflowStatus
from src.agent.validation import dataset_fingerprint, resolve_spec_parameters


ADD = "report_add_result"
SUMMARY = "report_append_summary"
REPORT_ACTIONS = (ADD, "report_set_comment", "report_move_item", "report_remove_item", "report_clear", "report_show",
                  "report_update_metadata", SUMMARY)
PREVIEW, APPLY, DISCARD = "prepare_dataset_preview", "apply_prepared_dataset", "discard_prepared_dataset"
DATASET_ACTIONS = (PREVIEW, APPLY, DISCARD)
DOWNLOAD = "offer_download"
CHAT_ACTIONS = REPORT_ACTIONS + DATASET_ACTIONS + (DOWNLOAD,)
CONFIRMED_ACTIONS = frozenset({"report_remove_item", "report_clear", APPLY})
# Every chat action carries the user's words that ask for it, copied from the current message: Python checks only that
# they are there (same normalisation as the declared facts), whatever the language; the meaning is judged by the model.
USER_WORDS = "user_words"
MAX_USER_WORDS = 300
USER_WORDS_SCHEMA = {"type": "string", "maxLength": MAX_USER_WORDS,
                     "description": "The words of the user's current message that ask for this action, copied exactly "
                                    "as written, in the user's language (the request, or the user's short answer to "
                                    "the application's question). Required: without them nothing is done."}
QUOTE_MARKS = "\"'“”„«»‹›「」『』"
NOT_REQUESTED = ("The action “{name}” runs only on a request written in your current message, and I could not find it "
                 "there: no change was made.")
YOUR_REQUEST = "Your request: “{quote}”."
PREPARATION_QUESTION = ("In chat I can prepare a copy of the dataset with column-name cleaning, "
                        "automatic type conversion, columns derived from a date column (periods such as the calendar "
                        "date, the week or the month, or calendar numbers) or more of these; I do not modify values, "
                        "rows, missing values or outliers. Which preparation do you want? No change was made.")
APPLY_QUESTION = ("Do you want to apply this copy to the shared dataset? Results, evidence and proposals linked to the "
                  "current dataset will no longer be usable. Confirm or cancel with the buttons below; any message "
                  "leaves it aside in the “Dataset” panel, without applying it.")
DATASET_KEPT = ("All right, I am not applying the prepared copy: the shared dataset has not changed. The copy stays "
                "in the “Dataset” panel; you can ask to discard it.")
NO_DESIGN = ("There is no DOE plan generated in this session: first ask to create the plan, specifying factors and "
             "levels. No download prepared.")
MAX_LISTED = 10
CHOOSE_RESULT = ("Which result do you want to add to the report? Matching: {listing}. Choose it with the buttons below or "
                 "write which one; the report has not changed.")
CHOOSE_WITH_OTHERS = " The other results you asked for ({listing}) will be added with it."
SEVERAL_OPEN = ("Your request names results that each match several results of the session: {listing}. Tell me "
                "which ones you mean; the report has not changed.")

# One multiline guide per exposed action (AGENTS.md §2.1): purpose, use, parameters, exclusions, limits, return.
GUIDANCE = {
    ADD: """Adds validated results of this session to the report, with tables, charts, warnings and limitations: one call
adds every result the user asks for.
Use it only if the user explicitly asks to add, insert or save results in the report. A question on how to add a
result, or whether one is worth adding, is not a request: answer it and do not call the tool.
artifact_selector holds one reference for each result the user names, in their order: kind=latest only if the user
speaks of the last or of this result (with capability_id when they also name the analysis, for example “the last box
plot”); latest_of_capability if they name only the analysis; latest_of_category if they name only the type (for
example “the chart”); kind=all when they ask for all the results (for example “everything you computed”). “The
histogram and the Pareto” are two references.
If a reference matches more results do not pick one: the application shows them to the user as buttons. Results
already in the report are not added again.
artifact_id only if the user wrote it. comment only if the user asks for one, with the user's words: never add a
comment of yours.
It runs no analysis: do not combine it with calculations or consultations in the same message. The application writes the outcome.""",
    "report_set_comment": """Saves a manual comment on a report item, indicated by number (from 1).
Use it only if the user asks to comment on or annotate an item; comment is the text requested by the user.
If the item number is not clear omit it: the application will ask which item by showing the list.
It does not modify validated results. The application writes the outcome.""",
    "report_move_item": """Moves a report item one position up (up) or down (down).
Use it only if the user asks to move or reorder an item; item_index is the current number (from 1).
To bring the second item to first position: item_index=2, direction=up.
If the item is not clear omit it: the application will ask which one. The application writes the outcome.""",
    "report_remove_item": """Removes a report item, indicated by number (from 1).
Use it only if the user asks to remove, delete or take away an item. It is not immediate: the application
asks for confirmation and removes only after the user confirms it with the button in the chat.
A question asking your opinion is not a request: answer it and do not call the tool (for example “vale la pena
tenere la voce 3?”, “would the report read better without the Pareto chart?”, “¿sobra algún gráfico en el informe?”).
If the item is not clear omit it: the application will ask which one. The application writes the outcome.""",
    "report_clear": """Clears the report by removing all items.
Use it only if the user explicitly asks to clear or delete the whole report. It is not immediate:
the application asks for confirmation and clears only after the user confirms it with the button in the chat.
A question asking your opinion is not a request: answer it and do not call the tool (for example “lohnt es sich,
mit einem leeren Bericht neu anzufangen?”, “faudrait-il repartir d'un rapport vide ?”).
No parameters. The application writes the outcome.""",
    "report_show": """Indicates how many items the report contains and where to preview and export it (HTML or Excel).
Use it when the user asks to see, open or export the report. It changes nothing.
No parameters. The application writes the outcome.""",
    "report_update_metadata": """Sets the report metadata: title, project name, author, dataset name or context.
Use it only if the user asks to set or change one of these fields; indicate only the requested fields,
with the user's text. It does not modify the report items. The application writes the outcome.""",
    SUMMARY: """Adds a text at the end of the report's executive summary. It never replaces or deletes the existing
text, which you do not see.
Use it only if the user explicitly asks to add, insert or write observations, assessments or a summary in the
executive summary.
text is the complete text to add, written in the user's language and based only on the current validated results,
the facts declared by the user and what was discussed in the conversation; no number absent from the results or
from the user's messages.
If the user asks to rewrite, shorten or replace the executive summary, this action does not do it: it can only add.
Do not call it then; always tell the user that they can edit or replace the text by hand on the Report Builder page.
It is not a comment on a report item (use report_set_comment) nor the project context (use report_update_metadata).
Do not combine it with calculations or consultations in the same message. The application writes the outcome.""",
    PREVIEW: """Creates a copy of the dataset with column-name cleaning, automatic type conversion and/or columns
derived from date columns, and shows what changes (renamed columns, converted types, cells that became missing, date
columns converted or kept as text, derived columns added); the shared dataset does not change.
Name cleaning only removes leading and trailing spaces and gives a name to empty or “Unnamed” columns; the
conversion makes numeric the text columns with more than 95% of values that read as numbers (their other values
become missing), and makes dates the other text columns when one date format reads every value, without changing any
value (a column whose day and month order cannot be told, read only in part or with different time zones stays text).
Here the conversion uses the initial date options; the date format and the order of an ambiguous day and month are
chosen only in the “Dataset” panel of the page.
date_columns and date_parts add, for each named date column, the derived columns of date_parts, computed by the
application from the dates (no value changes). Periods (date, week_start, month_start, hour_start) hold the start of
each period, so different days, weeks, months or hours never share a value; the other parts are numbers that repeat
(the day of the month joins the same day of different months).
A period column helps only the tools that themselves join the rows with the same value into one sample or group: the
P chart of 0/1 rows (one sample per day or week), the grouped summary (a rate or a mean per month), the two-proportion
test from the dataset or an ANOVA with the period as group, the subgroups of the Xbar-R chart. It does not turn the rows
into one value per period used as an observation: an I-MR chart of daily means, the normality or histogram of daily
values, a correlation or regression between daily values, a paired test between days or a line of daily means run on a
summary table, asked in the analysis call itself (summary_table), which groups by the period of a date column without a
prepared column: do not prepare it for them. A capability is never computed on values per period. A table with one row
per day, week or unit asked by itself is not a preparation either: it is a summary table, asked with summary_table in an
analysis call that describes it (e.g. the numeric summary of the table).
Use it only if the user explicitly asks to clean the column names, to convert the types or to add derived date columns,
or asks for one of the analyses per period that a period column makes possible and the dataset has no column with that
period, and enable only the preparations needed. It is not for outliers, missing values, filters, imputations or renaming a single
column: these operations are not available. After the preview the application asks the user whether to apply the
copy. Do not combine it with calculations or consultations. The application writes the outcome.""",
    APPLY: """Replaces the shared dataset with the previously prepared copy.
Use it only if the user explicitly asks to apply the preparation. It is not immediate: the application shows the
changes and replaces the dataset only after the user confirms it with the button in the chat. After the replacement
results, evidence and proposals linked to the previous dataset are no longer usable.
No parameters. The application writes the outcome.""",
    DISCARD: """Discards the prepared copy without modifying the shared dataset.
Use it only if the user asks to discard or delete the prepared copy.
No parameters. The application writes the outcome.""",
    DOWNLOAD: """Makes the current dataset (what=dataset, CSV) or the DOE plan generated in the session
(what=doe_plan, CSV and Excel) available in the “Download” panel. Use it only if the user asks to download or export the
dataset or the DOE plan. For the report use report_show: it is exported to HTML or Excel from the “Report” panel.
It does not download the prepared copy or the analysis results. It changes nothing. The application writes the outcome.""",
}

ONE_SELECTOR = {"type": "object", "properties": {
    "kind": {"enum": ["latest", "latest_of_capability", "latest_of_category", "id", "all"]},
    "capability_id": {"type": "string", "maxLength": 60},
    "category": {"enum": sorted({cap.category for cap in CAPABILITIES})},
    "artifact_id": {"type": "string", "maxLength": 40}},
    "required": ["kind"], "additionalProperties": False}
# Required (live on 30 November 2026: with an optional field «add all the results» came with no reference in 6
# requests of 9, which the application reads as «any result» and turns into buttons).
SELECTOR_SCHEMA = {"anyOf": [ONE_SELECTOR, {"type": "array", "items": ONE_SELECTOR, "minItems": 1,
                                            "maxItems": MAX_LISTED}],
                   "description": "Required. The session results to add: kind=all when the user asks for all the "
                                  "results; otherwise one reference for each result the user names (kind=latest for "
                                  "the last result or this one)."}

# Text written by the model for the report: shown to the user when the action does not run, never lost.
DRAFT_FIELDS = {ADD: "comment", "report_set_comment": "comment", SUMMARY: "text"}
DRAFT_LENGTH_HINT = (" Write one to three complete sentences, roughly up to 300 characters; never cut off "
                     "a word or a sentence.")
DRAFT_LENGTH_HINTS = {SUMMARY: " Write complete paragraphs, up to about 2500 characters; never cut off a word or a "
                               "sentence."}
# Sentence ends of any script (user decision 2.15 of 2026-10-27): «. ! ? …» before a space or the end, and the
# characters Unicode marks as sentence terminators in other scripts («。», «！», «？», «।», «؟», «۔», «።»…), which
# are often not followed by a space.
TERMINATORS = ("\u0589\u061d\u061e\u061f\u06d4\u0700\u0701\u0702\u07f9\u0964\u0965\u104a\u104b\u1362\u1367"
               "\u1368\u166e\u1803\u1809\u203c\u203d\u2047\u2048\u2049\u2e2e\u3002\ua4ff\ua60e\ua60f\ua6f3"
               "\ua6f7\ufe52\ufe56\ufe57\uff01\uff0e\uff1f\uff61")
SENTENCE_END = re.compile(r"(?:[.!?…][»\"')\]]*(?=\s|$)|[" + TERMINATORS + r"][»\"')\]」』”’]*)")

def action_tool(action) -> dict[str, Any]:
    """Describe one whitelisted report action as a native tool.

    The arguments remain untrusted: Python checks the action id, the typed
    parameters of the action, that the user's words quoted in user_words are
    in the current message, and the referenced result or report item;
    removals, clearing and the replacement of the dataset wait for a button.
    Returns only the native function schema; nothing is executed here.
    """
    properties = {spec.name: parameter_schema(spec) for spec in action.parameters}
    properties[USER_WORDS] = USER_WORDS_SCHEMA
    properties[USER_LANGUAGE] = dict(USER_LANGUAGE_SCHEMA)  # the outcome is translated into it, as after a calculation
    if action.id in DRAFT_FIELDS and DRAFT_FIELDS[action.id] in properties:
        properties[DRAFT_FIELDS[action.id]]["description"] += DRAFT_LENGTH_HINTS.get(action.id, DRAFT_LENGTH_HINT)
    if action.id == ADD:
        properties["artifact_selector"] = SELECTOR_SCHEMA
    required = [USER_WORDS, USER_LANGUAGE, *(["artifact_selector"] if action.id == ADD else [])]
    return {"type": "function", "function": {"name": action.id, "description": GUIDANCE[action.id],
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}}


def action_tools() -> list[dict[str, Any]]:
    return [action_tool(ACTION_REGISTRY[action_id]) for action_id in CHAT_ACTIONS]


def quoted_request(words: Any, prompt: str) -> str | None:
    """The user's words quoted by the model, stripped of surrounding quotation marks, when they appear in the current
    message (case, spaces and apostrophes normalised as for the declared facts); None otherwise."""
    if not isinstance(words, str) or len(words) > MAX_USER_WORDS:
        return None
    words = words.strip().strip(QUOTE_MARKS).strip()
    return words if _normalized(words) and _normalized(words) in _normalized(prompt) else None


def _with_request(result: dict[str, Any], quote: str) -> dict[str, Any]:
    """An action that ran, or waits for its button, shows the user's words it was based on."""
    if result.get("status") != WorkflowStatus.OK and not result.get("pending_action"):
        return result
    return {**result, "final_response": f"{result['final_response']}\n\n{YOUR_REQUEST.format(quote=quote)}"}


def _work(status: WorkflowStatus, message: str, code: IssueCode | None = None, **extra) -> dict[str, Any]:
    issues = [Issue(code=code, message=message).model_dump(mode="json")] if code is not None else []
    return {"status": status, "action_turn": True, "validation_errors": issues, "final_response": message, **extra}


def _report_titles(ports) -> list[str] | None:
    items = getattr(ports, "report_items", None) if ports is not None else None
    return None if items is None else [str(item.get("title") or "Untitled") for item in items()]


def _items_listing(titles: list[str]) -> str:
    return "\n".join(f"{index}. {title}" for index, title in enumerate(titles[:30], 1))


def _results_listing(entries) -> str:
    return "; ".join(f"“{entry.label}”" for entry in entries[-MAX_LISTED:])


def _candidates(store, selector: ArtifactSelector) -> list:
    """Session results the model's reference can mean: «latest» is the last analysis run (the model uses it only when
    the user speaks of the last result), or the most recent result of the analysis it names with it; an analysis or a
    type alone means every result of it."""
    entries = [store.get(key) for key in store.ids()]
    if selector.kind == "latest" and selector.capability_id:
        return [entry for entry in entries if entry.capability_id == selector.capability_id][-1:]
    if selector.kind == "latest":
        return [store.get(key) for key in store.latest_plan_ids()]
    if selector.kind == "latest_of_capability":
        return [entry for entry in entries if entry.capability_id == selector.capability_id]
    return [entry for entry in entries
            if (cap := get_capability(entry.capability_id)) is not None and cap.category == selector.category]


def _in_order(store, ids) -> list[str]:
    """The ids once each, in the order of the chat (the order the results entered the session)."""
    order = {key: index for index, key in enumerate(store.ids())}
    return sorted(dict.fromkeys(ids), key=lambda key: order.get(key, len(order)))


def _resolve(store, raw: Any, prompt: str, present: set) -> tuple[list[str], list, str | None]:
    """The results the model's references name, in the order of the chat, or the question to ask. A reference that
    matches several results not yet in the report is left open: nothing is added and those results (at most
    MAX_LISTED) become buttons, the others found travel with the choice. A reference matching nothing, an id the user
    did not type or two references left open add nothing."""
    if store is None or not len(store):
        return [], [], None  # the action itself explains that no validated result exists
    everything = [store.get(key) for key in store.ids()]
    try:
        selectors = [None if item is None else ArtifactSelector.model_validate(item)
                     for item in (raw if isinstance(raw, list) and raw else [raw])]
    except ValidationError:
        return [], [], "I did not understand which result you mean. Available: " + _results_listing(everything) + "."
    ids, open_ = [], []
    for selector in selectors:
        if selector is None or selector.kind == "all":  # no reference: any result of the session may be meant
            candidates = everything
        elif selector.kind == "id":
            entry = store.get(selector.artifact_id) if selector.artifact_id and selector.artifact_id in prompt else None
            candidates = [entry] if entry is not None else []
        else:
            candidates = _candidates(store, selector)
        if not candidates:
            return [], [], ("There are no matching results in the session. Available: "
                            + _results_listing(everything) + ".")
        waiting = [entry for entry in candidates if entry.id not in present]
        if (selector is not None and selector.kind == "all") or len(candidates) == 1 or not waiting:
            ids += [entry.id for entry in candidates]  # all of them, the only one, or every one already in the report
        elif all([entry.id for entry in group] != [entry.id for entry in waiting[-MAX_LISTED:]] for group in open_):
            open_.append(waiting[-MAX_LISTED:])  # references leaving open the same results count once
    if len(open_) > 1:
        listed = list({entry.id: entry for group in open_ for entry in group}.values())
        return [], [], SEVERAL_OPEN.format(listing=_results_listing(listed))
    return _in_order(store, ids), (open_[0] if open_ else []), None


def _index_question(action, message: str, ports) -> str:
    titles = _report_titles(ports)
    if "item_index" not in {spec.name for spec in action.parameters} or not titles:
        return message
    return message + "\nReport items:\n" + _items_listing(titles) + "\nTell me which item (its number)."


def _execute(action, arguments: dict[str, Any], request: str, *, data, artifacts, ports,
             selector: dict[str, Any] | None = None) -> dict[str, Any]:
    state = {"action_id": action.id, "action_arguments": arguments, "user_request": request}
    result = execute_action_node(state, ActionContext(data, artifacts, ports, request, selector))
    message = result.get("final_response") or "\n".join(
        dict.fromkeys(issue.get("message", "") for issue in result.get("validation_errors", [])))
    if result["status"] != WorkflowStatus.OK:
        message = _index_question(action, message, ports)
    return {**result, "action_turn": True, "action_id": action.id, "final_response": message}


def _propose(action, arguments: dict[str, Any], request: str, ports) -> dict[str, Any]:
    titles = _report_titles(ports)
    if titles is None:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "This action is not available in the current context "
                     "of the application.", IssueCode.INVALID_ACTION, action_id=action.id)
    if not titles:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "The report is empty.", IssueCode.INVALID_ACTION, action_id=action.id)
    if action.id == "report_remove_item":
        position = arguments["item_index"]
        if not 1 <= position <= len(titles):
            message = _index_question(action, f"The report contains {len(titles)} items: specify a number from 1 to "
                                              f"{len(titles)}.", ports)
            return _work(WorkflowStatus.NEEDS_USER_INPUT, message, IssueCode.INVALID_ACTION, action_id=action.id)
        what = f"remove item {position} (“{titles[position - 1]}”) from the report"
    else:
        what = f"clear the report ({len(titles)} items)"
    message = (f"Do you really want to {what}? Confirm or cancel with the buttons below; any message cancels the "
               "request. The report has not changed yet.")
    pending = {"action_id": action.id, "arguments": arguments, "request": request, "titles": titles, "what": what}
    return _work(WorkflowStatus.NEEDS_USER_INPUT, message, action_id=action.id, pending_action=pending)


def _dataset_digest(data, ports) -> tuple[str | None, str | None]:
    """Fingerprints of the shared dataset and of the prepared copy: a confirmation applies only what was shown."""
    getter = getattr(ports, "prepared_get", None) if ports is not None else None
    prepared = getter() if getter is not None else None
    return (dataset_fingerprint(data, "dataset") if data is not None else None,
            dataset_fingerprint(prepared[0], "copy") if prepared is not None else None)


def _hold_apply(result: dict[str, Any], request: str, data, ports, text: str) -> dict[str, Any]:
    pending = {"action_id": APPLY, "arguments": {}, "request": request, "digest": _dataset_digest(data, ports),
               "what": "apply the prepared copy to the shared dataset"}
    return {**result, "final_response": f"{text}\n\n{APPLY_QUESTION}", "pending_action": pending}


def _preview(action, arguments: dict[str, Any], request: str, *, data, artifacts, ports) -> dict[str, Any]:
    """Preparation on a copy; when it changes something, the copy waits for a confirmation to be applied."""
    result = _execute(action, arguments, request, data=data, artifacts=artifacts, ports=ports)
    if result["status"] != WorkflowStatus.OK:
        return result
    summary = ports.prepared_get()[1]
    text = format_preparation_summary(summary)
    if not (summary["renamed"] or summary["converted"] or summary.get("added")):
        ports.prepared_clear()
        return {**result, "final_response": text + " The shared dataset remains the one in use."}
    return _hold_apply(result, request, data, ports, text)


def _propose_apply(action, request: str, *, data, ports) -> dict[str, Any]:
    getter = getattr(ports, "prepared_get", None) if ports is not None else None
    if getter is None or getattr(ports, "dataset_replace", None) is None:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "This action is not available in the current context "
                     "of the application.", IssueCode.INVALID_ACTION, action_id=action.id)
    prepared = getter()
    if prepared is None:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "There is no prepared copy to apply: first ask for a "
                     "preparation of the dataset (column-name cleaning or type conversion). The dataset has not "
                     "changed.", IssueCode.INVALID_ACTION, action_id=action.id)
    result = _work(WorkflowStatus.NEEDS_USER_INPUT, "", action_id=action.id, action_result={"ui": "dataset_panel"})
    return _hold_apply(result, request, data, ports, format_preparation_summary(prepared[1]))


def run_report_action(call: dict[str, Any], prompt: str, *, data, artifacts, ports) -> dict[str, Any]:
    """Validate one report or dataset-preparation action proposed by the model and run it, or hold it for confirmation.

    The proposal is untrusted: the name must be an exposed chat action, the
    arguments must satisfy its ParameterSpec contract, the user's words quoted
    in user_words must appear in the current message, and a referenced result
    must be unique in the session (otherwise the matching results are offered
    as buttons). Removing an item, clearing the report and replacing the
    dataset with a prepared copy return a pending action that runs only after a
    button; a preview changes only a copy. The outcome text is deterministic and
    repeats the user's quoted words.
    """
    name = call.get("name") if isinstance(call, dict) else None
    action = ACTION_REGISTRY.get(name) if name in CHAT_ACTIONS else None
    raw = call.get("args") if action is not None else None
    if action is None or not isinstance(raw, dict):
        return _work(WorkflowStatus.UNSUPPORTED, "The requested operation is not among those available in chat on the "
                     "report or the dataset. No change was made.", IssueCode.UNKNOWN_ACTION)
    arguments = dict(raw)
    # `_execute` belongs to the analytical signatures; on an action it authorises nothing, so it is dropped, not refused.
    arguments.pop("_execute", None)
    arguments.pop(USER_LANGUAGE, None)  # read before, with the other calls of the turn (`declared_language`)
    raw_selector = arguments.pop("artifact_selector", None) if action.id == ADD else None
    quote = quoted_request(arguments.pop(USER_WORDS, None), prompt)
    if set(arguments) - {spec.name for spec in action.parameters}:
        return _work(WorkflowStatus.BLOCKED, "The operation contains unexpected parameters: no change was made.",
                     IssueCode.INVALID_ACTION, action_id=action.id)
    if quote is None:
        return _work(WorkflowStatus.BLOCKED, NOT_REQUESTED.format(name=action.name), IssueCode.ACTION_NOT_EXPLICIT,
                     action_id=action.id)
    resolution = resolve_spec_parameters(action.parameters, arguments, data if action.id == PREVIEW else None)
    if not resolution.valid:
        message = _index_question(action, "\n".join(dict.fromkeys(issue.message for issue in resolution.issues)), ports)
        return _work(WorkflowStatus.NEEDS_USER_INPUT, message, IssueCode.INVALID_ACTION, action_id=action.id)
    if action.id == PREVIEW:
        approved = resolution.approved
        if not (approved["clean_column_names"] or approved["convert_types"] or approved.get("date_columns")
                or approved.get("date_parts")):
            return _work(WorkflowStatus.NEEDS_USER_INPUT, PREPARATION_QUESTION, IssueCode.INVALID_ACTION,
                         action_id=action.id)
        return _with_request(_preview(action, resolution.approved, prompt, data=data, artifacts=artifacts,
                                      ports=ports), quote)
    if action.id == APPLY:
        return _with_request(_propose_apply(action, prompt, data=data, ports=ports), quote)
    if action.id == DOWNLOAD and resolution.approved["what"] == "doe_plan" and not any(
            artifacts.get(key).capability_id == DESIGN_CAPABILITY for key in (artifacts.ids() if artifacts else [])):
        return _work(WorkflowStatus.NEEDS_USER_INPUT, NO_DESIGN, IssueCode.INVALID_ACTION, action_id=action.id)
    selector = None
    if action.id == ADD and not resolution.approved.get("artifact_id"):
        reader = getattr(ports, "report_items", None) if ports is not None else None
        present = {(item.get("metadata") or {}).get("assistant_artifact_id") for item in (reader() if reader else [])}
        ids, choices, question = _resolve(artifacts, raw_selector, prompt, present)
        if choices:
            text = CHOOSE_RESULT.format(listing=_results_listing(choices)) + (CHOOSE_WITH_OTHERS.format(
                listing=_results_listing([artifacts.get(key) for key in ids])) if ids else "")
            held = {"action_id": ADD, "arguments": resolution.approved, "request": prompt, "quote": quote,
                    "candidates": [{"id": entry.id, "label": entry.label} for entry in choices], "others": ids}
            return _work(WorkflowStatus.NEEDS_USER_INPUT, text, action_id=action.id, result_choice=held)
        if question:
            return _work(WorkflowStatus.NEEDS_USER_INPUT, question, IssueCode.INVALID_ACTION, action_id=action.id)
        if ids:
            selector = {"kind": "chosen", "artifact_ids": ids}
    if action.id in CONFIRMED_ACTIONS:
        return _with_request(_propose(action, resolution.approved, prompt, ports), quote)
    return _with_request(_execute(action, resolution.approved, prompt, data=data, artifacts=artifacts, ports=ports,
                                  selector=selector), quote)


def report_turn(calls: list[dict[str, Any]], prompt: str, *, data, artifacts, ports, sources=(), user_messages=(),
                profile=None) -> dict[str, Any]:
    """One report or dataset action per message, never mixed with calculations or consultations (nothing runs otherwise).
    The text added to the executive summary is checked for numbers like the prose (`sources`, `user_messages` and
    `profile` are what the model received); it stays added and a fixed note asks to check it."""
    if any(call.get("name") not in CHAT_ACTIONS for call in calls):
        return _work(WorkflowStatus.BLOCKED, "Report or dataset operations must be requested separately from "
                     "analyses and consultations: no analysis and no change were performed. First ask for "
                     "the analysis or the explanation, then the operation.", IssueCode.INVALID_ACTION)
    if len(calls) != 1:
        return _work(WorkflowStatus.BLOCKED, "Each report or dataset operation needs its own message: no change "
                     "was made. Ask for them in separate messages.", IssueCode.INVALID_ACTION)
    call = tidy_call(calls[0])
    result = with_draft(run_report_action(call, prompt, data=data, artifacts=artifacts, ports=ports), call, ports)
    if (call.get("name") == SUMMARY and result.get("status") == WorkflowStatus.OK and not result.get("draft_shown")
            and ungrounded_numbers(call["args"]["text"].strip(), sources, user_messages, profile)):
        result = {**result, "final_response": f"{result['final_response']}\n\n{SUMMARY_NUMBERS_NOTE}"}
    return result


def tidy_text(text: str, limit: int) -> str:
    """Shorten a text that exceeds `limit` or arrives cut («…con-») without ever breaking a word or a sentence:
    keep up to the last complete sentence, otherwise up to the last whole word followed by «…»."""
    text = text.strip()
    if len(text) <= limit and not text.endswith("-"):
        return text
    if len(text) > limit and text[limit].isspace():
        head = text[:limit].rstrip()  # the limit falls between two words
    else:
        head = text[:limit + 1]
        # drop the partial (or cut) last word; a script written without spaces is cut between characters
        head = head.rsplit(None, 1)[0] if re.search(r"\s", head) else head[:limit]
    ends = [match.end() for match in SENTENCE_END.finditer(head)]
    if ends:
        return head[:ends[-1]].strip()
    while head and len(head) > limit - 1:  # room for «…»
        head = head.rsplit(None, 1)[0] if re.search(r"\s", head) else ""
    head = head.rstrip(" ,;:-")
    return head + "…" if head else text[:limit - 1] + "…"


def _draft_limit(name: str, field: str) -> int:
    spec = next(spec for spec in ACTION_REGISTRY[name].parameters if spec.name == field)
    return int(spec.maximum or 2000)


def tidy_call(call: dict[str, Any]) -> dict[str, Any]:
    """The same call with its text for the user tidied to the action's own limit (nothing else changes)."""
    field = DRAFT_FIELDS.get(call.get("name"))
    args = call.get("args")
    if field is None or not isinstance(args, dict) or not isinstance(args.get(field), str):
        return call
    return {**call, "args": {**args, field: tidy_text(args[field], _draft_limit(call["name"], field))}}


def with_draft(result: dict[str, Any], call: dict[str, Any], ports) -> dict[str, Any]:
    """When a report action carrying text written for the user (a comment) does not run, show that text with the
    deterministic outcome instead of losing it. With an empty report nothing can be asked: the turn is an answer.
    A text for the executive summary goes with the answer (`summary_draft`): the page's button adds it as shown."""
    field = DRAFT_FIELDS.get(call.get("name"))
    text = (call.get("args") or {}).get(field) if field else None
    if (result.get("status") == WorkflowStatus.OK or result.get("pending_action") or not isinstance(text, str)
            or not text.strip()):
        return result
    draft = text.strip()[:_draft_limit(call["name"], field)]
    quoted = "\n".join("> " + line for line in draft.splitlines())
    if call.get("name") == SUMMARY:
        hint, extra = "To add it to the executive summary as it is, use the button below.", {"summary_draft": draft}
    elif call.get("name") == "report_set_comment" and _report_titles(ports) == []:
        hint, extra = "To save it in the report, first add the result to the report, then ask again for the comment.", {}
    else:
        hint, extra = "You can copy it, or repeat the request when the report operation is possible.", {}
    response = (f"{result['final_response']}\n\nPrepared text, not saved in the report:\n\n{quoted}\n\n{hint}")
    status = WorkflowStatus.OK if _report_titles(ports) == [] else result["status"]
    return {**result, "status": status, "final_response": response, "draft_shown": True, **extra}


def settle_pending_action(pending: dict[str, Any], confirmed: bool, *, data, artifacts, ports) -> dict[str, Any]:
    """The user's button on a held action (removal, clearing, dataset replacement): «Confirm» runs it if the report or
    the dataset have not changed since it was shown, «Cancel» drops it. Never calls the model."""
    action = ACTION_REGISTRY[pending["action_id"]]
    dataset = action.id == APPLY
    if not confirmed:
        return _work(WorkflowStatus.OK, DATASET_KEPT if dataset else "Request cancelled: the report has not changed.",
                     action_id=action.id)
    if dataset and _dataset_digest(data, ports) != pending["digest"]:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "The dataset or the prepared copy changed after the request: "
                     "for safety I applied nothing. Repeat the request if needed.", IssueCode.INVALID_ACTION,
                     action_id=action.id)
    if not dataset and _report_titles(ports) != pending["titles"]:
        return _work(WorkflowStatus.NEEDS_USER_INPUT, "The report changed after the request: for safety I did not "
                     "modify anything. Repeat the request if needed.", IssueCode.INVALID_ACTION, action_id=action.id)
    return _execute(action, pending["arguments"], pending["request"], data=data, artifacts=artifacts, ports=ports)


def settle_result_choice(pending: dict[str, Any], artifact_id: str | None, *, data, artifacts, ports) -> dict[str, Any]:
    """The user's button on the question «which result?»: the listed result is added to the report together with the
    other results the request named, in the order of the chat, except those already in the report; if one of them is
    no longer in the session nothing is added. «Cancel» (None) drops the request. Never calls the model."""
    if artifact_id is None:
        return _work(WorkflowStatus.OK, "Request cancelled: the report has not changed.", action_id=ADD)
    wanted = [*pending.get("others", []), artifact_id]
    ids = wanted if artifacts is None else _in_order(artifacts, wanted)
    result = _execute(ACTION_REGISTRY[ADD], pending["arguments"], pending["request"], data=data, artifacts=artifacts,
                      ports=ports, selector={"kind": "chosen", "artifact_ids": ids})
    return _with_request(result, pending["quote"])


def cancelled_notice(pending: dict[str, Any], ports=None) -> str:
    """Written after the new request ran: a copy discarded or replaced in the meantime is not said to remain."""
    if pending["action_id"] == APPLY:
        getter = getattr(ports, "prepared_get", None) if ports is not None else None
        remains = getter is not None and _dataset_digest(None, ports)[1] == pending["digest"][1]
        return ("The prepared copy was not applied: the shared dataset has not changed"
                + (" and the copy stays in the “Dataset” panel." if remains else "."))
    return f"The request to {pending['what']} was cancelled: the report has not changed."
