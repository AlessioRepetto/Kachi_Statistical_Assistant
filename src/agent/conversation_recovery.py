"""Recovery messages of the conversational workflow, ported from the previous workflow.

Python only: nothing here calls the model or executes anything. A recovered call (a corrected column, a recognised
call kept as a proposal) goes through `calls_to_plan` and every execution gate again when the user's button runs it.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any

from src.agent.application_guide import GUIDE_TOPICS
from src.agent.capability_registry import get_capability
from src.agent.clarification import describe_arguments
from src.agent.conversation_tools import MAX_STEPS, calls_to_plan


MODEL_FAILED = "The model did not complete the answer. No new calculation was performed."
GUIDE_INTRO = "In the meantime, the application guide is in the “User Guide” page; its sections are:"
# Translated in advance, with the first translation of the application's texts in a session (user decision 2.11 of
# LANGUAGE_INDEPENDENCE_PLAN.md): when the provider does not answer, no translation can be asked.
PRETRANSLATED = (MODEL_FAILED, GUIDE_INTRO)
CORRECTION_SIMILARITY = 0.85


class PlanEnvelopeError(ValueError):
    """The model's calls cannot form one batch: the message is a question for the user, `recognised` the valid calls
    kept as an unexecuted proposal."""

    def __init__(self, message: str, recognised: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.message, self.recognised = message, recognised


def normalize_phrase(text: str) -> str:
    """Accents, case, apostrophes and punctuation removed: for comparing column names, never for reading intent."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", plain.replace("’", " ").replace("'", " ")))


def _readable(calls: list[dict[str, Any]]) -> str:
    rows = []
    for call in calls:
        capability = get_capability(call.get("name"))
        arguments = {key: value for key, value in (call.get("args") or {}).items() if key != "_execute"}
        described = describe_arguments(capability, arguments) if capability is not None else ""
        rows.append(f"- {capability.name}" + (f": {described}" if described else ""))
    return "\n".join(rows)


def envelope_error(calls: list[dict[str, Any]], visible: list[str]) -> PlanEnvelopeError:
    """Targeted question when the calls cannot form one batch: too many calculations, or mixed/invalid calls."""
    analytical = [call for call in calls if isinstance(call, dict) and get_capability(call.get("name")) is not None]
    if len(calls) > MAX_STEPS:
        return PlanEnvelopeError(
            f"The request involves {len(calls)} calculations: in one message I run at most {MAX_STEPS} and I do not choose "
            "which ones to keep. Specify which to run first; we will do the others later. No calculation was "
            "run." + ("\nCalculations requested:\n" + _readable(analytical) if analytical else ""), [])
    recognised = []
    for call in analytical:
        candidate = {**call, "args": {**(call.get("args") or {}), "_execute": False}}
        try:
            calls_to_plan([candidate], visible)
        except ValueError:
            continue
        recognised.append(candidate)
    message = "I could not prepare the calculations consistently: no calculation was run."
    if recognised:
        message += ("\nI recognized these calculations, not yet run:\n" + _readable(recognised)
                    + "\nYou can run them with the buttons below or correct the request.")
    else:
        message += " Tell me which analysis you want to run and on which columns."
    return PlanEnvelopeError(message, recognised)


def _within(words: list[str], part: list[str]) -> bool:
    return bool(part) and any(words[index:index + len(part)] == part for index in range(len(words) - len(part) + 1))


def close_column(value: str, columns: list[str]) -> str | None:
    """The only dataset column clearly meant by a name that does not exist (spacing, case, a small typo); none when the
    name also holds the whole of another column that the match does not hold («date_rows» with «date» and «rows»)."""
    plain = normalize_phrase(value)
    if not plain:
        return None
    close = [name for name in columns
             if difflib.SequenceMatcher(None, normalize_phrase(name), plain).ratio() >= CORRECTION_SIMILARITY
             or (len(plain) >= 5 and normalize_phrase(name).startswith(plain))]
    if len(close) != 1:
        return None
    words, chosen = plain.split(), normalize_phrase(close[0]).split()
    if any(_within(words, other) and not _within(chosen, other)
           for other in (normalize_phrase(name).split() for name in columns if name != close[0])):
        return None
    return close[0]


def column_correction(work: dict[str, Any], calls: list[dict[str, Any]], columns: list[str]) -> dict[str, Any] | None:
    """The same calls with every missing column replaced by its unique close match, or None when any is unclear. The
    match is searched among the columns the error lists (those of a summary table for a call on it), the dataset's
    only when the error lists none."""
    issues = [issue for issue in work.get("validation_errors", []) if issue.get("code") == "MISSING_COLUMN"]
    if not issues:
        return None
    corrected = {f"s{index}": {**call, "args": dict(call.get("args") or {})} for index, call in enumerate(calls, 1)}
    pairs: list[tuple[str, str]] = []
    for issue in issues:
        call, field = corrected.get(issue.get("step_id")), issue.get("field")
        if call is None or field not in call["args"]:
            return None
        available = (issue.get("details") or {}).get("available_columns") or columns
        if not available:
            return None
        value = call["args"][field]
        fixed = []
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and item not in available:
                candidate = close_column(item, available)
                if candidate is None:
                    return None
                pairs.append((item, candidate))
                item = candidate
            fixed.append(item)
        call["args"][field] = fixed if isinstance(value, list) else fixed[0]
    if not pairs:
        return None
    return {"calls": list(corrected.values()), "pairs": list(dict.fromkeys(pairs))}


def correction_question(correction: dict[str, Any]) -> str:
    names = "; ".join(f"“{right}” instead of “{wrong}”" for wrong, right in correction["pairs"])
    return (f"Did you mean {names}? Use the buttons below to repeat the request with this column, or write the "
            "exact name.")


def replacement_notice(waiting: list[dict[str, Any]], current: list[dict[str, Any]]) -> str | None:
    """Sentence telling the user that proposed analyses still waiting are left aside for different ones."""
    old = [call["name"] for call in waiting if get_capability(call.get("name")) is not None]
    new = [call["name"] for call in current if get_capability(call.get("name")) is not None]
    if not old or not new or set(new) <= set(old):
        return None
    names = lambda ids: ", ".join(dict.fromkeys(get_capability(item).name for item in ids))  # noqa: E731
    return f"All right, I am setting aside the waiting proposal ({names(old)}) and moving on to: {names(new)}."


def guide_fallback() -> str:
    """The index of the application guide for any message when the provider did not answer: the titles of its pages,
    the same in every language (user decision 2.11 of 2026-10-27; no word of the message is read)."""
    titles = "\n".join(f"- {topic.title}" for topic in GUIDE_TOPICS)
    return f"\n\n{GUIDE_INTRO}\n\n{titles}"
