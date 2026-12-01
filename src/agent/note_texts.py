"""The fixed notes Python appends to an answer, in the user's language whatever it is (user decision 2.10 of
LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27).

The texts are written once in English. The first time a session needs them in another language (the tag the model
declared in the decision), one structured call translates them all; Python checks that every placeholder is kept
exactly once and that no number was added, and keeps the translation for the session: from then on it is a fixed
text, the same every time, with the numbers inserted by Python. When the call fails or returns texts that do not pass
the check, the notes stay in English for that answer.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agent.chart_reading import fmt
from src.agent.llm_factory import invoke_structured

ENGLISH = {
    "causality": "Association, not causality.",
    "stability": "Process stability is not verified in this session: the capability indices are conditional estimates.",
    "fact": "Values observed beyond the {limit}: {count} ({observed} ppm), against about {expected} ppm expected with "
            "the normal curve: there the normal estimate is optimistic.",
    "possible_fact": "Values observed beyond the {limit}: {count} ({observed} ppm), against about {expected} ppm "
                     "expected with the normal curve: there the normal estimate may be optimistic.",
    "result_panel": "The rest of the reading is in the result panel.",
    "phase_proposal": "DMAIC phase proposed by the assistant: {phase}, to be confirmed: if your project is in another "
                      "phase, tell me which one.",
}
ENGLISH_TEXTS = {**ENGLISH, "decimal_separator": "."}
LIMIT_NAMES = {"upper": "USL", "lower": "LSL"}
PLACEHOLDER = re.compile(r"\{(\w+)\}")
DIGIT = re.compile(r"\d")
TRANSLATE = ("Translate each English text of the next message into the language with BCP 47 tag «{tag}», as fixed notes "
             "of a statistics application. Keep every placeholder in braces exactly once and unchanged, keep USL and "
             "LSL, add no number. decimal_separator: the decimal separator of that language.")


class NoteTranslation(BaseModel):
    """The fixed notes in one language."""
    model_config = ConfigDict(extra="forbid")

    causality: str
    stability: str
    fact: str
    possible_fact: str
    result_panel: str
    phase_proposal: str
    decimal_separator: Literal[".", ","]


def _valid(translation: NoteTranslation) -> dict[str, str] | None:
    texts = translation.model_dump()
    for key, english in ENGLISH.items():
        text = texts[key].strip()
        wanted = PLACEHOLDER.findall(english)
        if (not text or sorted(PLACEHOLDER.findall(text)) != sorted(wanted) or DIGIT.search(text)
                or text.count("{") != len(wanted) or text.count("}") != len(wanted)):
            return None
        texts[key] = text
    return texts


def english(tag: str | None) -> bool:
    return not tag or tag.split("-")[0].lower() == "en"


def note_texts(model, cache: dict[str, dict[str, str]], tag: str | None) -> tuple[dict[str, str], str]:
    """The notes in the language `tag` and what happened: '' (English or already translated in this session),
    'translated', 'failed' (the call did not answer) or 'invalid' (the texts did not pass the check)."""
    if english(tag):
        return ENGLISH_TEXTS, ""
    if tag in cache:
        return cache[tag], ""
    try:
        translation = invoke_structured(model, NoteTranslation, [
            SystemMessage(content=TRANSLATE.format(tag=tag)), HumanMessage(content=json.dumps(ENGLISH))])
    except Exception:
        return ENGLISH_TEXTS, "failed"
    texts = _valid(translation)
    if texts is None:
        return ENGLISH_TEXTS, "invalid"
    cache[tag] = texts
    return texts, "translated"


def _number(value: Any, separator: str) -> str:
    return fmt(value).replace(".", separator)


def fact_sentence(facts: list[dict[str, Any]], texts: dict[str, str]) -> str:
    """The capability fact with the numbers of the result, one sentence per optimistic side."""
    separator = texts["decimal_separator"]
    return " ".join((texts["fact"] if fact["certain"] else texts["possible_fact"]).format(
        limit=LIMIT_NAMES[fact["side"]], count=fact["count"] or 0, observed=_number(fact["observed"], separator),
        expected=_number(fact["expected"], separator)) for fact in facts)


def fixed_text(facts: list[dict[str, Any]], texts: dict[str, str]) -> str:
    """What is shown in place of an answer that still contradicts the fact after the rewrite."""
    return f"{fact_sentence(facts, texts)} {texts['result_panel']}"
