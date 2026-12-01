"""The texts the application writes in the chat, in the user's language (user decision 2.25 of
LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27).

Everything the application adds to an answer — issues, warnings, result summaries, proposed plans, the outcome of an
action, the notes on numbers, provenance and recalculation, the fallback replies, the text shown when the relevance
filter blocks a message — is written in English by Python. When the user's language is not English, each such piece
is translated by one structured call; Python keeps the translation only if every number, every name between backticks
or quotation marks and every column name of the dataset found in the English text is still there, unchanged (a decimal
point may become a decimal comma where that cannot be read as thousands); otherwise the piece stays in English for that
answer. A translation is kept for the session, so a text that repeats is translated once. The model's own prose and
the notes already written in the user's language are never sent. The buttons and the fixed line shown after a click stay
in English, like the rest of the page.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from src.agent.llm_factory import invoke_structured
from src.agent.note_texts import english

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
QUOTED = re.compile(r"`[^`]+`|“[^”]+”|\"[^\"]+\"|«[^»]+»")
PARAGRAPH = re.compile(r"(\n\s*\n)")
# Measured live on 2026-10-27 (evaluation/translation_forms.py): with a plain list the model gave the English back in
# 38 paragraphs of 80, with numbered texts and the target language in 0 (user decision of the same day).
TRANSLATE = ("The next message gives a target language and numbered texts that a statistics application wrote in "
             "English for the user. Return in `translations` one item for every number, with the same number and the "
             "text translated into the target language: every English word must become a word of that language. Leave "
             "unchanged only the numbers, the texts between backticks or quotation marks, the column names, the "
             "Markdown formatting and the line breaks. Add nothing.")
SLOT = "⟦{}⟧"
SLOTS = " Keep every mark like ⟦1⟧ exactly as it is: the application puts back there a name that is never translated."


class NumberedText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int
    text: str


class TextTranslation(BaseModel):
    """The numbered texts of the application in the target language."""
    model_config = ConfigDict(extra="forbid")

    translations: list[NumberedText]


def _name(name: str) -> re.Pattern:
    # A column name as a whole name: «age» is not in «message» (live 2026-10-27), but it is in «对 age 的» or «了age的».
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")


def _bare(text: str, columns: list[str]) -> str:
    """The words of a text without what a translation keeps (numbers, quoted names, column names), in lower case."""
    text = NUMBER.sub(" ", QUOTED.sub(" ", text))
    for name in sorted((name for name in columns if len(name) >= 3), key=len, reverse=True):
        text = _name(name).sub(" ", text)
    return " ".join(re.findall(r"[^\W\d_]+", text.casefold()))


def _comma_form(number: str) -> str | None:
    """The number with a decimal comma in place of its decimal point, when that writing cannot be read as a thousands
    group (not exactly three digits after the comma, or nothing but 0 before it): «0,05» and «10,3», never «10,375»."""
    whole, point, part = number.partition(".")
    if not point or not whole.isdigit() or not part.isdigit():
        return None
    return f"{whole},{part}" if len(part) != 3 or whole == "0" else None


def _same_numbers(source: str, translation: str) -> bool:
    """Every number of the English text is in the translation as many times, as written or in its `_comma_form`."""
    wanted, found = Counter(NUMBER.findall(source)), Counter(NUMBER.findall(translation))
    for number in list(wanted):
        if (comma := _comma_form(number)) and found[comma]:
            moved = min(found[comma], max(wanted[number] - found[number], 0))
            found[comma] -= moved
            found[number] += moved
    return +wanted == +found


def kept(source: str, translation: str, columns: list[str], any_quotes: bool = False) -> bool:
    """The translation keeps every number (`_same_numbers`), quoted name and column name of the English text, and is a
    translation: the same words as the English text are not one. With `any_quotes` a quoted name counts as kept when
    its words are in the translation, whatever quotation marks the translation puts around it (the default compares
    the quoted names with their marks, as before)."""
    if not translation.strip():
        return False
    if _bare(source, columns) and _bare(source, columns) == _bare(translation, columns):
        return False
    if not _same_numbers(source, translation):
        return False
    if any_quotes:
        if any(span[1:-1].strip() not in translation for span in QUOTED.findall(source)):
            return False
    elif Counter(QUOTED.findall(source)) - Counter(QUOTED.findall(translation)):
        return False
    return all(_name(name).search(translation) for name in columns
               if len(name) >= 3 and _name(name).search(source))


def _words(text: str) -> bool:
    return bool(text.strip()) and bool(re.search(r"[^\W\d_]", text))


def _masked(text: str, names: tuple[str, ...]) -> tuple[str, list[str]]:
    """The text with each name between backticks replaced by a numbered slot, and the spans in slot order."""
    spans: list[str] = []

    def slot(match: re.Match) -> str:
        spans.append(match.group(0))
        return SLOT.format(len(spans))

    if not names:
        return text, spans
    pattern = re.compile("|".join(f"`{re.escape(name)}`" for name in sorted(names, key=len, reverse=True)))
    return pattern.sub(slot, text), spans


def _slotted(text: str, columns: list[str]) -> tuple[str, list[str]]:
    """The text with every quoted text and every column name of the file replaced by a numbered slot, and the spans in
    slot order; the names whole as in `_name`, the longest first."""
    names = sorted({str(name) for name in columns if len(str(name)) >= 3}, key=len, reverse=True)
    parts = [QUOTED.pattern] + [_name(name).pattern for name in names]
    spans: list[str] = []

    def slot(match: re.Match) -> str:
        spans.append(match.group(0))
        return SLOT.format(len(spans))

    return re.sub("|".join(f"(?:{part})" for part in parts), slot, text), spans


def _restored(translation: str, spans: list[str]) -> str | None:
    """The translation with the names put back; None when a slot is missing, repeated or added."""
    for number, span in enumerate(spans, 1):
        if translation.count(SLOT.format(number)) != 1:
            return None
        translation = translation.replace(SLOT.format(number), span)
    return None if re.search(r"⟦\d+⟧", translation) else translation


def translate_all(model, cache: dict[str, str], tag: str | None, texts: list[str], columns: list[str],
                  extra: tuple[str, ...] = (), any_quotes: bool = False, names: tuple[str, ...] = (),
                  protect: bool = False) -> str:
    """Puts in `cache` the translations of the texts not translated yet in this session, with one call; returns what
    happened: '' (nothing to translate), 'translated', 'partly' (some texts did not pass the check), 'failed' or
    'invalid' (none passed). `extra` texts join a call made anyway, never cause one (texts needed when no call can be
    made, such as the reply shown when the provider does not answer). `names` between backticks (the labels of the
    page's buttons) travel as slots and Python puts them back, so a translation cannot rename them. With `protect`
    (the conversational mode, IMPROVE_LANGUAGE_PLAN.md Control) every quoted text and every column name travels as a
    slot instead: the translator never sees the names of the file, whose language led it to the wrong language, and
    cannot change the quotation marks of a name (evaluation/improve/fase_C/C3_TESTI_APPLICAZIONE.md)."""
    missing = list(dict.fromkeys(text for text in texts if _words(text) and _key(tag, text) not in cache))
    if english(tag) or not missing:
        return ""
    missing += [text for text in extra if _key(tag, text) not in cache and text not in missing]
    masked = [_slotted(text, list(columns or [])) if protect else _masked(text, names) for text in missing]
    payload = {"target_language": tag, "texts": {str(number): text for number, (text, _) in enumerate(masked, 1)}}
    instruction = TRANSLATE + (SLOTS if any(spans for _, spans in masked) else "")
    try:
        result = invoke_structured(model, TextTranslation, [SystemMessage(content=instruction),
                                                            HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
    except Exception:
        return "failed"
    by_number = {item.number: item.text for item in result.translations}
    good = 0
    for number, source in enumerate(missing, 1):
        translation = by_number.get(number)
        if translation is not None and masked[number - 1][1]:
            translation = _restored(translation, masked[number - 1][1])
        if translation is not None and kept(source, translation, columns, any_quotes):
            cache[_key(tag, source)] = translation
            good += 1
    return "translated" if good == len(missing) else "partly" if good else "invalid"


def _key(tag: str | None, text: str) -> str:
    return json.dumps([tag, text], ensure_ascii=False)


def localized(model, cache: dict[str, str], tag: str | None, answer: str, own: list[str], columns: list[str],
              trace: list[dict[str, Any]], extra: tuple[str, ...] = (), any_quotes: bool = False,
              names: tuple[str, ...] = (), protect: bool = False) -> str:
    """The answer with the application's paragraphs translated: `own` are the parts already in the user's language
    (the model's prose, the notes translated with `note_texts`), kept as they are; every other paragraph is translated
    (one call for the paragraphs not yet translated in this session) or, if its translation does not pass the check,
    left in English. Without a model (the provider did not answer) only the translations already kept are used.
    `extra`: texts added to a call made anyway (see `translate_all`); `any_quotes`: see `kept`; `names` and `protect`:
    see `translate_all`."""
    if english(tag) or not answer:
        return answer
    parts = [answer]
    for item in sorted({text for text in own if text and text in answer}, key=len, reverse=True):
        parts = [piece for part in parts for piece in (_split(part, item) if isinstance(part, str) else [part])]
    pieces = [piece for part in parts if isinstance(part, str) for piece in PARAGRAPH.split(part)]
    outcome = (translate_all(model, cache, tag, [piece.strip() for piece in pieces], columns, extra, any_quotes, names,
                             protect) if model is not None else "")
    if outcome:
        trace.append({"node": "app_text", "outcome": outcome, "language": tag})
    out = []
    for part in parts:
        if isinstance(part, tuple):
            out.append(part[0])
            continue
        for piece in PARAGRAPH.split(part):
            lead, core, tail = _edges(piece)
            out.append(lead + cache.get(_key(tag, core), core) + tail if core else piece)
    return "".join(out)


def _split(part: str, own: str) -> list:
    """`part` cut around each occurrence of `own`, which is marked as a tuple so that it is never translated."""
    pieces, rest = [], part
    while own in rest:
        before, rest = rest.split(own, 1)
        pieces += [before, (own,)]
    return [*pieces, rest]


def _edges(text: str) -> tuple[str, str, str]:
    """Leading and trailing white space kept apart from the text to translate."""
    core = text.strip()
    if not core:
        return text, "", ""
    start = text.index(core)
    return text[:start], core, text[start + len(core):]
