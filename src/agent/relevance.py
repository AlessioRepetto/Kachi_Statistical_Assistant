"""Deterministic relevance of session results for the model's context (plan phase 6b).

Each candidate (a current validated result or a verified manual-page result) gets a score: columns in common with the
user's message, the outcome variable of the investigation, links to hypotheses and recency (the points for the
capability named in the message were removed on 2026-10-27, user decision 2.16: they depended on Italian words and
never changed a choice in the recordings). Nothing here authorises execution or changes a result; it only chooses what the model reads.
"""
from __future__ import annotations

from typing import Any, Iterable

from src.agent.word_edges import named


COLUMN_POINTS = 3
OUTCOME_POINTS = 3
HYPOTHESIS_POINTS = 5
RECENCY_POINTS = 2
MIN_COLUMN_NAME = 2  # one-letter names would match Italian articles and conjunctions


def mentioned_columns(message: str, columns: Iterable[str]) -> set[str]:
    """Columns named in the message as whole names, case-insensitive, also attached to the words of a script without
    capital letters (`word_edges.named`)."""
    text = message.casefold()
    return {column for column in columns if len(column) >= MIN_COLUMN_NAME and named(text, column.casefold())}


def argument_columns(arguments: dict[str, Any], columns: Iterable[str], scope: Iterable[str] = ()) -> list[str]:
    """Dataset columns used by a result: argument values that are column names, plus its scope columns."""
    known = set(columns)
    values = []
    for value in arguments.values():
        values += value if isinstance(value, list) else [value]
    return list(dict.fromkeys(item for item in [*values, *scope] if isinstance(item, str) and item in known))


def relevance_scores(candidates: list[dict], message: str, columns: Iterable[str], *, outcome: str | None = None,
                     focus: Iterable[str] = ()) -> list[float]:
    """Scores of candidates ordered oldest first; each has `key`, `capability_id` and `columns`.

    +3 per column in common with the message, +3 for the outcome variable, +5 for a link to a hypothesis in `focus`,
    recency from +2 (most recent) down to 0 (oldest)."""
    named, focus = mentioned_columns(message, columns), set(focus)
    last = len(candidates) - 1
    scores = []
    for index, item in enumerate(candidates):
        used = set(item["columns"])
        score = COLUMN_POINTS * len(used & named)
        score += OUTCOME_POINTS if outcome and outcome in used else 0
        score += HYPOTHESIS_POINTS if item["key"] in focus else 0
        score += RECENCY_POINTS * (index / last if last > 0 else 1)
        scores.append(score)
    return scores


def select_relevant(candidates: list[dict], message: str, columns: Iterable[str], *, limit: int,
                    outcome: str | None = None, focus: Iterable[str] = (), always: Iterable[str] = (),
                    always_limit: int = 0) -> list[dict]:
    """The `limit` best candidates in chronological order; ties go to the most recent. Candidates whose key is in
    `always` are included first, at most `always_limit` of them."""
    columns = list(columns)
    scores = relevance_scores(candidates, message, columns, outcome=outcome, focus=focus)
    order = sorted(range(len(candidates)), key=lambda index: (-scores[index], -index))
    always = set(always)
    chosen = [index for index in order if candidates[index]["key"] in always][:always_limit]
    chosen += [index for index in order if index not in chosen][:max(limit - len(chosen), 0)]
    return [candidates[index] for index in sorted(chosen)]
