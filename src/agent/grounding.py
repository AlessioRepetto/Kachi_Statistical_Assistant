"""Deterministic grounding checks on the model's prose (plan phase 7b).

Numbers: decimals, percentages and p-values written by the model must appear, at the digits shown, in what the model
received (validated results, verified manual-page results, investigation, consulted guide, dataset profile) or in
the user's messages. Conclusions: a causal claim on associative evidence and a capability verdict without evidence of
stability, judged on the control reading of the answer (`answer_check`), never on its words. Each check only appends a
fixed note; nothing is removed or rewritten. The numbers notes are in English; the conclusion notes are in the user's
language (`note_texts`, user decision 2.10 of 2026-10-27).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable

from src.agent.answer_check import AnswerCheck
from src.agent.manual_results import plain_number, written_numbers
from src.agent.note_texts import ENGLISH


NUMBERS_NOTE = ("Some values in the text do not appear in the validated results: refer to the results "
                "shown below.")
NUMBERS_NOTE_NO_RESULTS = ("Some values in the text do not appear in the validated results: do not treat them as "
                           "analysis results.")
# A judgement of stability with no control chart at all among the current results (read on the control reading).
STABILITY_CLAIM_NOTE = ("No control chart was calculated in this session: whether the process is stable is not "
                        "established.")
# The notes written in English and translated with the application's texts at the end of the answer.
ENGLISH_NOTES = ("numbers", "stability_claim")
SUMMARY_NUMBERS_NOTE = ("Some values in the text added to the executive summary do not appear in the validated "
                        "results: check them before sharing the report.")

# Conventional values a general explanation may quote (significance levels, confidence levels, capability thresholds,
# 1.5 sigma shift, 3.4 DPMO, z 1.96, the 68-95-99.7 rule): never results, so never flagged.
REFERENCE_VALUES = (0.0001, 0.001, 0.01, 0.05, 0.1, 0.9, 0.95, 0.99, 0.999, 90, 95, 99, 99.9, 100,
                    1.0, 1.33, 1.5, 1.67, 2.0, 1.96, 3.4, 68.27, 95.45, 99.73)
# A percentage is told by its sign, after or before the number («12,5 %», «%12,5»), never by words (user decision 2.14 of
# LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27).
PERCENT = re.compile("\\s?[%\u066a\uff05]")
PERCENT_BEFORE = re.compile("[%\u066a\uff05]\\s?$")
LEADING_ZERO = re.compile(r"0[.,]")
DEGREES_OF_FREEDOM = re.compile(r"(?:\b[Ftz]|χ²|χ2|\bchi\^?2|\bdf)[*_]*\s*\(\s*$", re.IGNORECASE)  # F(2,177): df, not 2.177

ASSOCIATIVE = frozenset({
    "correlation_matrix", "correlation_heatmap", "scatter_chart", "simple_linear_regression",
    "multiple_linear_regression", "multiple_regression_selection", "two_sample_ttest", "mann_whitney_test",
    "chi_square_test_dataset", "logistic_regression", "logistic_regression_selection",
    "paired_ttest", "wilcoxon_test",
    "one_way_anova", "two_way_anova", "two_proportion_test_counts", "two_proportion_test_dataset",
    "grouped_numeric_summary", "boxplot_chart"})
EXPERIMENTAL = frozenset({"doe_main_effects", "doe_two_factor_interactions", "doe_linear_model",
                          "doe_response_optimization"})
CHART_COLUMN = {"imr_chart": "value_col", "xbar_r_chart": "value_col", "p_chart": "defective_col",
                "c_chart": "count_col"}


def is_percent(text: str, match: re.Match) -> bool:
    return bool(PERCENT.match(text, match.end()) or PERCENT_BEFORE.search(text, max(0, match.start() - 2), match.start()))


def _text_anchors(text: str) -> list[tuple[float, float]]:
    found = []
    for match, _, readings in written_numbers(text):
        percent = is_percent(text, match)
        for value, unit in readings:
            found.append((value, unit))
            if percent:
                found.append((value / 100, unit / 100))
    return found


def _anchors(value: Any, found: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Every number of a JSON-like value: exact for numeric leaves, at the digits shown for numbers in strings."""
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, (int, float)):
        found.append((abs(float(value)), 0.0))
    elif isinstance(value, str):
        found += _text_anchors(value)
    elif isinstance(value, dict):
        for item in value.values():
            _anchors(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _anchors(item, found)
    return found


def _shown(written: tuple[float, float], anchor: tuple[float, float]) -> bool:
    """The anchor rounded to the digits the prose shows equals the written value (more digits than any source
    shows are not grounded)."""
    return abs(written[0] - anchor[0]) <= written[1] / 2 * (1 + 1e-9)


def ungrounded_numbers(text: str, evidence_payloads: Iterable[Any], user_messages: Iterable[str],
                       profile: Any = None) -> list[str]:
    """Decimals, percentages and p-values of `text` found nowhere in the payloads the model received, in the user's
    messages, in the dataset profile or among the conventional reference values. Whole numbers (counts, years, list
    items) are not checked; a value is grounded when a source rounded to the digits shown in `text` equals it. Numbers of
    an illustrative example are checked like the others (user decision 2.14 of 2026-10-27: no words decide it)."""
    anchors = [(float(value), 0.0) for value in REFERENCE_VALUES]
    _anchors([list(evidence_payloads), profile, list(user_messages)], anchors)
    found = []
    for match, scientific, readings in written_numbers(text):
        if DEGREES_OF_FREEDOM.search(text[max(0, match.start() - 12):match.start()]):
            continue
        percent = is_percent(text, match)
        digits = plain_number(match.group(1))
        # «1.250» may be an Italian thousand and is left unchecked like other whole numbers; «23,490» read as an English
        # thousand is only one more reading to ground, so an invented Italian decimal («64,125») is still reported.
        whole = ((readings[0][1] >= 1 or ("," not in digits and any(unit >= 1 for _, unit in readings)))
                 and not LEADING_ZERO.match(digits))
        if whole and not (percent or scientific):
            continue
        if whole and percent and all(value <= 10 for value, _ in readings):
            continue
        candidates = [*readings, *((value / 100, unit / 100) for value, unit in readings if percent)]
        if not any(_shown(candidate, anchor) for candidate in candidates for anchor in anchors):
            found.append(match.group(0).strip() + ("%" if percent else ""))
    return list(dict.fromkeys(found))


def _stability_verified(entries: list[dict]) -> bool:
    """A current control chart without signals on every column of the capability results (any column if none)."""
    stable = {(entry.get("arguments") or {}).get(CHART_COLUMN[entry["capability_id"]]) for entry in entries
              if entry["capability_id"] in CHART_COLUMN
              and ((entry.get("result") or {}).get("key_metrics") or {}).get("violations_total") == 0}
    capability = {(entry.get("arguments") or {}).get("value_col") for entry in entries
                  if entry["capability_id"] == "normal_capability"}
    return bool(stable) and capability <= stable


def conclusion_needs(entries: list[dict]) -> set[str]:
    """The notes the current results can call for: 'causality' with associative results and no designed experiment,
    'stability' with a capability result and no control chart without signals on its column."""
    kinds = {entry["capability_id"] for entry in entries}
    needs = set()
    if kinds & ASSOCIATIVE and not kinds & EXPERIMENTAL:
        needs.add("causality")
    if "normal_capability" in kinds and not _stability_verified(entries):
        needs.add("stability")
    return needs


def conclusion_notes(reading: AnswerCheck | None, answer: str, entries: list[dict],
                     texts: Callable[[], dict[str, str]]) -> list[tuple[str, str]]:
    """(kind, text) of the notes for a causal claim on associative evidence only and for a capability verdict without
    evidence of stability, judged on the control reading of the answer. Without a reading (the call failed) the notes
    true of the results alone are given (decision 2.22). A note already in the answer is skipped. `entries` are the
    current results of the session (and verified manual-page results), with `capability_id`, `arguments` and, for
    validated results, `result`; `texts` gives the notes in the user's language, translated only when one is due."""
    needs = conclusion_needs(entries)
    due = [kind for kind in ("causality", "stability") if kind in needs and (
        reading is None or (reading.causal_claim == "yes" if kind == "causality" else reading.capability == "verdict"))]
    notes = []
    if due:
        language = texts()
        notes = [(kind, language[kind]) for kind in due if language[kind] not in answer and ENGLISH[kind] not in answer]
    if (reading is not None and reading.stability == "verdict" and STABILITY_CLAIM_NOTE not in answer
            and not any(entry["capability_id"] in CHART_COLUMN for entry in entries)):
        notes.append(("stability_claim", STABILITY_CLAIM_NOTE))
    return notes


def grounding_notes(prose: str, answer: str, *, sources: Iterable[Any], user_messages: Iterable[str], profile: Any,
                    entries: list[dict], results_shown: bool, reading: AnswerCheck | None,
                    texts: Callable[[], dict[str, str]], check_numbers: bool = True) -> list[tuple[str, str]]:
    """(kind, text) of the notes to append once, at the end of the answer, for the model's prose."""
    if not (prose or "").strip():
        return []
    notes = []
    if check_numbers and ungrounded_numbers(prose, sources, user_messages, profile):
        notes.append(("numbers", NUMBERS_NOTE if results_shown else NUMBERS_NOTE_NO_RESULTS))
    return notes + conclusion_notes(reading, answer, entries, texts)
