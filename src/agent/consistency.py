"""Coherence of the final answer with one deterministic fact of the capability reading (user decision, 2026-10-22).

When the capability reading states that beyond a specification limit the normal estimate is optimistic, the answer
shown to the user must never say the opposite. Python gives the fact to the model before it writes; the control
reading of the answer (`answer_check`, user decision 2.9 of 2026-10-27) says how the answer describes the normal
estimate, in any language; when it says conservative Python asks the model once to rewrite the answer (the only
exception to «no retry»: it applies to this fact alone, it reruns no calculation) and reads the rewrite; if it is still
conservative, shows a fixed text in its place. An answer about the capability that does not mention the estimate gets
the fact appended, in the user's language (`note_texts`), which completes it without contradicting it. Nothing here
computes a statistic.
"""
from __future__ import annotations

from typing import Any, Callable

from src.agent.answer_check import FIXED, AnswerCheck
from src.agent.chart_reading import SIDE_KEYS, fmt
from src.agent.note_texts import fact_sentence, fixed_text


def capability_facts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Optimistic sides of the capability results among `items` (dicts with `capability_id` and `result`)."""
    facts = []
    for item in items:
        if item.get("capability_id") != "normal_capability":
            continue
        metrics = (item.get("result") or {}).get("key_metrics") or {}
        for side in metrics.get("optimistic_estimate_beyond") or []:
            key = SIDE_KEYS[side]
            observed, expected = metrics.get(f"observed_ppm_{key}"), metrics.get(f"estimated_ppm_{key}")
            if observed is None or expected is None:
                continue
            facts.append({"column": (item.get("arguments") or {}).get("value_col"), "side": side,
                          "count": metrics.get(f"observed_{key}"), "observed": observed, "expected": expected,
                          "certain": observed > expected})
    return facts


def merged(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Facts of several groups, each once (the same capability can be current and recalculated in the turn)."""
    seen = {}
    for fact in (fact for group in groups for fact in group):
        seen.setdefault((fact["column"], fact["side"], fact["observed"], fact["expected"]), fact)
    return list(seen.values())


def fact_for_model(facts: list[dict[str, Any]]) -> str:
    lines = [f"Fact of the capability result on '{fact['column']}': beyond the {fact['side']} limit {fact['count']} "
             f"values were observed ({fmt(fact['observed'])} ppm) against about {fmt(fact['expected'])} ppm expected "
             f"with the normal curve, so there the normal estimate {'is' if fact['certain'] else 'may be'} optimistic "
             "(it underestimates the values beyond that limit)." for fact in facts]
    return " ".join(lines) + " Say so when you discuss the normal estimate; never call it conservative or cautious."


def revise_instruction(facts: list[dict[str, Any]]) -> str:
    return ("Your answer contradicts a fact of the validated result: it describes the normal estimate beyond a limit as "
            f"conservative or cautious. {fact_for_model(facts)} Write the whole answer again, in the same language, "
            "keeping everything else that is correct, without tools and without mentioning this correction.")


def coherent(prose: str, facts: list[dict[str, Any]], reading: AnswerCheck | None, *, new_result: bool,
             rewrite: Callable[[str], str], read: Callable[[str], AnswerCheck | None],
             texts: Callable[[], dict[str, str]]) -> tuple[str, AnswerCheck | None, str, str]:
    """The prose to show, its control reading, what was done ('', 'revised' or 'fallback') and the fact appended ('' if
    none). `rewrite(instruction)` asks the model once for a new answer and returns its prose ('' on failure); `read`
    is the control reading. Without a reading nothing is rewritten and nothing appended (decision 2.22)."""
    if not facts or reading is None:
        return prose, reading, "", ""
    outcome = ""
    if reading.normal_estimate == "conservative":
        try:
            revised = rewrite(revise_instruction(facts))
        except (RuntimeError, ValueError):
            revised = ""
        second = read(revised) if revised else None
        if not revised or (second is not None and second.normal_estimate == "conservative"):
            return fixed_text(facts, texts()), FIXED, "fallback", ""
        prose, reading, outcome = revised, second, "revised"
        if reading is None:
            return prose, None, outcome, ""
    if reading.normal_estimate == "not_mentioned" and (new_result or reading.capability != "none"):
        appended = fact_sentence(facts, texts())
        return f"{prose}\n\n{appended}", reading, outcome, appended
    return prose, reading, outcome, ""
