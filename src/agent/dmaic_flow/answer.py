"""The answer of the project mode: the control reading with the equivalence, one rewrite, the fixed texts.

The reading is the same structured call of the conversational mode with one more choice, read only here (user decision
of 30 October): an answer that states an equivalence, or the absence of an effect, as a conclusion. When it does, or
when it contradicts the capability fact, the model rewrites the whole answer once and the rewrite is read again; if it
still does, a fixed text takes its place. This is the second exception to «no retry», limited to these two facts; no
calculation runs again. Without a reading nothing is rewritten.
"""
from __future__ import annotations

from typing import Any, Callable, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from src.agent.answer_check import CHECK, AnswerCheck
from src.agent.consistency import fact_for_model
from src.agent.note_texts import fact_sentence, fixed_text
from src.agent.grounding import conclusion_needs
from src.agent.llm_factory import invoke_structured
from src.agent.dmaic_flow.manifest import rejects_null


class ProjectAnswerCheck(AnswerCheck):
    """Fixed-choice description of an answer of the assistant in the project mode."""

    equivalence: Literal["yes", "no"] = Field(description=(
        "yes if the answer itself concludes that groups, periods or conditions are equivalent or the same, or that a "
        "factor has no effect, as an established fact; no if it only says that no difference was detected, that the "
        "test cannot show equivalence, or quotes such a claim to reject it."))


EQUIVALENCE_FIX = ("Your answer concludes that groups or conditions are equivalent, or that a factor has no effect. Not "
                   "rejecting a null hypothesis shows neither, and this application has no equivalence test: say that no "
                   "difference was detected and what that does not show.")
REWRITE = ("Write the whole answer again, in the same language, keeping everything else that is correct, without tools "
           "and without mentioning this correction.")


def read_project_answer(model, prose: str) -> ProjectAnswerCheck | None:
    try:
        return invoke_structured(model, ProjectAnswerCheck, [SystemMessage(content=CHECK), HumanMessage(content=prose)])
    except Exception:
        return None


def equivalence_possible(entries: list[dict[str, Any]]) -> bool:
    """A result of a test that did not reject: an answer could turn it into an equivalence."""
    return any(rejects_null(item["capability_id"], (item.get("result") or {}).get("key_metrics") or {}) is False
               for item in entries)


def reading_needed(entries: list[dict[str, Any]], facts: list[dict[str, Any]]) -> bool:
    return bool(facts or conclusion_needs(entries) or equivalence_possible(entries))


def _wrong(reading: ProjectAnswerCheck | None, facts: list[dict[str, Any]], equivalence_known: bool) -> tuple[bool, bool]:
    if reading is None:
        return False, False
    return (bool(facts) and reading.normal_estimate == "conservative",
            reading.equivalence == "yes" and not equivalence_known)


def checked(prose: str, *, facts: list[dict[str, Any]], new_result: bool, equivalence_known: bool,
            read: Callable[[str], ProjectAnswerCheck | None], rewrite: Callable[[str], str],
            texts: Callable[[], tuple[dict[str, str], dict[str, str]]]) -> tuple[str, ProjectAnswerCheck | None, str, str]:
    """The prose to show, its reading, what was done ('', 'revised', 'fallback') and the fact appended ('' if none).
    `texts()` returns the project notes and the conversational notes in the user's language."""
    reading = read(prose)
    capability_wrong, equivalence_wrong = _wrong(reading, facts, equivalence_known)
    outcome = ""
    if capability_wrong or equivalence_wrong:
        instruction = " ".join(([f"Your answer describes the normal estimate beyond a limit as conservative. "
                                 f"{fact_for_model(facts)}"] if capability_wrong else [])
                               + ([EQUIVALENCE_FIX] if equivalence_wrong else []) + [REWRITE])
        try:
            revised = rewrite(instruction)
        except (RuntimeError, ValueError):
            revised = ""
        second = read(revised) if revised else None
        still_capability, still_equivalence = _wrong(second, facts, equivalence_known)
        if not revised or still_capability or still_equivalence:
            project, conversation = texts()
            parts = [fixed_text(facts, conversation)] if still_capability or (capability_wrong and not revised) else []
            parts += [project["equivalence_fixed"]] if still_equivalence or (equivalence_wrong and not revised) else []
            return " ".join(parts), second, "fallback", ""
        prose, reading, outcome = revised, second, "revised"
        if reading is None:
            return prose, None, outcome, ""
    if (facts and reading is not None and reading.normal_estimate == "not_mentioned"
            and (new_result or reading.capability != "none")):
        _, conversation = texts()
        appended = fact_sentence(facts, conversation)
        return f"{prose}\n\n{appended}", reading, outcome, appended
    return prose, reading, outcome, ""
