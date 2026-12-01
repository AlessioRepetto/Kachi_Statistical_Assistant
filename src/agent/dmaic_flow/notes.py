"""Fixed notes of the project mode, in the user's language whatever it is.

Written once in English, like the notes of the conversational mode (`note_texts`), and kept apart from them (user
decision of 30 October): the line on the phase with its reason, the capability text and the text that replaces an
answer stating an equivalence. One structured call translates them together with the notes of the conversational mode,
so a turn never spends two calls on translations; Python checks every placeholder and that no number was added, and
keeps the translation for the session. When the call fails, the notes stay in English.
"""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ConfigDict, create_model

from src.agent.llm_factory import invoke_structured
from src.agent.note_texts import DIGIT, ENGLISH as CONVERSATION_NOTES, ENGLISH_TEXTS, PLACEHOLDER, english
from src.agent.dmaic_flow.state import PHASE_REASONS

REASONS = {
    "problem_not_defined": "the problem is not yet stated as an observable effect with its measure",
    "measure_not_defined": "the measure of the effect or its requirement is not yet defined",
    "baseline_missing": "the baseline of the measure has not been measured yet",
    "variability_not_assessed": ("the baseline is measured but it has not been assessed whether its variation is "
                                 "natural or due to special causes"),
    "data_reliability": "the reliability of the data or of the measurement is still to be established",
    "baseline_ready": ("the baseline is established, its variation assessed, and the causes of the effect are still "
                       "to be verified"),
    "hypotheses_under_test": "candidate causes of the effect are being tested on the data",
    "solution_to_choose": "a cause is supported and a change is to be chosen or tested",
    "change_to_verify": "a change was made and its effect is still to be verified",
    "result_to_sustain": "an improvement is verified and has to be kept with a control plan",
    "control_in_place": "the control of the new standard is being set up or handed over",
}
assert set(REASONS) == set(PHASE_REASONS)
# Reasons of the phase line the application writes from the requirement open in Measure; never chosen by the model.
STAGE_REASONS = {
    "target_to_agree": "the baseline is measured and the quantitative target of the project is still to be agreed",
    "question_to_record": "the baseline is measured and the question to investigate in Analyze is still to be recorded",
}

ENGLISH = {
    "phase_line": ("DMAIC phase proposed by the assistant: {phase}, because {reason}. To be confirmed: if your project is "
                   "in another phase, tell me which one."),
    "capability_single_sigma": ("Here the capability uses only the overall standard deviation: Cp equals Pp and Cpk "
                                "equals Ppk, and there is no separate within-subgroup estimate."),
    "equivalence_fixed": ("The tests run here did not detect a difference: this does not show that the groups are "
                          "equivalent or that there is no effect, and this application has no equivalence test."),
    **{f"reason_{key}": text for key, text in {**REASONS, **STAGE_REASONS}.items()},
}
ALL_ENGLISH = {**CONVERSATION_NOTES, **ENGLISH}
TRANSLATE = ("Translate each English text of the next message into the language with BCP 47 tag «{tag}», as fixed notes "
             "of a statistics application. Keep every placeholder in braces exactly once and unchanged, keep USL, LSL, "
             "Cp, Cpk, Pp and Ppk, add no number. decimal_separator: the decimal separator of that language.")

ProjectNoteTranslation = create_model(
    "ProjectNoteTranslation", __config__=ConfigDict(extra="forbid"),
    decimal_separator=(Literal[".", ","], ...), **{key: (str, ...) for key in ALL_ENGLISH})
ProjectNoteTranslation.__doc__ = "The fixed notes of both modes in one language."


def _checked(texts: dict[str, str]) -> dict[str, str] | None:
    kept = {}
    for key, source in ALL_ENGLISH.items():
        text, wanted = texts[key].strip(), PLACEHOLDER.findall(source)
        if (not text or sorted(PLACEHOLDER.findall(text)) != sorted(wanted) or DIGIT.search(text)
                or text.count("{") != len(wanted) or text.count("}") != len(wanted)):
            return None
        kept[key] = text
    return {**kept, "decimal_separator": texts["decimal_separator"]}


def project_notes(model, conversation_cache: dict[str, dict[str, str]], cache: dict[str, dict[str, str]],
                  tag: str | None) -> tuple[dict[str, str], dict[str, str], str]:
    """The notes of the project mode and those of the conversational mode in the language `tag`, and what happened:
    '' (English or already translated), 'translated', 'failed' or 'invalid'. The conversational notes translated here
    fill the cache of the conversational mode too."""
    conversation_english = ENGLISH_TEXTS
    if english(tag):
        return ENGLISH, conversation_english, ""
    if tag in cache and tag in conversation_cache:
        return cache[tag], conversation_cache[tag], ""
    try:
        translation = invoke_structured(model, ProjectNoteTranslation, [
            SystemMessage(content=TRANSLATE.format(tag=tag)), HumanMessage(content=json.dumps(ALL_ENGLISH))])
    except Exception:
        return ENGLISH, conversation_english, "failed"
    texts = _checked(translation.model_dump())
    if texts is None:
        return ENGLISH, conversation_english, "invalid"
    cache[tag] = {key: texts[key] for key in ENGLISH}
    conversation_cache.setdefault(tag, {**{key: texts[key] for key in CONVERSATION_NOTES},
                                        "decimal_separator": texts["decimal_separator"]})
    return cache[tag], conversation_cache[tag], "translated"


def phase_line(texts: dict[str, str], phase: str, reason_id: str) -> str:
    return texts["phase_line"].format(phase=phase.capitalize(), reason=texts[f"reason_{reason_id}"])
