"""The control reading of the answer (user decisions 2.9 and 2.22 of LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27).

When the answer is ready, a short structured call receives only its text and describes it with fixed choices,
in whatever language it is written; Python applies the rules of the notes and of the coherence with the capability
fact to these choices, without looking for words. It runs only when a rule can apply: current or new associative
results without a designed experiment, a capability result without a control chart that shows a stable process, or a
capability fact. When the reading does not answer, Python does what is prudent (decision 2.22): the notes that are
true of the results alone, no rewrite and no fact appended.
"""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from src.agent.llm_factory import invoke_structured

CHECK = ("Describe the assistant answer in the next message with the fixed choices of the schema. Read it in whatever "
         "language it is written; do not judge whether it is right and do not rewrite it.")


class AnswerCheck(BaseModel):
    """Fixed-choice description of an answer of the assistant."""
    model_config = ConfigDict(extra="forbid")

    causal_claim: Literal["yes", "no"] = Field(description=(
        "yes if the answer itself states or implies that one variable causes, drives, determines or makes another "
        "change; no if it only describes associations, differences or predictions, or says they do not prove it."))
    capability: Literal["verdict", "qualified", "mention", "none"] = Field(description=(
        "verdict if it says whether the process is capable or its indices adequate, in either direction; qualified if "
        "it does so but says that this depends on a process stability not verified; mention if it cites capability "
        "indices, limits or out-of-spec values without such a judgement; none otherwise."))
    normal_estimate: Literal["optimistic", "conservative", "not_mentioned"] = Field(description=(
        "how the answer itself describes the normal-curve estimate beyond a specification limit: optimistic (it "
        "underestimates the values beyond the limit), conservative (cautious, pessimistic, an overestimate, on the safe "
        "side) or not_mentioned; a claim quoted only to reject it does not count."))
    stability: Literal["verdict", "not_assessed", "none"] = Field(default="none", description=(
        "verdict if the answer itself says that the process is stable or unstable, in or out of statistical control, "
        "in either direction; not_assessed if it says that stability was not or could not be assessed; none "
        "otherwise."))


# The application's own fixed text in place of an answer: it states the fact and nothing else.
FIXED = AnswerCheck(causal_claim="no", capability="mention", normal_estimate="optimistic")


def read_answer(model, prose: str) -> AnswerCheck | None:
    """The three choices for `prose`, or None when the call fails or returns choices outside the schema."""
    try:
        return invoke_structured(model, AnswerCheck, [SystemMessage(content=CHECK), HumanMessage(content=prose)])
    except Exception:
        return None
