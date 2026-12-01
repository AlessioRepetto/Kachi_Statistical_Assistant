"""The reading of an answer without calculations (TOOL_ROUTES_AND_PROPOSALS_PLAN.md phase 3, user decision of 2026-11-05).

When a turn ends with an answer and no analysis call, a short structured call receives the user's message, the answer
and the names of the visible tools, and describes them with two fixed choices, in whatever language they are written:
whether the answer describes or announces an analysis on the loaded data that one of the visible tools could run now,
and whether the user asked not to calculate, to wait or only for an explanation. Only with yes and no does the
application ask the model once more to prepare those analyses as a proposal (`PREPARE`): the third exception to «no
retry» of AGENTS.md. No list of words reads either text; when the reading does not answer, nothing more happens.
A third choice (user decision of 2026-12-01) says whether the answer gives an evaluation, a summary or conclusions: the
page then puts the «Add to executive summary» button under it, with no further call.
"""
from __future__ import annotations

import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from src.agent.capability_registry import get_capability
from src.agent.llm_factory import invoke_structured

CHECK = ("The next message holds the user's latest message, the assistant's answer and the analysis tools the assistant "
         "could call. Describe them with the fixed choices of the schema, reading the texts in whatever language they "
         "are written; do not judge whether the answer is right and do not rewrite it.")

PREPARE = ("Your answer above describes or announces analyses on the loaded data that the tools you have can run now. "
           "Prepare exactly those analyses as tool calls with _execute=false (at most five), with the columns and "
           "values that the user, the data or the defaults give: the application shows them to the user with buttons "
           "to run or cancel them. Do not add analyses your answer does not describe and write no text. If none of "
           "them can be prepared with these tools, call no tool.")


def _all_required(schema: dict, _model) -> None:
    # The default keeps readings without the third choice valid; the model is still asked for every choice.
    schema["required"] = list(schema.get("properties", {}))


class ProposalCheck(BaseModel):
    """Fixed-choice description of an answer without calculations."""
    model_config = ConfigDict(extra="forbid", json_schema_extra=_all_required)

    describes_runnable_analysis: Literal["yes", "no"] = Field(description=(
        "yes if the answer describes, suggests or announces one or more analyses on the user's loaded data that one "
        "of the listed tools could run now (the columns needed exist and no value only the user can give is missing); "
        "no if it only explains a concept or a method, answers from results already computed, asks for missing "
        "information, or says that the analysis is not available here."))
    user_wants_no_calculation: Literal["yes", "no"] = Field(description=(
        "yes if the user's message asks not to calculate or run anything, to wait, or only for an explanation of how "
        "something works or what it would show; no otherwise."))
    gives_assessment: Literal["yes", "no"] = Field(default="no", description=(
        "yes if the answer gives the user an evaluation, a summary or conclusions about the loaded data, the results "
        "already computed or the project, which a person could put in a report as it is (for example a judgement on "
        "whether a target is met, a recap of the findings with their limits, an assessment of a process), also when it "
        "ends with a question; no if it mainly asks a question or for missing information, explains a concept or a "
        "method, proposes or announces analyses, refuses, greets or confirms."))


def read_proposal(model, prompt: str, answer: str, visible: list[str]) -> ProposalCheck | None:
    """The two choices for this answer, or None when the call fails or returns choices outside the schema."""
    tools = [{"id": item, "name": get_capability(item).name} for item in visible if get_capability(item) is not None]
    content = json.dumps({"user_message": prompt, "assistant_answer": answer, "tools": tools}, ensure_ascii=False)
    try:
        return invoke_structured(model, ProposalCheck, [SystemMessage(content=CHECK), HumanMessage(content=content)])
    except Exception:
        return None


def wants_proposal(reading: ProposalCheck | None) -> bool:
    return (reading is not None and reading.describes_runnable_analysis == "yes"
            and reading.user_wants_no_calculation == "no")


def gives_assessment(trace: list[dict]) -> bool:
    """The turn's answer was read as an evaluation, a summary or conclusions and no proposal was prepared on it."""
    if any(item.get("node") == "proposal_prepare" and item.get("outcome") == "prepared" for item in trace):
        return False
    return any(item.get("node") == "proposal_check" and item.get("outcome") == "read"
               and item.get("gives_assessment") == "yes" for item in trace)


def prepared_calls(calls: list[dict], visible: list[str]) -> list[dict]:
    """Only registered analyses among the visible tools, always as a proposal; anything else makes the attempt void."""
    if not calls or any(call.get("name") not in visible or get_capability(call.get("name")) is None
                        or not isinstance(call.get("args"), dict) for call in calls):
        return []
    return [{**call, "args": {**call["args"], "_execute": False}} for call in calls]
