"""ProblemFrame: decomposition of a broad request into analytical questions, before any operation is chosen.

The model may propose question ids; Python keeps only ids of the approved knowledge, adds the questions that the
wording clearly raises and validates every referenced column. The frame authorises nothing: a broad ANALYZE frame
yields a deterministic plan made only of operations that need no choice the user has not made, and that plan goes
through the usual validation, resolution and approval gates.
"""
from __future__ import annotations

import re
from typing import Any

from src.agent.analysis_knowledge import OPERATION_REGISTRY, QUESTION_REGISTRY, QUESTIONS
from src.agent.engagement import _plain, metadata_column_names
from src.agent.memory import AnalyticalContext, Provenance
from src.agent.planning import non_outcome_values
from src.agent.requirements import question_instances_for
from src.agent.variable_profile import HIGH_CARDINALITY
from src.agent.schemas import (
    AnalysisPlanProposal,
    EngagementMode,
    PlanStepProposal,
    ProblemFrame,
    RequestInterpretation,
)


PROBLEM_GOAL_ID = "problem_investigation"
MAX_FRAME_QUESTIONS = 9

_PROBLEM = tuple(re.compile(pattern) for pattern in (
    r"\bproblem", r"\bcriticita\b", r"\banomal", r"\bstran[io]", r"\bpreoccup", r"\bissues?\b", r"\bgoes? wrong\b",
    r"\bsomething wrong\b",
))
_DRIVERS = tuple(re.compile(pattern) for pattern in (
    r"\bda cosa dipend", r"\bdipend", r"\bdetermin", r"\bcaus[ae]\b", r"\binfluenz", r"\bfattori\b", r"\bquali variabili\b",
    r"\bleg[ao]t[ie]\b", r"\bcosa (?:fa|guida|spiega)\b", r"\bwhat (?:drives|affects|influences|causes)\b", r"\bdrivers?\b",
    r"\bdepends? on\b", r"\bcosa c.entra\b", r"\bc.entrano\b",
))
_ACTION = tuple(re.compile(pattern) for pattern in (
    r"\bagire\b", r"\bintervenire\b", r"\bintervengo\b", r"\bazion[ei]\b", r"\bcosa potrei fare\b", r"\bcosa posso fare\b",
    r"\bwhat (?:can|could|should) i do (?:about|to)\b", r"\bhow (?:can|could|should) i act\b",
))
_CRITERION = tuple(re.compile(pattern) for pattern in (
    r"\bcapab", r"\bcapace\b", r"\bspecific[ahe]", r"\bbenchmark\b", r"\bconform", r"\bobiettivo di\b", r"\baccettabil",
    r"\bbuon[oie]\b", r"\bcattiv[oie]\b", r"\bgood or bad\b", r"\bcapable\b", r"\bwithin spec",
))
_STABILITY = tuple(re.compile(pattern) for pattern in (
    r"\bstabil", r"\bsotto controllo\b", r"\bcause speciali\b", r"\bin control\b", r"\bstable\b",
))
_CRITERION_ARGUMENTS = {"target", "lsl", "usl"}
_NEEDS_COLUMN = {"describe_numeric_distribution", "plot_histogram", "plot_boxplot"}


def _matches(patterns: tuple[re.Pattern, ...], plain: str) -> bool:
    return any(pattern.search(plain) for pattern in patterns)


def derive_questions(text: str) -> list[str]:
    """Questions the wording clearly raises (not exhaustive: the model's proposals are merged in by `build_problem_frame`).

    A problem, a driver or an action cue also needs the baseline question of how the outcome behaves."""
    plain = _plain(text)
    found: list[str] = []
    if _matches(_PROBLEM, plain):
        found += ["assess_data_adequacy", "characterize_outcome", "assess_performance_against_criterion"]
    if _matches(_DRIVERS, plain):
        found += ["characterize_outcome", "compare_outcome_across_groups", "assess_numeric_associations"]
    if _matches(_ACTION, plain):
        found += ["characterize_outcome", "assess_action_readiness"]
    if _matches(_CRITERION, plain):
        found.append("assess_performance_against_criterion")
    if _matches(_STABILITY, plain):
        found.append("assess_process_stability")
    return list(dict.fromkeys(found))


def valid_question_ids(proposed: list[str]) -> tuple[list[str], list[str]]:
    kept = list(dict.fromkeys(item for item in proposed if item in QUESTION_REGISTRY))
    return kept, [item for item in dict.fromkeys(proposed) if item not in QUESTION_REGISTRY]


def _ordered(ids: set[str] | list[str]) -> list[str]:
    wanted = set(ids)
    return [question.id for question in QUESTIONS if question.id in wanted][:MAX_FRAME_QUESTIONS]


def resolve_outcome(interpretation: RequestInterpretation, facts: dict[str, Any], context: AnalyticalContext | None,
                    columns: set[str]) -> tuple[str | None, str | None]:
    """Outcome the user has stated (this turn or earlier, already validated) and its provenance; never chosen by Python."""
    stated = facts.get("primary_outcome")
    if stated:
        return stated, facts.get("primary_outcome_source") or Provenance.USER_EXPLICIT.value
    other_roles = non_outcome_values(interpretation.proposed_arguments)
    named = [name for name in dict.fromkeys(interpretation.target_variables) if name not in other_roles]
    if len(named) == 1 and (not columns or named[0] in columns):
        return named[0], Provenance.USER_EXPLICIT.value
    if context is not None and context.primary_outcome and (not columns or context.primary_outcome in columns):
        return context.primary_outcome, context.primary_outcome_source.value if context.primary_outcome_source else None
    return None, None


EXPLANATORY_TYPES = {"binary", "categorical", "numeric_discrete", "numeric_continuous"}
MAX_CANDIDATES = 12


def explanatory_candidates(profiles: dict[str, Any] | None, outcome: str | None) -> tuple[list[str], list[str]]:
    """Plausible explanatory columns and the identifier-like columns left out, from the deterministic profiles.
    They are candidates for the user to confirm, never an approved predictor/group set."""
    candidates: list[str] = []
    identifiers: list[str] = []
    for name, profile in (profiles or {}).items():
        kind = profile["statistical_type"] if isinstance(profile, dict) else profile.statistical_type.value
        distinct = profile["distinct_count"] if isinstance(profile, dict) else profile.distinct_count
        if name == outcome:
            continue
        if kind == "identifier":
            identifiers.append(name)
        elif kind in EXPLANATORY_TYPES and not (kind == "categorical" and distinct > HIGH_CARDINALITY):
            candidates.append(name)
    return candidates[:MAX_CANDIDATES], identifiers[:MAX_CANDIDATES]


def _open_decisions(question_ids: list[str], outcome: str | None, criterion_stated: bool,
                    candidates: list[str] | None = None, identifiers: list[str] | None = None) -> list[str]:
    decisions: list[str] = []
    ids = set(question_ids)
    if "characterize_outcome" in ids and outcome is None:
        decisions.append("which numeric variable is the response variable (Y/CTQ)")
    if "assess_performance_against_criterion" in ids and not criterion_stated:
        decisions.append("a target, specification limits or a benchmark to judge the observed level")
    if "assess_process_stability" in ids:
        decisions.append("the column that defines the order of the observations and how the measurements are structured")
    if ids & {"compare_outcome_across_groups", "assess_numeric_associations", "assess_multivariable_explanation"}:
        extra = ""
        if candidates:
            extra = "; plausible candidates: " + ", ".join(candidates)
        if identifiers:
            extra += "; excluded because they are identifiers: " + ", ".join(identifiers)
        decisions.append("which explanatory or grouping variables to consider (the choice is yours" + extra + ")")
    if "identify_investigation_priorities" in ids:
        decisions.append("which category column to prioritize")
    if "assess_action_readiness" in ids:
        decisions.append("which evidence is needed before proposing an action: with only observed associations "
                         "investigation priorities are formulated, not proven interventions")
    return decisions[:8]


def build_problem_frame(interpretation: RequestInterpretation, text: str, metadata: dict[str, Any], *,
                        mode: str | None, facts: dict[str, Any] | None = None,
                        context: AnalyticalContext | None = None, resumed: bool = False,
                        profiles: dict[str, Any] | None = None) -> tuple[ProblemFrame, list[str]]:
    """Validated frame plus the proposed question ids that were dropped.

    `broad` means: an ANALYZE request with no named operation whose questions include one that can start without any
    further user choice. A resumed plan, a reference to earlier work or an explicit operation never makes it broad."""
    columns = metadata_column_names(metadata)
    kept, dropped = valid_question_ids(list(interpretation.analytical_questions))
    questions = _ordered({*kept, *derive_questions(text)})
    requested = {*interpretation.explicit_operations, *interpretation.direct_operations}
    if requested:
        # The current question is the one the named operations answer; the backlog of other questions stays outside.
        questions = [item for item in questions if requested & set(QUESTION_REGISTRY[item].operations)]
    outcome, source = resolve_outcome(interpretation, facts or {}, context, columns)
    stated_arguments = {key for key, value in interpretation.proposed_arguments.items() if value is not None}
    # A criterion belongs to the variable it was stated for: a target on `age` never judges `score`.
    subject = criterion_subject(interpretation, outcome)
    stated_now = bool(stated_arguments & _CRITERION_ARGUMENTS) and (outcome is None or subject in {None, outcome})
    criterion = "stated" if (stated_now or (context is not None and context.criterion_for(outcome) is not None)) else "unknown"
    phase = (facts or {}).get("dmaic_phase") or (context.dmaic_phase.value if context and context.dmaic_phase else None)
    named = bool(interpretation.explicit_operations or interpretation.direct_operations)
    answered = [item for item in questions if context is not None and item in answered_for_outcome(context, outcome)]
    remaining = [item for item in questions if item not in answered]
    automatic = any(QUESTION_REGISTRY[item].automatic for item in remaining)
    free = mode == EngagementMode.ANALYZE.value and not named and not resumed
    broad = free and len(questions) >= 2 and automatic
    # Everything that can start was already answered earlier: advance to what is still open instead of repeating it.
    advance = free and bool(answered) and bool(remaining) and not automatic
    roles: dict[str, list[str]] = {}
    if outcome:
        roles["outcome"] = [outcome]
    others = [name for name in dict.fromkeys(interpretation.target_variables)
              if name != outcome and (not columns or name in columns)]
    if others:
        roles["named_by_user"] = others[:5]
    candidates, identifiers = explanatory_candidates(profiles, outcome)
    explanatory = bool(set(questions) & {"compare_outcome_across_groups", "assess_numeric_associations",
                                         "assess_multivariable_explanation"})
    if explanatory and candidates:
        roles["explanatory_candidates"] = candidates
    if explanatory and identifiers:
        roles["excluded_identifiers"] = identifiers
    instances = question_instances_for(
        questions, interpretation.model_dump(mode="json"),
        context_questions=list(context.questions) if context is not None else None,
        criteria=list(context.criteria) if context is not None else None, outcome=outcome)
    frame = ProblemFrame(
        goal_summary=interpretation.analysis_goal, dmaic_phase=phase, primary_outcome=outcome,
        primary_outcome_source=source, performance_criterion_status=criterion, question_ids=questions,
        open_decisions=_open_decisions(remaining, outcome, criterion == "stated", candidates if explanatory else None,
                                       identifiers if explanatory else None), candidate_variable_roles=roles,
        broad=broad, answered_question_ids=answered, advance=advance,
        question_instances=[item.model_dump(mode="json") for item in instances], criterion_subject=subject)
    return frame, dropped


def criterion_subject(interpretation: RequestInterpretation, outcome: str | None) -> str | None:
    """The variable a stated criterion refers to: the column of the stated step (value/column/response), else the only
    variable the message names that no other role takes, else the outcome."""
    stated = interpretation.proposed_arguments
    for key in ("column", "value_col", "response_col", "y_col", "numeric_col"):
        if isinstance(stated.get(key), str):
            return stated[key]
    named = [name for name in dict.fromkeys(interpretation.target_variables) if name not in non_outcome_values(stated)]
    return named[0] if len(named) == 1 else outcome


def answered_for_outcome(context: AnalyticalContext, outcome: str | None) -> set[str]:
    """Question kinds already answered (with evidence) for the same response variable: an answer about another
    variable is not an answer to this one."""
    answered: set[str] = set()
    for question in context.questions:
        if question.coverage != "ANSWERED":
            continue
        response = question.roles.get("response")
        if outcome is None or response is None or response == outcome:
            answered.add(question.kind)
    return answered


def outcome_question(target_variables: list[str]) -> str:
    named = list(dict.fromkeys(target_variables))
    options = f" You named {', '.join(named)}: which of these is the response variable?" if len(named) > 1 else ""
    return ("To understand whether there is a problem we first need to know which numeric variable is the response variable "
            "(Y/CTQ) to assess. Which column do you want to use?" + options)


def advance_text(frame: dict[str, Any]) -> str:
    """Deterministic answer when the questions that could start were already answered: say what is done, what is next
    and which choice is missing. Nothing runs."""
    done = [QUESTION_REGISTRY[item].title for item in frame["answered_question_ids"]]
    nxt = [QUESTION_REGISTRY[item].title for item in frame["question_ids"] if item not in frame["answered_question_ids"]]
    text = ("On these data you already have: " + "; ".join(done) + ". I will not repeat them. The next step concerns: "
            + "; ".join(nxt) + ".")
    if frame["open_decisions"]:
        text += " To continue I need: " + "; ".join(frame["open_decisions"]) + "."
    return text + (" I have not run any analysis: observed associations and differences are hypotheses to investigate, "
                   "not proven causes or interventions.")


def plan_from_frame(frame: ProblemFrame) -> AnalysisPlanProposal | None:
    """Deterministic abstract plan of a broad frame: only the `automatic` operations of its questions, on the outcome.

    None when no question of the frame has an automatic operation left (orientation without an operational plan: never an
    empty plan). The result is still an untrusted proposal for `validate_plan`, which applies the response-mode filter, the
    goal's essentiality and the usual limits."""
    steps: list[PlanStepProposal] = []
    seen: set[str] = set()
    for question_id in frame.question_ids:
        if question_id in frame.answered_question_ids:
            continue
        question = QUESTION_REGISTRY[question_id]
        for operation in question.automatic:
            if operation in seen or operation not in OPERATION_REGISTRY or len(steps) >= 5:
                continue
            seen.add(operation)
            variables = {"column": frame.primary_outcome} if operation in _NEEDS_COLUMN and frame.primary_outcome else {}
            steps.append(PlanStepProposal(step_id=f"s{len(steps) + 1}", operation=operation, purpose=question.title,
                                          variables=variables))
    return AnalysisPlanProposal(goal_id=PROBLEM_GOAL_ID, steps=steps) if steps else None


def frame_prompt_payload(frame: ProblemFrame | dict | None) -> dict[str, Any] | None:
    """Bounded frame description for model prompts: question meanings and open decisions, never capability ids."""
    if frame is None:
        return None
    data = frame if isinstance(frame, dict) else frame.model_dump(mode="json")
    return {"goal_summary": data["goal_summary"], "primary_outcome": data["primary_outcome"],
            "dmaic_phase": data["dmaic_phase"], "performance_criterion": data["performance_criterion_status"],
            "questions": [{"id": item, "meaning": QUESTION_REGISTRY[item].meaning} for item in data["question_ids"]],
            "open_decisions": data["open_decisions"], "executes_nothing": True}


def frame_notes(frame: dict[str, Any] | None) -> dict[str, Any] | None:
    """Deterministic, user-readable part of the frame for the explanation package (titles only)."""
    if not frame or not frame.get("question_ids"):
        return None
    return {"questions": [QUESTION_REGISTRY[item].title for item in frame["question_ids"]],
            "broad": bool(frame.get("broad")),
            "criterion_known": frame["performance_criterion_status"] == "stated",
            "note": "The listed questions that do not correspond to an analysis run in this answer remain to be evaluated."}
