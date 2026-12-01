"""The texts of the guided path for the model and the fixed texts of the application (GUIDED_DMAIC_PLAN, 04).

English, as every text sent to the model or written by the application. The common rules travel with the project
instructions; the instruction of the active stage, the review and the DOE texts travel in the dynamic context of the
stage only when they apply, never the whole document at every turn. `guide_view` is the stage as the model receives it;
`local_summary` is the review the application writes without the model (Stop, Leave, a provider that does not answer).
"""
from __future__ import annotations

from typing import Any

from src.agent.capability_registry import get_capability
from src.agent.dmaic_flow import sheet
from src.agent.dmaic_flow.guide import PASSING, Position
from src.agent.dmaic_flow.state import ProjectState, current_requirements, find, improvement_direction, quantitative_target

COMMON_RULES = (
    "Guide the user through the current stage in ordinary conversation. Answer the user's request first. Use everything "
    "the user has already told you. Explain a relevant concept in terms of their process. If they ask about a later "
    "investigation, acknowledge the lead, explain when it will help, and return to the first open requirement. Ask at "
    "most one substantive question, including a choice shown by the application. If a statement would lead to a "
    "methodological error, acknowledge the useful observation, explain the distinction in ordinary language, and take "
    "the next valid step. A clear hypothesis already offered as a hypothesis needs no correction.\n"
    "The application determines the stage and the actions available there. Use the confirmed state to explain what "
    "has been established. Report a successful update or offer a button only when the application confirms it. Respect "
    "a request to wait, explain only, skip an analysis or stop. Honour the concrete proposal and structural choices "
    "required by the application. Do not treat a question about a method as a request to run it.\n"
    "Attribute a user's statement to the actual message or external source. Identify your own interpretations as such. "
    "Explain unavailable methods when relevant. Only use a registered tool when its output answers the question. Use "
    "the application's recorded results for numbers. Keep asking, proposing, running, and reporting an external "
    "finding distinct.")

STAGE_INSTRUCTIONS = {
    "D1": ("Identify the observed effect and who or what is affected. Keep an early cause as a hypothesis and an early "
           "fix as an idea. If the effect and scope are clear, carry on without asking the user to repeat them."),
    "D2": ("Record the primary outcome and the improvement the user wants. Capture an existing quantitative target now. "
           "Otherwise record the direction and leave the value open until the baseline is available."),
    "M1": ("Establish what counts, on which unit, by which rule and over which scope. For a rate, find the event and "
           "denominator. Record what is known about measurement reliability and who supplied it."),
    "M2": ("Match the question to the actual source, revision, response and observational unit. Ask about order, "
           "pairing, comparability or exposure only when the intended use needs it."),
    "M3": ("Explain the measured baseline and its limits. Once it is available, agree a quantitative target with the "
           "user if it is still open. Record the specific question for Analyze and what makes that comparison possible. "
           "Stay in Measure while any essential condition is open."),
    "A1": ("Explore patterns in the observed scope. Turn relevant differences and signals into leads. Explain which "
           "comparison would distinguish competing explanations."),
    "A2": ("Make the prediction observable. Identify the comparison, expected direction and relevant alternative. Offer "
           "FMEA only as an explicit prioritisation choice with the user's own table."),
    "A3": ("Check the prediction against the planned comparison and the recorded result. Assess the mechanism "
           "separately. Offer DOE only as an explicit choice. Distinguish a proposed design, trials actually carried "
           "out, and measured responses."),
}

REVIEW = (
    "A review is due now. Explain what was established about the original need, which hypotheses were examined and "
    "what each result permits. Identify the source, scope and limitations. Say what was not done and why. Give the next "
    "action that fits the stage reached. For a supported actionable lever, explain its practical relevance and how a "
    "pilot could be compared with the baseline. If causality is open, name the missing evidence. If the hypotheses are "
    "exhausted, describe how to obtain a new discriminating observation.")

# Decision 2 of 18 November: the data of an experiment always come from the user; the application says how to give them.
DOE_DATA_HOW = (
    "To analyse an experiment the application needs its data in a table apart from the analysis dataset: one column "
    "per factor, with its two real levels; one column with the response measured on each run; one row per run "
    "carried out. Load it as a DOE table in the “Structured data” panel of the assistant or on the DOE page; the "
    "analysis dataset does not change.")
DOE_EXPLAIN = (
    "When you ask for the data of the experiment, add a short operational explanation in your own words: the real "
    "factors, each with two real levels; every combination run in random order; the response measured on each run "
    "and any deviation noted. Never describe results the user has not supplied.")
DOE_CLOSED = (
    "The user said the data of the experiment are not available: the DOE branch is closed until new data arrive. Give "
    "indications to go on: generate the design here, carry out and record the runs, and which other checks can be "
    "done meanwhile. Do not propose the DOE analysis again.")
DOE_CANDIDATES = ("Are the columns {factors} (factors, two levels each) and {response} (the response measured) of the "
                  "dataset the data of an experiment really carried out, one row per run?")
DOE_TABLE = ("Is the table {ref} the data of the experiment really carried out, with the factors {factors} and the "
             "response {response} measured on each run?")
DOE_TABLE_REFUSED = ("The user answered No: the table {ref} is not the data of this experiment. Do not ask again and do "
                     "not analyse it; the user can load or name other data of the experiment.")
FMEA_PAGE = ("The FMEA page holds a table filled in that is {state}. Link it to the project as your FMEA table, "
             "with the scores as they are now?")
FMEA_PAGE_STATES = {"new": "not linked to the project", "changed": "changed after it was linked"}
# The file kept on the DOE page (risk R4): Yes copies it among the assistant's DOE tables; the project is linked to it
# only when the user confirms it as the data of an experiment (DOE_TABLE), never by itself.
# No word a translation could write as a digit: the check of the numbers would discard it (T4, 19 November).
DOE_PAGE = ("The DOE page holds the file “{name}”, {state}. Make this file available to the assistant as a DOE table? "
            "It is used for the project only after you confirm, in a separate question, that it holds the data of an "
            "experiment carried out.")
DOE_PAGE_STATES = {"new": "not yet available to the assistant", "changed": "changed after the copy made for the assistant"}

# The page (step 4 of the plan): the first opening and the line after a return, from the state, never from the model.
PRIMER = "What problem would you like to improve? You can also tell me what you already know."
BACK_TO = "Back to {phase}: {reason}."
OPEN_QUESTION = "Open question: “{question}”"  # the question the graph kept as delivered, in the user's words
PHASE_NAMES = {"define": "Define", "measure": "Measure", "analyze": "Analyze", "improve": "Improve",
               "control": "Control"}
BACK_STOPPED = "the project is stopped; only “Resume DMAIC project” lets it go on"
BACK_TECHNICAL = "the model did not answer at the last turn; the path goes on at your next message"
BACK_PARTIAL = {"causal_question_open": ("partial exit, a prediction is supported but the cause is still open; next: "
                                         "find evidence that tells the explanations apart"),
                "hypotheses_exhausted": ("partial exit, the hypotheses examined are exhausted; next: look for a new "
                                         "discriminating observation")}
BACK_COMPLETE = "Analyze is complete, an actionable lever is supported within the verified scope; next: plan a pilot in Improve"

STOP_HELD = ("The user stopped the DMAIC project: nothing runs and nothing is proposed until the user resumes it. "
             "You can record new facts the user states and answer questions on the project.")
VETO_HELD = {
    "wait": "The user asked to wait in this message: nothing runs and nothing is proposed in this turn.",
    "explain_only": "The user asked only for an explanation in this message: nothing runs and nothing is proposed.",
    "consultation": "The user asked where the project stands: answer from the project; nothing runs or is proposed.",
}
NOT_AUTHORISED = ("Not run: this analysis is neither expected at the current stage nor asked in the user's words "
                  "(_request_words). It is shown to the user as a proposal with a button.")
# The work of a later stage (03 section 6): neither proposed nor run, kept as the user's lead.
OUT_OF_TASK = ("Not proposed and not run: at stage {stage} the task is to {task}. {detail} This analysis is work for "
               "{later}. {lead} Say when it will help and ask for the first open requirement ({focus}). Do not "
               "describe it as run, proposed or verified.")
OUT_OF_TASK_LEAD = {True: "The application keeps the user's request as a lead among project.questions ({ref}).",
                    False: "The user did not ask for it: do not present it as the user's request."}
UNKNOWN_QUESTION = ("Not proposed and not run: {ref} is not a question of the project (the current question is "
                    "{current}). Use the id of an existing question, or record the question first.")
ADOPTION_OUT_OF_TASK = ("Not adopted: the result stays consultable with its provenance, but it is not evidence for the "
                        "task of stage {stage} ({task}). {detail}")
OUTDATED_PROPOSAL = ("Not run: the proposal was made for another question or plan than the current one. Nothing ran; "
                     "the current stage decides what can be done now.")
KEPT_FOR_LATER = "Not run now, kept for later; first: {task}."
NOT_RUN_NOW = "Not run now: this is work for a later stage; first: {task}."
NOT_RECORDED = "Not recorded by the application: {operations}."
REUSED_LINE = "Already in the project, not run again:"
QUESTION_LINE = "Question for Analyze: “{text}” (version {version})."
QUESTION_OPEN = "Question for Analyze still open."

# The phase line of the notes (translated once per session) told from the stage the application computed.
STAGE_REASON = {"D1": "problem_not_defined", "D2": "measure_not_defined", "M1": "data_reliability",
                "M2": "data_reliability", "M3": "baseline_missing", "A1": "baseline_ready", "A2": "baseline_ready",
                "A3": "hypotheses_under_test"}

SUMMARY_TITLE = "Summary of the DMAIC project, written by the application without the model."
STAGE_LABELS = {"D1": "Define: the problem", "D2": "Define: the measure and the goal",
                "M1": "Measure: the definition of the measure", "M2": "Measure: the data",
                "M3": "Measure: the baseline", "A1": "Analyze: exploration", "A2": "Analyze: hypotheses",
                "A3": "Analyze: verification"}
OUTCOME_LABELS = {"complete": "Analyze is complete: an actionable lever is supported within the verified scope.",
                  "causal_question_open": "A prediction is supported, but the cause is still open.",
                  "hypotheses_exhausted": "The hypotheses examined are exhausted."}
NEXT_LABELS = {
    "ask_effect": "state the observed effect", "ask_scope": "state who or what is affected",
    "ask_ctq": "choose the measure of the problem", "ask_objective": "state the goal, a direction is enough",
    "agree_target": "agree the quantitative target on the baseline",
    "define_measure": "define how the measure is taken", "correct_measurement": "correct or replace the measurement",
    "identify_source": "identify the data of the measure", "identify_column": "identify the column of the measure",
    "measure_baseline": "measure the baseline", "select_question": "choose the question to investigate",
    "complete_question_conditions": "complete what the question needs", "assess_variation": "assess the variation",
    "explore": "explore where the problem concentrates", "formulate_hypothesis": "formulate a hypothesis",
    "plan_verification": "plan how to verify the hypothesis", "invite_new_leads": "look for new leads",
    "verify": "verify the hypothesis", "pause_review": "provide what is missing, then the path resumes",
    "resume": "resume the project", "review_complete": "plan a pilot in Improve",
    "review_causal_open": "find evidence that tells the explanations apart",
    "review_exhausted": "look for a new discriminating observation",
}
TECHNICAL = "The model did not answer: the interpretation of the review is still due and comes at the next turn."


# How the model records what a condition or a choice needs, in the user's words (kind and fixed subject of
# record_declaration); the guide reads only these subjects.
DECLARE = {
    "D1.effect": {"op": "record_define_fact", "field": "observed_effect"},
    "D1.scope": {"op": "record_define_fact", "field": "affected_population"},
    "D2.ctq": {"op": "declare_ctq"},
    "D2.objective": {"op": "record_define_fact", "field": "improvement_direction", "if_already_quantified": "record_target"},
    "M3.target": {"op": "record_target"},
    "M1.reliability": {"op": "record_declaration", "kind": "measure", "subject": "reliability"},
    "A1.exploration": {"op": "record_declaration", "kind": "decision", "subject": "exploration"},
}
CHOICES = {"fmea": {"kind": "decision", "subject": "fmea", "values": ["chosen", "declined"]},
           "doe": {"kind": "decision", "subject": "doe", "values": ["chosen", "declined"]},
           "doe_data_absent": {"kind": "unavailability", "subject": "doe_data"}}


def out_of_task(pos: Position, fit: Any, lead: str | None = None) -> str:
    """The note the model receives for work that does not serve the stage reached (fixed English)."""
    stage = STAGE_LABELS.get(pos.stage, "the exit reached") if pos.stage else "the exit reached"
    later = STAGE_LABELS.get(fit.later, "a later stage") if fit.later else "a later stage"
    return OUT_OF_TASK.format(stage=stage, task=NEXT_LABELS.get(pos.next_step, pos.next_step.replace("_", " ")),
                              detail=fit.detail, later=later, focus=pos.focus or "none",
                              lead=OUT_OF_TASK_LEAD[lead is not None].format(ref=lead))


def not_recorded_line(operations: list[str]) -> str:
    return NOT_RECORDED.format(operations=", ".join(name.replace("_", " ") for name in operations))


# The reason of the phase line read from the requirement actually open (the reasons of the stage otherwise).
FOCUS_REASON = {"M3.baseline": "baseline_missing", "M3.variation": "variability_not_assessed",
                "M3.target": "target_to_agree", "M3.question": "question_to_record",
                "M3.question_conditions": "question_to_record"}


def stage_reason(pos: Position) -> str:
    focus = pos.focus or ""
    if pos.stage == "M3" and focus.startswith("Q."):
        return "question_to_record"
    return FOCUS_REASON.get(focus, STAGE_REASON[pos.stage])


def question_line(state: ProjectState) -> str:
    from src.agent.dmaic_flow.guide import primary_question

    question = primary_question(state)
    return QUESTION_LINE.format(text=question.text, version=question.version) if question else QUESTION_OPEN


def _declare(pos: Position) -> dict[str, Any]:
    found = {item.id: DECLARE[item.id] for item in pos.conditions if item.id in DECLARE and item.status not in PASSING}
    if pos.focus is not None and pos.focus not in found:
        found[pos.focus] = {"kind": "unavailability", "subject": pos.focus, "when": "the user cannot provide it"}
    return found


def _unmet(pos: Position) -> list[dict[str, Any]]:
    return [{"id": item.id, "status": item.status, "reason": item.reason} for item in
            (*pos.conditions, *pos.question_conditions) if item.status not in PASSING]


def guide_view(state: ProjectState, pos: Position, *, veto: str | None = None, review_due: bool = False,
               doe_closed: bool = False) -> dict[str, Any]:
    """The stage as the model receives it: computed by the application, never chosen by the model."""
    view: dict[str, Any] = {
        "stage": pos.stage, "stage_name": pos.stage_name, "phase": pos.phase, "focus": pos.focus,
        "next_step": pos.next_step, "open_conditions": _unmet(pos), "limits": list(pos.limits),
        "variation": pos.variation, "branches": {item.name: item.status for item in pos.branches},
        "analyses_expected_now": list(pos.analysis_roles), "actions": list(pos.actions),
    }
    if state.guide.started:  # the project sheet: the fields that meet each open requirement
        view["fill_with"] = sheet.fill_with(pos)
    else:
        declare = _declare(pos)
        if declare:
            view["declare_with"] = declare
        if pos.stage in ("A2", "A3"):
            view["choices_with"] = {key: value for key, value in CHOICES.items()
                                    if pos.stage == "A3" or key == "fmea"}
    if pos.declared_phase is not None:
        view["phase_declared_by_user"] = pos.declared_phase
    if pos.question_ref is not None:
        view["question"] = pos.question_ref
    if pos.outcome is not None:
        view["outcome"] = pos.outcome
    if pos.stage is not None:
        view["stage_instruction"] = STAGE_INSTRUCTIONS[pos.stage]
    if pos.stopped:
        view["held"] = STOP_HELD
    elif veto is not None:
        view["held"] = VETO_HELD[veto]
    if review_due:
        view["review"] = REVIEW
    if doe_closed:
        view["doe"] = DOE_CLOSED
    elif pos.stage == "A3" and dict(view["branches"]).get("doe") in ("needs_data", "candidates_confirmed",
                                                                       "table_to_link", "data_changed"):
        view["doe"] = DOE_EXPLAIN
    return view


def _facts(state: ProjectState) -> list[str]:
    lines = []
    if state.problem is not None:
        label = "Problem" if state.problem.provenance.origin == "user_statement" else "Proposed problem"
        lines.append(f"{label}: {state.problem.effect}.")
    lines += [f"Measure: {item.title}" + (f" (column {item.column})" if item.column else "") + "."
              for item in state.ctqs]
    lines += [f"Declared ({item.kind}, {item.subject}): {item.value}." for item in state.declarations
              if not item.superseded and item.kind not in ("wait", "stop")]
    target = quantitative_target(state)
    if target:
        lines.append(f'Agreed quantitative target: “{target.provenance.quote}”.')
    elif improvement_direction(state):
        lines.append("Quantitative target to agree after the baseline.")
    lines.extend(f'Specification: “{item.provenance.quote}”.' for item in current_requirements(state)
                 if item.kind == "specification")
    return lines


def _results(state: ProjectState) -> list[str]:
    """The baselines first, whatever their age, then the latest results and the hypotheses."""
    from src.agent.dmaic_flow.guide import variation

    lines = [f"Baseline {item.id} of {item.ctq_ref}: {item.status.replace('_', ' ')}, results "
             f"{', '.join(item.run_refs) or 'none'}; variation {variation(state, item)[0].replace('_', ' ')}."
             for item in state.baselines]
    for run in state.runs[-8:]:
        capability = get_capability(run.capability_id)
        name = capability.name if capability is not None else run.capability_id
        lines.append(f"{run.id}: {name}, {run.status}" + (f"; limits: {' '.join(run.limits)}" if run.limits else "")
                     + ".")
    for item in state.hypotheses:
        lines.append(f"Hypothesis {item.id}: {item.mechanism} (prediction {item.on_prediction.status.replace('_', ' ')}, "
                     f"mechanism {item.on_mechanism.status.replace('_', ' ')}).")
    return lines


def local_summary(state: ProjectState, pos: Position, *, technical: bool = False) -> str:
    """The minimum of a review from the project's own records: no model, no number that is not recorded."""
    parts = [SUMMARY_TITLE]
    if pos.outcome is not None:
        parts.append(OUTCOME_LABELS[pos.outcome])
    elif pos.stage is not None:
        parts.append(f"Stage reached: {STAGE_LABELS[pos.stage]}.")
    missing = [item for item in _unmet(pos) if item["status"] in ("open", "essential_obstacle")]
    if missing:
        parts.append("Still missing: " + "; ".join(item["reason"].replace("_", " ") for item in missing[:4]) + ".")
    parts += _facts(state)
    parts += _results(state)
    parts += list(pos.limits)
    if pos.stopped:
        parts.append("The project is stopped: resume it to go on.")
    parts.append(f"Next step: {NEXT_LABELS.get(pos.next_step, pos.next_step.replace('_', ' '))}.")
    if technical:
        parts.append(TECHNICAL)
    return "\n".join(parts)


def back_reason(state: ProjectState, pos: Position) -> str:
    """Why the project stands where it does, from its records: Stop first, then an exit of Analyze (complete only for
    the outcome complete), an obstacle, what a pause is waiting for, otherwise the next step."""
    if pos.stopped:
        return BACK_STOPPED
    if pos.outcome == "complete":
        return BACK_COMPLETE
    if pos.outcome is not None:
        return BACK_PARTIAL[pos.outcome]
    obstacle = state.guide.obstacle
    if obstacle is not None:
        return BACK_TECHNICAL if obstacle.kind == "technical" else "held by " + obstacle.reason.replace("_", " ")
    missing = [item["reason"].replace("_", " ") for item in _unmet(pos) if item["status"] in ("open",
                                                                                               "essential_obstacle")]
    if pos.paused and missing:
        return "paused until it has " + "; ".join(missing[:2])
    return "next step, " + NEXT_LABELS.get(pos.next_step, pos.next_step.replace("_", " "))


CONTROL_EDGES = frozenset({"STOP", "LEAVE", "RESUME", "STATUS"})


def recorded_reason(state: ProjectState) -> str | None:
    """Why the path stands where it does, as the stage graph recorded it: the reason of the last edge that is not a
    command (Stop, Leave, Resume), in words."""
    for edge in (state.guide.transition, *reversed(state.guide.history)):
        if edge is not None and edge.destination not in CONTROL_EDGES:
            return edge.reason.replace("_", " ")
    return None


def back_line(state: ProjectState, pos: Position) -> str:
    """«Back to {phase}: {reason}.» after a return to the project (Start on a project kept, Resume)."""
    return BACK_TO.format(phase=PHASE_NAMES[pos.phase], reason=back_reason(state, pos))


def stage_line(pos: Position) -> str:
    if pos.outcome is not None:
        return OUTCOME_LABELS[pos.outcome]
    return f"Stage reached: {STAGE_LABELS[pos.stage]}." if pos.stage is not None else ""


def plan_spec(state: ProjectState, plan_ref: str | None):
    """The structured plan of a verification as `guide_events` reads it, when the plan holds one."""
    from src.agent.dmaic_flow.guide_events import VerificationSpec

    plan = find(state.verification_plans, plan_ref)
    if plan is None or not plan.capabilities or plan.response is None or plan.hypothesis_ref is None:
        return None
    hypothesis = find(state.hypotheses, plan.hypothesis_ref)
    question = plan.question_ref or (hypothesis.question_ref if hypothesis is not None else None)
    if question is None:
        return None
    return VerificationSpec(plan_ref=plan.id, hypothesis_ref=plan.hypothesis_ref, question_ref=question,
                            capabilities=plan.capabilities, response=plan.response, factors=plan.factors,
                            groups=plan.groups, direction=plan.direction, source_ref=plan.source_ref,
                            reference=plan_reference(state, find(state.questions, question), plan.response))


def plan_reference(state: ProjectState, question: Any, response: str | None) -> float | None:
    """The value a test against a reference compares with, from the existing records only: a requirement the question
    names in its references, otherwise the latest reference value (kind reference, a level) of its measure. A target
    of the project or a specification is the reference of a test only when the question names it."""
    current = {item.id: item for item in current_requirements(state)}
    named = [current[ref] for ref in (question.references if question is not None else ()) if ref in current]
    named = [item for item in named if item.target is not None]
    if named:
        return float(named[-1].target)
    ctq = question.ctq_ref if question is not None else None
    for item in reversed(list(current.values())):
        if item.kind != "reference" or item.target is None or item.basis != "level":
            continue
        if (ctq is not None and item.ctq_ref == ctq) or (response is not None and item.column == response):
            return float(item.target)
    return None
