"""What the project shows: the view sent to the model and the lines of the project panel, both built by Python.

The text of a claim is written here from its fields with fixed sentences (user decision of 30 October): the free text
the model gave is never shown and never sent back, so a claim cannot say more than its type, its assertion and the
values Python read.
"""
from __future__ import annotations

from typing import Any

from src.agent.capability_registry import get_capability
from src.agent.chart_reading import fmt
from src.agent.dmaic_flow.commit import baseline_sufficient
from src.agent.dmaic_flow.guide_texts import NEXT_LABELS, OPEN_QUESTION, recorded_reason
from src.agent.dmaic_flow.notes import REASONS
from src.agent.dmaic_flow.state import (
    AnalysisRun,
    EvidenceClaim,
    ProjectState,
    baseline_ready,
    current_requirements,
    declared,
    primary_ctq,
    improvement_direction,
    quantitative_target,
    find,
)

CLAIM_TYPES = {
    "data_description": "Description of the data",
    "priority": "Priority, not a cause",
    "population_inference": "Inference on the population",
    "association": "Association, not causality",
    "model_fit": "Fit of a model",
    "diagnostic_description": "Diagnostic description",
    "statistical_signal": "Signal of an implemented control-chart rule",
    "causal_support_in_scope": "Causal support within the verified scope",
    "intervention_effect_in_scope": "Effect of the intervention within the verified scope",
    "operational_readiness": "Control plan reported as operational",
}
ASSERTIONS = {
    "none": "",
    "difference_detected": "a difference was detected",
    "not_rejected": "the null hypothesis was not rejected, which does not show equivalence",
    "equivalence": "equivalence shown by an external result",
    "absence_of_effect": "absence of effect shown by an external result",
    "equality": "equality shown by an external result",
}
STATUS = {"open": "open", "in_progress": "in progress", "waiting": "waiting", "resolved_in_scope": "resolved in scope",
          "needs_review": "to review", "cancelled": "cancelled", "not_assessed": "not assessed",
          "supported_in_scope": "supported in scope", "contradicted_in_scope": "contradicted in scope",
          "inconclusive": "inconclusive", "answered": "answered", "partially_answered": "partly answered"}
SOURCES = {"project_mode": "computed in the project", "conversation_mode": "computed in the conversation"}
MAX_RUNS_SHOWN = 15


def _name(capability_id: str) -> str:
    capability = get_capability(capability_id)
    return capability.name if capability is not None else capability_id


def _arguments(run: AnalysisRun) -> str:
    items = [f"{key}={value}" for key, value in run.arguments.items() if value not in (None, [], "")]
    if run.scope_columns:
        items.insert(0, "columns=" + ",".join(run.scope_columns))
    text = ", ".join(items)
    return text if len(text) <= 160 else text[:157] + "…"


def _value(value: Any) -> str:
    return fmt(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def claim_text(claim: EvidenceClaim, state: ProjectState) -> str:
    """The claim in fixed sentences from its fields: type, assertion, the values Python read, sources and limits."""
    parts = [CLAIM_TYPES[claim.claim_type]]
    if ASSERTIONS[claim.assertion]:
        parts.append(ASSERTIONS[claim.assertion])
    sources = []
    for ref in claim.run_refs:
        run = find(state.runs, ref)
        sources.append(f"{_name(run.capability_id)} ({ref})" if run is not None else ref)
    sources += [f"external result {ref}" for ref in claim.external_refs]
    text = ": ".join([parts[0], ", ".join(parts[1:])]) if len(parts) > 1 else parts[0]
    if sources:
        text += " — from " + ", ".join(sources)
    if claim.numbers:
        text += "; values: " + "; ".join(f"{item.path.split('.')[-1]} = {_value(item.value)}" for item in claim.numbers)
    if claim.limits:
        text += "; limits: " + " ".join(claim.limits)
    if claim.status == "needs_review":
        text += " (to review)"
    return text + "."


def _provenance(origin: str) -> str:
    return "declared by you" if origin == "user_statement" else "proposed by the assistant, to be confirmed"


def run_line(run: AnalysisRun) -> str:
    ceiling = ", ".join(CLAIM_TYPES[item].split(",")[0].lower() for item in run.conclusion_ceiling) or "none"
    origin = SOURCES[run.source] + (f" at turn {run.source_turn}" if run.source_turn else "")
    return (f"{run.id}: {_name(run.capability_id)} ({_arguments(run)}) — {run.status}, {origin}; "
            f"conclusions allowed: {ceiling}" + (f"; limits: {' '.join(run.limits)}" if run.limits else ""))


STAGE_TITLES = {"D1": "Define, the problem", "D2": "Define, the measure and the goal",
                "M1": "Measure, the definition of the measure", "M2": "Measure, the data",
                "M3": "Measure, the baseline", "A1": "Analyze, exploration", "A2": "Analyze, hypotheses",
                "A3": "Analyze, verification"}


def _guided_lines(state: ProjectState, position: Any) -> list[str]:
    """The point the stage graph recorded (stage, reason, open question), the phase the user declared, what holds the
    path and what can be done."""
    reason = recorded_reason(state)
    if position.outcome is not None:
        lines = [f"Stage (computed by the application): Analyze, exit {position.outcome.replace('_', ' ')}."]
    else:
        lines = [f"Stage (computed by the application): {STAGE_TITLES[position.stage]}"
                 + (f"; reason: {reason}" if reason else "") + "."]
    declared = state.phase is not None and state.phase.provenance.origin == "user_statement"
    lines.append(f"Phase declared by you: {state.phase.phase.capitalize()}." if declared else
                 "Phase declared by you: none.")
    if position.stopped:
        lines.append("Stopped: nothing runs until you resume the project.")
    elif state.guide.obstacle is not None:
        lines.append(f"Obstacle ({state.guide.obstacle.kind}): {state.guide.obstacle.reason.replace('_', ' ')}.")
    elif position.paused:
        lines.append(f"Paused: {reason or 'a requirement is missing'}.")
    else:
        lines.append("Obstacle: none.")
    if state.guide.open_question:
        lines.append(OPEN_QUESTION.format(question=state.guide.open_question))
    lines += [f"Limit: {item}" for item in position.limits]
    if position.stopped:
        lines.append("Action available: “Resume DMAIC project”; “Sum up the project” shows where it stands.")
    else:
        lines.append(f"Action available: {NEXT_LABELS.get(position.next_step, position.next_step.replace('_', ' '))}.")
    return lines


def panel_lines(state: ProjectState, pending: list[dict[str, Any]] = (), position: Any = None) -> list[str]:
    """English lines of the «DMAIC project» panel; with the guided path, the computed stage comes first."""
    lines = []
    if position is not None:
        lines += _guided_lines(state, position)
        facts = define_facts(state)
        if facts["affected_population"]:
            lines.append(f'Affected population: “{facts["affected_population"]}”.')
        if not state.problem and facts["observed_effect"]:
            lines.append(f'Observed effect: “{facts["observed_effect"]}”.')
        if facts["improvement_direction"]:
            lines.append(f'Improvement direction: “{facts["improvement_direction"]}”.')
        if facts["target_status"] == "agree_after_baseline":
            lines.append("Quantitative target to agree after the baseline.")
    elif state.phase is not None:
        reason = f": {REASONS[state.phase.reason_id]}" if state.phase.reason_id else ""
        lines.append(f"Phase: {state.phase.phase.capitalize()} ({_provenance(state.phase.provenance.origin)}{reason}).")
    else:
        lines.append("Phase: not recognised yet.")
    if state.problem is not None:
        lines.append(f"Problem: {state.problem.effect} ({_provenance(state.problem.provenance.origin)}).")
    lines += [f"Measure (CTQ) {item.id}: {item.title}" + (f", column {item.column}" if item.column else "")
              + (f", unit {item.unit}" if item.unit else "") + "." for item in state.ctqs]
    for item in current_requirements(state):
        values = ", ".join(f"{name.upper()} {fmt(value)}" for name, value in (("lsl", item.lsl), ("usl", item.usl),
                                                                              ("target", item.target)) if value is not None)
        lines.append(f"Requirement {item.id} ({item.kind.replace('_', ' ')}): {values}.")
    for item in state.baselines:
        if position is None:
            ready = "ready for Analyze" if baseline_ready(item) else "not ready for Analyze"
        else:
            ready = "baseline assessed" if baseline_sufficient(state, item) else "baseline assessment open"
        lines.append(f"Baseline {item.id}: {item.status.replace('_', ' ')}, variation "
                     f"{item.variability.status.replace('_', ' ')}, {ready}.")
    lines += [f"Question {item.id} ({item.kind}): {item.text} — {STATUS[item.status]}." for item in state.questions]
    for item in state.hypotheses:
        lines.append(f"Hypothesis {item.id}: {item.mechanism} — prediction: {STATUS[item.on_prediction.status]}; "
                     f"mechanism: {STATUS[item.on_mechanism.status]}.")
    if state.runs:
        shown = state.runs[-MAX_RUNS_SHOWN:]
        lines.append("Results" + (f" (the last {len(shown)} of {len(state.runs)})" if len(shown) < len(state.runs) else "")
                     + ":")
        lines += [f"  - {run_line(run)}" for run in shown]
    if state.claims:
        lines.append("Statements on the evidence:")
        lines += [f"  - {item.id}: {claim_text(item, state)}" for item in state.claims]
    lines += [f"Intervention {item.id}: {item.mechanism} — {item.status.replace('_', ' ')}." for item in state.interventions]
    lines += [f"Control plan {item.id}: {item.status.replace('_', ' ')}, {len(item.items)} indicators."
              for item in state.control_plans]
    requests = [item for item in state.requests if item.status in ("open", "partially_answered")]
    lines += [f"Waiting for your answer ({item.id}): {item.reason}" for item in requests]
    lines += [f"Proposal waiting for its button: {_name(item['name'])}." for item in pending]
    return lines


def phase_objectives(state: ProjectState) -> dict[str, Any]:
    """What the state already establishes for the objectives of each phase: facts read by Python for the model, which
    recognises the phase; they do not decide it."""
    return {
        "define": {"problem_as_effect": state.problem is not None, "measure_defined": bool(state.ctqs),
                   "requirement_declared": bool(state.requirements)},
        "measure": {"baselines": [{"id": item.id, "status": item.status, "variation": item.variability.status,
                                   "ready_for_analyze": baseline_ready(item)} for item in state.baselines]},
        "analyze": {"hypotheses": len(state.hypotheses),
                    "with_an_outcome": sum(item.on_prediction.status != "not_assessed" for item in state.hypotheses)},
        "improve": {"interventions": len(state.interventions),
                    "verified": sum(item.status == "verified_in_scope" for item in state.interventions)},
        "control": {"control_plans": len(state.control_plans),
                    "operational": sum(item.status == "reported_operational" for item in state.control_plans)},
    }


def define_facts(state: ProjectState) -> dict:
    scope = declared(state, "problem", "scope")
    direction = improvement_direction(state)
    effect = declared(state, "problem", "effect")
    measure = primary_ctq(state)
    target = quantitative_target(state)
    problem = state.problem
    return {
        "observed_effect": (problem.effect if problem and problem.provenance.origin == "user_statement"
                            else effect.value if effect else None),
        "affected_population": scope.value if scope else None,
        "primary_measure": {"id": measure.id, "title": measure.title, "unit": measure.unit} if measure else None,
        "improvement_direction": direction.provenance.quote or direction.value if direction else None,
        "quantitative_target": ({"id": target.id, "revision": target.revision, "value": target.target,
                                 "basis": target.basis, "unit": target.unit or measure.unit,
                                 "meaning": target.provenance.quote} if target else None),
        "target_status": "agreed" if target else "agree_after_baseline" if direction else "open",
        "specifications": [item.id for item in current_requirements(state) if item.kind == "specification"],
    }


def define_fact_lines(state: ProjectState) -> list[str]:
    facts = define_facts(state)
    lines = [f'{label}: “{facts[key]}”.' for key, label in (("observed_effect", "Observed effect"),
             ("affected_population", "Affected population"), ("improvement_direction", "Improvement direction"))
             if facts[key]]
    if measure := facts["primary_measure"]:
        lines.append(f'Primary measure: “{measure["title"]}”.')
    target = facts["quantitative_target"]
    lines.append(f'Quantitative target: “{target["meaning"]}”.' if target else "Quantitative target still open.")
    for item in current_requirements(state):
        if item.id in facts["specifications"]:
            lines.append(f'Specification: “{item.provenance.quote}”.')
    lines.extend(f'Hypothesis: “{item.mechanism}”.' for item in state.hypotheses)
    return lines


def project_view(state: ProjectState, guided: bool = False) -> dict[str, Any]:
    """The project for the model: ids to refer to, statuses and provenance; the claims in Python's sentences. With the
    guided path the stage comes from the guide: only a phase the user declared is shown here, with the declarations,
    the sources and the structured plans of verification."""
    view: dict[str, Any] = {"revision": state.revision}
    if guided:
        if state.phase is not None and state.phase.provenance.origin == "user_statement":
            view["phase_declared_by_user"] = state.phase.phase
    elif state.phase is not None:
        view["phase"] = {"phase": state.phase.phase, "provenance": state.phase.provenance.origin,
                         "reason_id": state.phase.reason_id}
    if state.problem is not None:
        view["problem"] = {"effect": state.problem.effect, "provenance": state.problem.provenance.origin}
    if state.ctqs:
        view["ctqs"] = [{"id": item.id, "title": item.title, "column": item.column, "unit": item.unit,
                         "definition": item.definition} for item in state.ctqs]
    if state.requirements:
        hidden = {"provenance"} if guided else {"provenance", "basis", "population_ref", "definition_revision"}
        view["requirements"] = [item.model_dump(exclude=hidden) for item in current_requirements(state)]
    if state.baselines:
        view["baselines"] = [{"id": item.id, "ctq_ref": item.ctq_ref, "status": item.status,
                              "variation": item.variability.status, "runs": list(item.run_refs),
                              "process_changes": len(item.process_changes)} for item in state.baselines]
    if state.structure_facts:
        view["structure_confirmed_by_user"] = [{"id": item.id, "kind": item.kind, "value": item.value,
                                                "columns": list(item.columns)} for item in state.structure_facts]
    if state.count_inputs:
        latest = {item.id: item for item in state.count_inputs}
        view["count_inputs"] = [item.model_dump(exclude={"provenance": True, "groups": {"__all__": {"said_in"}}})
                                for item in latest.values()]
    if state.external_results:
        view["external_results"] = [item.model_dump(exclude={"provenance"}) for item in state.external_results]
    if state.questions:
        view["questions"] = [{"id": item.id, "kind": item.kind, "text": item.text, "status": item.status,
                              "disposition": item.disposition, "parent": item.parent_ref} for item in state.questions]
    if state.hypotheses:
        view["hypotheses"] = [{"id": item.id, "mechanism": item.mechanism, "prediction": item.prediction,
                               "on_prediction": item.on_prediction.status, "on_mechanism": item.on_mechanism.status}
                              for item in state.hypotheses]
    if state.verification_plans:
        view["verification_plans"] = [{"id": item.id, "design": item.design, "status": item.status,
                                       "hypothesis": item.hypothesis_ref,
                                       **({"comparison": {"capabilities": list(item.capabilities),
                                                          "response": item.response, "factors": list(item.factors),
                                                          "groups": list(item.groups), "direction": item.direction,
                                                          "source": item.source_ref}}
                                          if guided and item.capabilities else {})}
                                      for item in state.verification_plans]
    if state.runs:
        view["runs"] = [{"id": run.id, "capability_id": run.capability_id, "arguments": _arguments(run),
                         "status": run.status, "source": run.source, "conclusions_allowed": list(run.conclusion_ceiling),
                         "limits": list(run.limits), "uses": [use.question_ref + ":" + use.state for use in state.uses
                                                             if use.run_ref == run.id]}
                        for run in state.runs[-MAX_RUNS_SHOWN:]]
    if state.claims:
        view["claims"] = [{"id": item.id, "type": item.claim_type, "assertion": item.assertion,
                           "question": item.question_ref, "status": item.status, "text": claim_text(item, state)}
                          for item in state.claims]
    if state.interventions:
        view["interventions"] = [{"id": item.id, "mechanism": item.mechanism, "status": item.status}
                                 for item in state.interventions]
    if state.experiment_plans:
        view["experiment_plans"] = [{"id": item.id, "factors": [factor.name for factor in item.factors],
                                     "runs": item.n_runs} for item in state.experiment_plans]
    if state.experiment_executions:
        view["experiment_executions"] = [{"id": item.id, "response": item.response_col,
                                          "factors": list(item.factor_cols)} for item in state.experiment_executions]
    if state.control_plans:
        view["control_plans"] = [{"id": item.id, "status": item.status, "items": len(item.items)}
                                 for item in state.control_plans]
    requests = [item for item in state.requests if item.status in ("open", "partially_answered")]
    if requests:
        view["open_requests"] = [{"id": item.id, "kind": item.kind, "reason": item.reason, "fields": list(item.fields),
                                  "blocks_actions": list(item.blocks_actions)} for item in requests]
    if guided:
        view["define_facts"] = define_facts(state)
        if transition := state.guide.transition:
            view["path"] = {"transition": transition.model_dump(), "open_requirement": state.guide.open_requirement,
                            "open_question": state.guide.open_question}
        declarations = [item for item in state.declarations if not item.superseded and item.kind != "wait"]
        if declarations:
            view["declarations"] = [{"id": item.id, "kind": item.kind, "subject": item.subject, "value": item.value,
                                     "provenance": item.provenance.origin, "version": item.version,
                                     **({"ctq_ref": item.ctq_ref} if item.ctq_ref else {})} for item in declarations]
        if state.sources:
            view["sources"] = [{"id": item.id, "ref": item.ref, "role": item.role,
                                **({"design": item.design_ref} if item.design_ref else {})} for item in state.sources]
        primary = {key: value for key, value in (("question", state.guide.primary_question_ref),
                                                 ("ctq", state.guide.primary_ctq_ref)) if value is not None}
        if primary:
            view["primary"] = primary
    return view
