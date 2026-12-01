"""Selective review: what a change really touches, and what can be reused.

A change reaches only the records that depend on its semantic component: a new USL sends the capability to review and
leaves the mean of the same values alone; a corrected title touches nothing. The technical outcome of a run never
changes. This module only computes: `commit.py` writes.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from src.agent.dmaic_flow.state import AnalysisRun, Dependency, ProjectState, Record


ChangeKind = Literal["presentation", "definition", "specification", "classification", "values", "measurement",
                     "configuration", "structure", "weights", "counts", "protocol", "unclassified"]

CHANGE_IMPACT: dict[str, frozenset[str]] = {
    "presentation": frozenset(),
    "definition": frozenset({"definition"}),
    "specification": frozenset({"specification"}),
    "classification": frozenset({"classification"}),
    "values": frozenset({"values"}),
    "measurement": frozenset({"measurement"}),
    "configuration": frozenset({"configuration"}),
    "structure": frozenset({"pairing", "order", "subgroups", "exposure", "grouping"}),
    "weights": frozenset({"weights"}),
    "counts": frozenset({"counts"}),
    "protocol": frozenset({"protocol"}),
}


class Change(Record):
    kind: ChangeKind
    ref: str | None = None  # None: every dependency on that component


class ReviewPlan(Record):
    uses: tuple[tuple[str, str], ...] = ()
    claims: tuple[str, ...] = ()
    hypotheses: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()
    interventions: tuple[str, ...] = ()
    baselines: tuple[str, ...] = ()
    control_plans: tuple[str, ...] = ()


def _touched(dependency: Dependency, change: Change) -> bool:
    if change.kind == "unclassified":  # effect unknown: everything stays to review, nothing is recalculated
        return True
    return dependency.component in CHANGE_IMPACT[change.kind] and change.ref in (None, dependency.ref)


def review_plan(state: ProjectState, change: Change, runs: set[str] | None = None) -> ReviewPlan:
    """`runs`: the results to review are given (those the user's answers of now no longer admit, judged by `commit`);
    what rests on them follows as for any change."""
    given = runs is not None
    if not given:
        runs = {run.id for run in state.runs if any(_touched(item, change) for item in run.depends_on)}
    claims = {claim.id for claim in state.claims
              if claim.status == "active" and (runs & set(claim.run_refs) or not given and any(
                  _touched(item, change) for item in claim.depends_on))}
    baselines = [item.id for item in state.baselines if runs & set(item.run_refs)
                 or item.variability.run_ref in runs]
    plans = [plan.id for plan in state.control_plans
             if plan.limits_run_ref in runs or (change.kind == "specification" and plan.specification_ref is not None
                                                and change.ref in (None, plan.specification_ref))]
    return ReviewPlan(
        uses=tuple((use.run_ref, use.question_ref) for use in state.uses
                   if use.run_ref in runs and use.state == "current"),
        claims=tuple(sorted(claims)),
        hypotheses=tuple(item.id for item in state.hypotheses
                         if claims & {*item.on_prediction.claim_refs, *item.on_mechanism.claim_refs}),
        questions=tuple(item.id for item in state.questions
                        if item.status == "resolved_in_scope" and claims & set(item.evidence_refs)),
        interventions=tuple(item.id for item in state.interventions
                            if item.status == "verified_in_scope" and claims & set(item.claim_refs)),
        baselines=tuple(baselines),
        control_plans=tuple(plans),
    )


def reuse_key(capability_id: str, input_revision: str | None, arguments: dict[str, Any],
              scope_columns: tuple[str, ...] | list[str] = ()) -> str:
    """Capability, immutable input and effective parameters: the same key is the same calculation."""
    text = json.dumps([capability_id, input_revision, arguments, list(scope_columns)], sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# The user's answers a result rests on, besides its input and parameters (which are in the key): the structure of the
# data, the definition of the measure, the specification, the declared counts.
ANSWERS = frozenset({"order", "pairing", "subgroups", "exposure", "definition", "specification", "counts"})


def _answers(dependencies: tuple[Dependency, ...]) -> set[Dependency]:
    return {item for item in dependencies if item.component in ANSWERS}


def reusable_run(state: ProjectState, key: str, depends_on: tuple[Dependency, ...]) -> AnalysisRun | None:
    """A succeeded run of the same calculation: the same key and the same answers of the user it would rest on if it
    were computed now (`depends_on`, from the admission). With other answers it is computed again, and the new result
    carries the answers of now (user decision of 26 November). Its use for a question is judged apart: see
    `ResultUse`."""
    return next((run for run in reversed(state.runs) if run.reuse_key == key and run.status == "succeeded"
                 and _answers(run.depends_on) == _answers(depends_on)), None)
