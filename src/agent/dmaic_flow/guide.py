"""Where a guided DMAIC project stands: pure functions, no model call, no writing (GUIDED_DMAIC_PLAN, step 2).

`position` reads the project state, the sources loaded now and the tables of the session, and gives the stage D1-A3,
its phase, every condition with one of five statuses, its reason and its sources, what may be done and the next step.
The conditions of the question of Analyze add up for a compound question. The exits of Analyze, the returns to Define
and Measure, the FMEA and DOE branches and the signatures of refusals and reviews are computed here as well;
`guide_events.py` proposes to `commit` the links a result allows. The project graph uses the same gates at each transition.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

import pandas as pd

from src.agent import summary_table
from src.agent.dmaic_flow.commit import _stale_dependency
from src.agent.dmaic_flow.manifest import MANIFEST
from src.agent.dmaic_flow.state import (
    CTQ,
    AnalysisRun,
    Baseline,
    Declaration,
    Hypothesis,
    Phase,
    ProjectState,
    Question,
    Record,
    TargetOutcome,
    Stage,
    VerificationPlan,
    current_requirements,
    declared,
    primary_ctq,
    improvement_direction,
    quantitative_target,
    find,
    memory_key,
)
from src.agent.structured_inputs import LIMITS
from src.agent.validation import dataset_fingerprint


STAGES: tuple[Stage, ...] = ("D1", "D2", "M1", "M2", "M3", "A1", "A2", "A3")
STAGE_NAMES = {"D1": "define_problem", "D2": "define_measure", "M1": "measure_definition", "M2": "measure_data",
               "M3": "measure_baseline", "A1": "analyze_explore", "A2": "analyze_hypotheses", "A3": "analyze_verify"}
STAGE_PHASE: dict[str, Phase] = {"D1": "define", "D2": "define", "M1": "measure", "M2": "measure", "M3": "measure",
                                 "A1": "analyze", "A2": "analyze", "A3": "analyze"}
Status = Literal["satisfied", "open", "limit_admitted", "not_applicable", "essential_obstacle"]
PASSING = frozenset({"satisfied", "limit_admitted", "not_applicable"})
Outcome = Literal["complete", "causal_question_open", "hypotheses_exhausted"]
Variation = Literal["verified_by_chart", "hint_from_shape", "not_assessed"]
ShapeHint = Literal["compatible_with_normal", "asymmetric", "two_peaks", "not_normal"]
Veto = Literal["wait", "explain_only", "consultation"]

# Subjects of the declarations and of the memory the guide reads: fixed names, the user's words stay in the quote.
SCOPE, OBJECTIVE, RELIABILITY, EXPLORATION = "scope", "objective", "reliability", "exploration"
FMEA, DOE, NEW_LEADS = "fmea", "doe", "new_leads"
DOE_DATA, DOE_CANDIDATES = "doe_data", "doe_candidate_columns"
CHOSEN, DECLINED = "chosen", "declined"
INADEQUATE = "inadequate"
DOE_TABLE_KIND = "doe"  # the kind a table of experiment responses will have in the store (steps 3-4)
SKEWED = 0.5  # absolute skewness from which a rejected normality reads as an asymmetric distribution

# What the shape of the distribution permits without a time order (user decision 1 of 18 November): a hint, never a
# verification of stability. Fixed English texts, as every text of the application.
SHAPE_LIMITS: dict[str, str] = {
    "compatible_with_normal": ("The distribution is compatible with a normal one: only common causes are plausible, "
                               "not shown. Without a time order the variation is not verified."),
    "asymmetric": ("The distribution is asymmetric: many measures are skewed by nature, so this alone does not point "
                   "to special causes. Without a time order the variation is not verified."),
    "two_peaks": ("The distribution has two peaks: a lead to stratify, since two conditions may be mixed. Without a "
                  "time order the variation is not verified."),
    "not_normal": ("The distribution is not normal: this alone does not point to special causes. Without a time "
                   "order the variation is not verified."),
}

# Analyses the guide expects at each stage (03 §6); a specific request outside them follows the normal admission.
STAGE_ROLES: dict[str, tuple[str, ...]] = {
    "D1": (), "D2": (), "M1": (), "M2": (),
    "M3": ("descriptive", "chart", "normality", "signal", "capability"),
    "A1": ("descriptive", "chart", "association"),
    "A2": (),
    "A3": ("test", "proportion", "anova", "association", "regression"),
}
NEXT_STEP = {
    "D1.effect": "ask_effect", "D1.scope": "ask_scope", "D2.ctq": "ask_ctq", "D2.objective": "ask_objective",
    "M1.definition": "define_measure", "M1.unit": "define_measure", "M1.reliability": "correct_measurement", "M2.source": "identify_source",
    "M2.column": "identify_column", "M3.baseline": "measure_baseline", "M3.question": "select_question",
    "M3.target": "agree_target",
    "M3.question_conditions": "complete_question_conditions", "M3.variation": "assess_variation",
    "A1.exploration": "explore", "A2.hypothesis": "formulate_hypothesis", "A2.plan": "plan_verification",
    "A2.new_leads": "invite_new_leads", "A3.verification": "verify",
}
EXIT_STEP = {"complete": "review_complete", "causal_question_open": "review_causal_open",
             "hypotheses_exhausted": "review_exhausted"}
DOE_WAITING = frozenset({"needs_data", "candidates_confirmed", "table_to_link", "data_changed"})


class TableInfo(Record):
    """A table of the session as the guide sees it: identity, revision and names, never a value."""

    ref: str
    kind: str
    revision: str
    columns: tuple[str, ...] = ()
    origins: dict[str, str] = {}  # column of a summary table -> the dataset column it comes from
    source_revision: str | None = None  # the dataset a summary table was made from
    levels: dict[str, int] = {}  # distinct values per column, when known


class Snapshot(Record):
    """What the session holds now, read by the caller: the dataset loaded, the tables and the control of the turn."""

    dataset_revision: str | None = None
    columns: tuple[str, ...] = ()
    levels: dict[str, int] = {}
    tables: tuple[TableInfo, ...] = ()
    page_fmea: TableInfo | None = None  # the table filled in on the FMEA page: a copy until it is linked
    veto: Veto | None = None  # this turn asks to wait, to explain only or only to consult


class Condition(Record):
    id: str
    stage: Stage
    status: Status
    reason: str
    sources: tuple[str, ...] = ()
    essential: bool = True


class Branch(Record):
    name: Literal["fmea", "doe"]
    status: str
    refs: tuple[str, ...] = ()


class Return(Record):
    to: Stage
    phase: Phase
    reason: Literal["need_changed", "measure_changed", "new_hypothesis"]
    condition: str


class Position(Record):
    stage: Stage | None  # None once an exit of Analyze is reached
    stage_name: str | None
    phase: Phase
    declared_phase: Phase | None = None  # what the user said, shown apart: the stage comes from the conditions
    conditions: tuple[Condition, ...] = ()
    focus: str | None = None
    question_ref: str | None = None
    question_conditions: tuple[Condition, ...] = ()
    variation: Variation = "not_assessed"
    shape: ShapeHint | None = None
    limits: tuple[str, ...] = ()
    outcome: Outcome | None = None
    paused: bool = False
    stopped: bool = False
    actions: tuple[str, ...] = ()
    analysis_roles: tuple[str, ...] = ()
    next_step: str
    branches: tuple[Branch, ...] = ()
    revisions: tuple[str, ...] = ()


# ------------------------------------------------------------------------------------------------ reading the session
def snapshot(data: pd.DataFrame | None, dataset_name: str = "dataset", tables: Any = None,
             page_fmea: Any = None, veto: Veto | None = None) -> Snapshot:
    """Read the session without changing it: fingerprint, column names and distinct counts of the dataset, tables."""
    entries = [entry for kind in LIMITS for entry in tables.of_kind(kind)] if tables is not None else []
    return Snapshot(
        dataset_revision=dataset_fingerprint(data, dataset_name) if data is not None else None,
        columns=tuple(str(item) for item in data.columns) if data is not None else (),
        levels={str(name): int(data[name].nunique(dropna=True)) for name in data.columns} if data is not None else {},
        tables=tuple(table_info(entry) for entry in entries),
        page_fmea=table_info(page_fmea) if page_fmea is not None else None, veto=veto)


def table_info(entry: Any) -> TableInfo:
    meta = entry.meta or {}
    spec = meta.get("spec") or {}
    levels = spec.get("levels")
    origins: dict[str, str] = {}
    for item in spec.get("values", []):
        if item.get("column"):
            name = summary_table.value_name(item)
            for column in ([name] if not levels else [f"{name}_{value}" for value in levels["values"]]):
                origins[column] = str(item["column"])
    return TableInfo(ref=entry.ref, kind=entry.kind, revision=entry.revision,
                     columns=tuple(str(item) for item in entry.frame.columns), origins=origins,
                     source_revision=meta.get("source_revision"),
                     levels={str(name): int(entry.frame[name].nunique(dropna=True)) for name in entry.frame.columns})


def table(snap: Snapshot, ref: str | None) -> TableInfo | None:
    return next((item for item in snap.tables if item.ref == ref), None)


def data_revisions(snap: Snapshot) -> tuple[str, ...]:
    """The revisions of what the user loaded: a memory keyed on them lapses when new data arrive."""
    return tuple(sorted([f"dataset:{snap.dataset_revision}",
                         *(f"{item.ref}:{item.revision}" for item in snap.tables if item.kind != "summary")]))


# ------------------------------------------------------------------------------------------------ records of the state
def asked(state: ProjectState, requirement: str, subject: str, revisions: tuple[str, ...] | list[str] = ()):
    return next((item for item in state.asked if item.key == memory_key(requirement, subject, revisions)), None)


def primary_question(state: ProjectState) -> Question | None:
    if state.guide.primary_question_ref is not None:
        question = find(state.questions, state.guide.primary_question_ref)
        return question if (question and question.kind == "analytical" and question.question_types
                            and question.status != "cancelled") else None
    return next((item for item in state.questions if item.kind == "analytical" and item.question_types
                 and item.status != "cancelled"), None)


def current_run(state: ProjectState, run: AnalysisRun | None) -> bool:
    """A succeeded run whose inputs did not change, with the same check the commit applies to a current use."""
    return (run is not None and run.status == "succeeded" and run.native is not None
            and not any(_stale_dependency(state, item) for item in run.depends_on))


def active_claims(state: ProjectState, refs: tuple[str, ...]) -> bool:
    claims = [find(state.claims, ref) for ref in refs]
    return bool(claims) and all(item is not None and item.status == "active" for item in claims)


def supported(state: ProjectState, outcome: TargetOutcome) -> bool:
    return outcome.status == "supported_in_scope" and active_claims(state, outcome.claim_refs)


def baseline_of(state: ProjectState, ctq: CTQ | None) -> Baseline | None:
    if ctq is None:
        return None
    return next((item for item in reversed(state.baselines) if item.ctq_ref == ctq.id), None)


def order(state: ProjectState) -> Literal["attested", "denied", "unknown"]:
    """The user's latest word on the time order of the data loaded now."""
    fact = next((item for item in reversed(state.structure_facts) if item.kind == "time_order"
                 and item.dataset_revision == state.dataset_revision), None)
    return "unknown" if fact is None else "attested" if fact.value else "denied"


# ------------------------------------------------------------------------------------------------ the shape of a baseline
def shape_hint(run: AnalysisRun) -> ShapeHint | None:
    """What a normality test says of the shape, and a histogram of its peaks only: a hint, never a verification."""
    if run.native is None or run.capability_id not in ("normality_shapiro", "normality_anderson", "histogram_chart"):
        return None
    metrics, tables = run.native.metrics, run.native.tables
    if (metrics.get("n_peaks") or 0) >= 2:
        return "two_peaks"
    if MANIFEST[run.capability_id].role != "normality":
        return None
    if run.capability_id == "normality_shapiro":
        if metrics.get("p_value") is None or metrics.get("alpha") is None:
            return None
        rejected = metrics["p_value"] < metrics["alpha"]
    else:
        at_five = [row for row in tables.get("anderson_levels", []) if row.get("significance_level_pct") == 5.0]
        rejected = bool(at_five[0]["reject_normality"]) if at_five else bool(metrics.get("levels_rejected"))
    if not rejected:
        return "compatible_with_normal"
    skew = next((row.get("value") for row in tables.get("shape_measures", []) if row.get("measure") == "skewness"), None)
    return "asymmetric" if skew is not None and abs(skew) >= SKEWED else "not_normal"


def variation(state: ProjectState, baseline: Baseline | None) -> tuple[Variation, ShapeHint | None]:
    """Three states (user decision 1 of 18 November): verified by a control chart, a hint from the shape of the
    distribution, or not assessed. A chart adopted only as a description verifies nothing."""
    if baseline is None:
        return "not_assessed", None
    chart = find(state.runs, baseline.variability.run_ref)
    if (baseline.variability.status in ("no_signal_in_rules", "signal_in_rules") and current_run(state, chart)
            and "statistical_signal" in chart.conclusion_ceiling):
        return "verified_by_chart", None
    hints = [shape_hint(run) for run in (find(state.runs, ref) for ref in baseline.run_refs) if current_run(state, run)]
    hints = [item for item in hints if item is not None]
    if not hints:
        return "not_assessed", None
    return "hint_from_shape", ("two_peaks" if "two_peaks" in hints else hints[-1])


# ------------------------------------------------------------------------------------------------ the question of Analyze
def question_conditions(state: ProjectState, question: Question | None, snap: Snapshot) -> tuple[Condition, ...]:
    """The conditions of the question of Analyze by its types, summed for a compound question (02, Measure)."""
    if question is None:
        return ()
    ctq = find(state.ctqs, question.ctq_ref) if question.ctq_ref else primary_ctq(state)
    found: list[Condition] = []
    scope = declared(state, "problem", SCOPE)
    if scope and scope.version > 1 and question.population_ref != scope.id:
        found.append(_cond("scope_revision", "open", "question_population_to_reconcile", (scope.id, question.id)))
    if ctq and ctq.column and question.response != ctq.column:
        found.append(_cond("response", "open", "response_to_reconcile", (ctq.id, question.id)))
    for kind in question.question_types:
        found += _TYPE_CONDITIONS[kind](state, question, ctq, snap)
    return tuple({item.id: item for item in found}.values())


def _cond(name: str, status: Status, reason: str, sources: tuple[str, ...] = (), essential: bool = True) -> Condition:
    return Condition(id=f"Q.{name}", stage="M3", status=status, reason=reason, sources=sources, essential=essential)


def _has_source(state: ProjectState, ctq: CTQ | None, snap: Snapshot) -> bool:
    if ctq is not None and ctq.column is not None:
        return snap.dataset_revision is not None and ctq.column in snap.columns
    return bool(state.count_inputs) or snap.dataset_revision is not None


def _description(state, question, ctq, snap) -> list[Condition]:
    measured = ctq is not None and (ctq.column in snap.columns or ctq.definition is not None)
    unit = (ctq.unit if ctq is not None else None) or question.unit_or_event
    scope = question.population or declared(state, "problem", SCOPE)
    source = _has_source(state, ctq, snap)
    return [_cond("measure", "satisfied" if measured else "open", "measure_identified" if measured else "measure_missing",
                  (ctq.id,) if ctq is not None else ()),
            _cond("unit", "satisfied" if unit else "limit_admitted", "unit_known" if unit else "unit_not_stated",
                  essential=False),
            _cond("source", "satisfied" if source else "open", "source_identified" if source else "source_missing"),
            _cond("population", "satisfied" if scope else "limit_admitted",
                  "population_stated" if scope else "scope_limited_to_the_sample", essential=False)]


def _time(state, question, ctq, snap) -> list[Condition]:
    found = order(state)
    status = {"attested": "satisfied", "denied": "essential_obstacle", "unknown": "open"}[found]
    source = next((f.id for f in reversed(state.structure_facts) if f.kind == "time_order"
                   and f.dataset_revision == state.dataset_revision), None)
    return [_cond("order", status, f"order_{found}", (source,) if source else ())]


def _groups(state, question, ctq, snap) -> list[Condition]:
    fact = next((item for item in reversed(state.structure_facts) if item.kind == "pairing"
                 and item.dataset_revision == state.dataset_revision
                 and (item.question_ref == question.id or (ctq is not None and ctq.column in item.columns))), None)
    if fact is None:
        return [_cond("groups", "limit_admitted", "structure_not_confirmed_description_only", essential=False)]
    return [_cond("groups", "satisfied", "paired_confirmed" if fact.value else "independent_confirmed", (fact.id,))]


def _frequency(state, question, ctq, snap) -> list[Condition]:
    counts = state.count_inputs[-1] if state.count_inputs else None
    event = question.unit_or_event or (counts.event if counts is not None else None)
    found = [_cond("event", "satisfied" if event else "open", "event_stated" if event else "event_missing")]
    if counts is not None and counts.event_kind == "defect":
        exposure = any(item.kind == "constant_exposure" and item.value for item in state.structure_facts)
        found.append(_cond("denominator", "satisfied" if exposure else "limit_admitted",
                           "exposure_confirmed" if exposure else "volume_only_a_rate_needs_exposure", (counts.id,),
                           essential=False))
    elif counts is not None:
        found.append(_cond("denominator", "satisfied", "totals_declared", (counts.id,)))
    elif ctq is not None and ctq.column in snap.columns:
        found.append(_cond("denominator", "satisfied", "one_row_per_unit"))
    else:
        found.append(_cond("denominator", "open", "denominator_missing"))
    return found


def _reference(state, question, ctq, snap) -> list[Condition]:
    if ctq is None:
        return [_cond("reference", "open", "ctq_missing")]
    values = [item for item in current_requirements(state)
              if item.ctq_ref == ctq.id or (ctq.column is not None and item.column == ctq.column)]
    if values:
        item = values[-1]
        if item.unit and ctq.unit and item.unit != ctq.unit:
            return [_cond("reference", "essential_obstacle", "reference_in_another_unit", (item.id,))]
        return [_cond("reference", "satisfied", f"{item.kind}_declared", (item.id,))]
    goal = improvement_direction(state)
    if goal is not None:
        return [_cond("reference", "limit_admitted", "directional_objective_describes_only", (goal.id,),
                      essential=False)]
    return [_cond("reference", "open", "reference_missing")]


_TYPE_CONDITIONS = {"description": _description, "time": _time, "groups": _groups, "frequency": _frequency,
                    "reference": _reference}


# ------------------------------------------------------------------------------------------------ Define and Measure
def _define(state: ProjectState) -> list[Condition]:
    effect = ((state.problem is not None and state.problem.provenance.origin == "user_statement")
              or declared(state, "problem", "effect") is not None)
    scope = declared(state, "problem", SCOPE)
    question = primary_question(state)
    with_population = question if question and question.population and question.provenance.origin == "user_statement" else None
    found = [Condition(id="D1.effect", stage="D1", status="satisfied" if effect else "open",
                       reason="effect_stated" if effect else "effect_missing",
                       sources=((state.problem.provenance.message_id or "problem",) if state.problem else
                                (declared(state, "problem", "effect").id,) if effect else ())),
             Condition(id="D1.scope", stage="D1", status="satisfied" if scope or with_population else "open",
                       reason="scope_stated" if scope or with_population else "scope_missing",
                       sources=tuple(item.id for item in (scope, with_population) if item is not None))]
    ctq, question = primary_ctq(state), primary_question(state)
    if ctq is None:
        found.append(Condition(id="D2.ctq", stage="D2", status="open", reason="ctq_missing"))
    elif question is not None and question.ctq_ref is not None and question.ctq_ref != ctq.id:
        found.append(Condition(id="D2.ctq", stage="D2", status="open", reason="ctq_changed_question_to_relink",
                               sources=(ctq.id, question.id)))
    else:
        found.append(Condition(id="D2.ctq", stage="D2", status="satisfied", reason="ctq_linked", sources=(ctq.id,)))
    target = quantitative_target(state)
    goal = improvement_direction(state)
    if target or goal is not None:
        found.append(Condition(id="D2.objective", stage="D2", status="satisfied", reason="objective_stated",
                               sources=tuple(item.id for item in (target, goal) if item)))
    elif declared(state, "unavailability", "D2.objective") is not None:
        found.append(Condition(id="D2.objective", stage="D2", status="essential_obstacle",
                               reason="objective_unavailable"))
    else:
        found.append(Condition(id="D2.objective", stage="D2", status="open", reason="objective_missing"))
    return found


def usable_baseline(state, snap):
    """Only the runs that still pass the original role, source and revision checks."""
    ctq = primary_ctq(state)
    baseline = baseline_of(state, ctq)
    if baseline and baseline.run_refs:
        from src.agent.dmaic_flow.guide_events import link_baseline
        valid = tuple(ref for ref in baseline.run_refs if link_baseline(state, ref, snap).accepted)
        variability = baseline.variability
        if variability.run_ref not in valid:
            variability = variability.model_copy(update={"run_ref": None})
        baseline = baseline.model_copy(update={"run_refs": valid, "variability": variability})
    return baseline


def _measure(state: ProjectState, snap: Snapshot, question: Question | None,
             asked_conditions: tuple[Condition, ...], baseline: Baseline | None) -> list[Condition]:
    ctq = primary_ctq(state)
    defined = ctq is not None and (ctq.column is not None or ctq.definition is not None)
    found = [Condition(id="M1.definition", stage="M1", status="satisfied" if defined else "open",
                       reason="definition_identified" if defined else "definition_missing",
                       sources=(f"{ctq.id}@{ctq.definition_revision}",) if defined else ())]
    target = quantitative_target(state)
    units = [item.id for item in (ctq, state.count_inputs[-1] if state.count_inputs else None)
             if item and item.unit]
    if question and question.unit_or_event:
        units.append(question.id)
    if target and target.basis != "relative_change" and target.unit:
        units.append(target.id)
    found.append(Condition(id="M1.unit", stage="M1", status="satisfied" if units else "open",
                           reason="unit_identified" if units else "measurement_unit_missing", sources=tuple(units)))
    reliability = declared(state, "measure", RELIABILITY)
    if reliability is not None and reliability.value == INADEQUATE:
        found.append(Condition(id="M1.reliability", stage="M1", status="essential_obstacle",
                               reason="measure_declared_inadequate", sources=(reliability.id,)))
    elif reliability is not None or state.external_results:
        found.append(Condition(id="M1.reliability", stage="M1", status="satisfied", reason="reliability_recorded",
                               sources=(reliability.id,) if reliability else (state.external_results[-1].id,)))
    else:
        found.append(Condition(id="M1.reliability", stage="M1", status="limit_admitted",
                               reason="reliability_not_verified", essential=False))
    found += _measure_data(state, snap, ctq)
    found.append(_baseline_condition(state, baseline))
    found.append(Condition(id="M3.target", stage="M3", status="satisfied" if target else "open",
                           reason="target_agreed" if target else "quantitative_target_missing",
                           sources=(f"{target.id}@{target.revision}",) if target else ()))
    found.append(Condition(id="M3.question", stage="M3", status="satisfied" if question is not None else "open",
                           reason="question_identified" if question is not None else "question_missing",
                           sources=(question.id, f"{question.id}@{question.version}") if question is not None else ()))
    worst = _worst(asked_conditions)
    found.append(Condition(id="M3.question_conditions", stage="M3", status=worst, reason=f"question_conditions_{worst}",
                           sources=tuple(item.id for item in asked_conditions if item.status != "satisfied")))
    found.append(_variation_condition(state, baseline))
    return found


def _measure_data(state: ProjectState, snap: Snapshot, ctq: CTQ | None) -> list[Condition]:
    if snap.dataset_revision is None:
        if state.count_inputs:
            return [Condition(id="M2.source", stage="M2", status="satisfied", reason="declared_counts",
                              sources=(state.count_inputs[-1].id,)),
                    Condition(id="M2.column", stage="M2", status="not_applicable", reason="counts_without_columns")]
        unavailable = declared(state, "unavailability", "M2.source") is not None
        return [Condition(id="M2.source", stage="M2", status="essential_obstacle" if unavailable else "open",
                          reason="source_unavailable" if unavailable else "source_missing"),
                Condition(id="M2.column", stage="M2", status="open", reason="no_dataset")]
    here = [item for item in state.sources if item.ref == "dataset" and item.revision == snap.dataset_revision]
    if snap.dataset_revision != state.dataset_revision:
        source = Condition(id="M2.source", stage="M2", status="open", reason="dataset_not_aligned")
    elif here and not any(item.role == "baseline" for item in here):
        # the file loaded in place of the analysis dataset holds the experiment (risk R5): Measure is redone on data
        source = Condition(id="M2.source", stage="M2", status="open", reason="experiment_file_replaced_the_dataset",
                           sources=tuple(item.id for item in here))
    elif not here and any(item.ref == "dataset" for item in state.sources):
        source = Condition(id="M2.source", stage="M2", status="open", reason="file_role_unknown")
    else:
        source = Condition(id="M2.source", stage="M2", status="satisfied",
                           reason="source_registered" if here else "dataset_aligned",
                           sources=(here[-1].id,) if here else (f"dataset:{snap.dataset_revision}",))
    if ctq is None:
        column = Condition(id="M2.column", stage="M2", status="open", reason="ctq_missing")
    elif ctq.column is None:
        column = Condition(id="M2.column", stage="M2", status="limit_admitted", reason="ctq_without_column",
                           essential=False)
    else:
        present = ctq.column in snap.columns
        column = Condition(id="M2.column", stage="M2", status="satisfied" if present else "open",
                           reason="ctq_column_present" if present else "ctq_column_missing", sources=(ctq.id,))
    return [source, column]


def _baseline_condition(state: ProjectState, baseline: Baseline | None) -> Condition:
    if baseline is None:
        return Condition(id="M3.baseline", stage="M3", status="open", reason="baseline_missing")
    if baseline.process_changes:
        return Condition(id="M3.baseline", stage="M3", status="open", reason="process_configuration_changed",
                         sources=(baseline.id,))
    runs = [ref for ref in baseline.run_refs if current_run(state, find(state.runs, ref))]
    if baseline.status == "needs_review" or (baseline.run_refs and not runs):
        return Condition(id="M3.baseline", stage="M3", status="open", reason="baseline_needs_review",
                         sources=(baseline.id,))
    if baseline.status != "measured" or not runs:
        return Condition(id="M3.baseline", stage="M3", status="open", reason="baseline_to_measure",
                         sources=(baseline.id,))
    return Condition(id="M3.baseline", stage="M3", status="satisfied", reason="baseline_measured",
                     sources=(baseline.id, *runs))


def _variation_condition(state: ProjectState, baseline: Baseline | None) -> Condition:
    """With a time order a control chart is needed; without one the shape of the distribution is a hint and the path
    goes on with that limit (user decision 1 of 18 November)."""
    found, _ = variation(state, baseline)
    known = order(state)
    sources = (baseline.id,) if baseline is not None else ()
    if found == "verified_by_chart":
        return Condition(id="M3.variation", stage="M3", status="satisfied", reason="verified_by_chart", sources=sources)
    if known == "attested":
        return Condition(id="M3.variation", stage="M3", status="open", reason="chart_needed_on_the_attested_order",
                         sources=sources)
    if found == "hint_from_shape":
        return Condition(id="M3.variation", stage="M3", status="limit_admitted",
                         reason=f"hint_from_shape_order_{known}", sources=sources, essential=False)
    return Condition(id="M3.variation", stage="M3", status="open", reason=f"shape_needed_order_{known}",
                     sources=sources)


def _worst(conditions: tuple[Condition, ...]) -> Status:
    statuses = {item.status for item in conditions}
    return next((item for item in ("essential_obstacle", "open", "limit_admitted") if item in statuses), "satisfied")


# ------------------------------------------------------------------------------------------------ Analyze
def _analyze(state: ProjectState, snap: Snapshot) -> list[Condition]:
    from src.agent.dmaic_flow.guide_events import measured, input_current

    question = primary_question(state)
    response = question.response if question else None
    in_baselines = {ref for item in state.baselines for ref in item.run_refs}
    observations = [run.id for use in state.uses if question and use.question_ref == question.id
                    and use.state == "current" and use.run_ref not in in_baselines
                    and current_run(state, run := find(state.runs, use.run_ref))
                    and input_current(state, run, snap) and response in measured(run, snap)
                    and MANIFEST[run.capability_id].role not in ("priority", "doe_design")]
    note = declared(state, "decision", EXPLORATION)
    if (note and question and note.question_ref == question.id and note.question_version == question.version
            and note.source_revision == state.dataset_revision):
        observations.append(note.id)
    found = [Condition(id="A1.exploration", stage="A1", status="satisfied" if observations else "open",
                       reason="exploration_documented" if observations else "exploration_missing",
                       sources=tuple(observations))]
    hypotheses = relevant_hypotheses(state)
    pending = [item for item in hypotheses if awaits_outcome(state, item)]
    planned = [(item, plan) for item in pending if (plan := plan_of(state, item)) is not None]
    choice = declared(state, "decision", FMEA)
    if choice and choice.value == CHOSEN and choice.provenance.origin == "user_statement":
        branch = fmea_branch(state, snap)
        if branch.status != "ranked":
            found.append(Condition(id="A2.priority", stage="A2", status="open", reason=branch.status,
                                   sources=(choice.id, *branch.refs)))
    if planned:
        checks = [_verification(state, snap, item, plan, only_plan=len(planned) == 1) for item, plan in planned]
        verification = next((c for c in checks if c.status != "essential_obstacle"), checks[0])
        found.append(Condition(id="A2.hypothesis", stage="A2", status="satisfied", reason="hypothesis_with_plan",
                               sources=verification.sources[:2]))
        found.append(verification)
    elif pending:
        found.append(Condition(id="A2.plan", stage="A2", status="open", reason="plan_missing",
                               sources=tuple(item.id for item in pending)))
    elif not hypotheses:
        found.append(Condition(id="A2.hypothesis", stage="A2", status="open", reason="hypothesis_missing"))
    elif not any(supported(state, item.on_prediction) for item in hypotheses) and not invited(state):
        found.append(Condition(id="A2.new_leads", stage="A2", status="open", reason="new_leads_to_propose"))
    return found


def relevant_hypotheses(state: ProjectState):
    question = primary_question(state)
    return tuple(h for h in state.hypotheses if question and h.question_ref == question.id)


def awaits_outcome(state: ProjectState, item: Hypothesis) -> bool:
    outcome = item.on_prediction
    if outcome.status in ("not_assessed", "needs_review") or not active_claims(state, outcome.claim_refs):
        return True
    return any(claim.question_ref != item.question_ref or claim.hypothesis_ref != item.id
               for ref in outcome.claim_refs if (claim := find(state.claims, ref)))


def plan_of(state: ProjectState, item: Hypothesis) -> VerificationPlan | None:
    question = primary_question(state)
    return next((p for p in reversed(state.verification_plans) if question and p.hypothesis_ref == item.id
                 and item.question_ref == question.id and p.question_ref in (None, question.id)
                 and p.question_version == question.version and p.status not in ("cancelled", "needs_review")
                 and p.response in (None, question.response)), None)


def _verification(state: ProjectState, snap: Snapshot, item: Hypothesis, plan: VerificationPlan, *, only_plan: bool) -> Condition:
    """The plan of the hypothesis still to run or to assess; with the DOE chosen and its data not yet linked, the
    verification waits for them (a pause, with what is needed to resume)."""
    choice = declared(state, "decision", DOE)
    branch = doe_branch(state, snap)
    experimental_plan = any(MANIFEST[c].role == "doe_analysis" for c in plan.capabilities)
    needs_data = branch.status in DOE_WAITING or (experimental_plan and branch.status == "data_declared_absent")
    if experimental_plan and branch.status == "data_linked":
        source = find(state.sources, branch.refs[0])
        execution = find(state.experiment_executions, source.design_ref)
        needs_data = plan.source_ref != source.ref or set(plan.factors) != set(execution.factor_cols)
    if choice is not None and choice.value == CHOSEN and needs_data and (experimental_plan or only_plan):
        return Condition(id="A3.verification", stage="A3", status="essential_obstacle", reason="doe_data_awaited",
                         sources=(item.id, plan.id, choice.id, *branch.refs))
    reason = "verification_to_assess" if plan.status in ("reported_executed", "evaluated") else "verification_to_run"
    return Condition(id="A3.verification", stage="A3", status="open", reason=reason, sources=(item.id, plan.id))


def invited(state: ProjectState) -> bool:
    """New leads were proposed once after the hypotheses ran out (02, A2)."""
    question = primary_question(state)
    return any(question and item.subject == question.id and item.requirement == NEW_LEADS
               and item.outcome in ("shown", "refused", "unavailable") for item in state.asked)


def causal_evidence(state: ProjectState, item: Hypothesis):
    """Active, scoped support for this mechanism from a design that was carried out."""
    if not supported(state, item.on_mechanism):
        return
    for ref in item.on_mechanism.claim_refs:
        claim = find(state.claims, ref)
        if (claim.claim_type not in ("causal_support_in_scope", "intervention_effect_in_scope")
                or claim.hypothesis_ref != item.id or claim.question_ref != item.question_ref
                or not claim.alternatives or not claim.limits):
            continue
        plan = find(state.verification_plans, claim.design_ref)
        execution = find(state.experiment_executions, claim.design_ref)
        runs = [find(state.runs, ref) for ref in claim.run_refs]
        if any(not current_run(state, run) for run in runs):
            continue
        linked_execution = execution and any(dep.component == "design" and dep.ref == execution.id
                                             for run in runs for dep in run.depends_on)
        if linked_execution or (plan and plan.hypothesis_ref == item.id and plan.question_ref in (None, item.question_ref)
                                and plan.status in ("reported_executed", "evaluated")):
            yield claim


def lever(state: ProjectState) -> str | None:
    """The intervention and the supported mechanism share a claim on the current question and primary CTQ."""
    ctq = primary_ctq(state)
    claims = [claim for h in relevant_hypotheses(state) if not awaits_outcome(state, h)
              and supported(state, h.on_prediction) for claim in causal_evidence(state, h)]
    return next((item.id for item in state.interventions if ctq and item.ctq_ref == ctq.id
                 and item.status not in ("rejected", "needs_review")
                 and any(c.id in item.claim_refs or c.intervention_ref == item.id for c in claims)), None)


def analyze_outcome(state: ProjectState) -> Outcome | None:
    """complete: a lever with its prediction and mechanism supported; otherwise any verification still practicable comes
    first; causal_question_open: a prediction supported and nothing practicable now; hypotheses_exhausted: nothing
    supported after the invitation to new leads. Only the first is a complete exit."""
    hypotheses = relevant_hypotheses(state)
    held = [item for item in hypotheses if not awaits_outcome(state, item) and supported(state, item.on_prediction)]
    if lever(state) is not None:
        return "complete"
    if any(awaits_outcome(state, item) for item in hypotheses):
        return None
    if held:
        return "causal_question_open"
    if hypotheses and invited(state):
        return "hypotheses_exhausted"
    return None


# ------------------------------------------------------------------------------------------------ the two branches
def fmea_branch(state: ProjectState, snap: Snapshot) -> Branch:
    """Only the user's own table (user decision 3 of 18 November). A table of the FMEA page never linked, or changed
    after the link, is to be proposed with Yes/No; a linked table changed in the store sends its rankings to review."""
    latest = {item.ref: item for item in state.sources if item.role == "fmea_table"}
    linked = list(latest.values())
    for source in reversed(linked):
        stored = table(snap, source.ref)
        if stored is not None and stored.revision != source.revision:
            return Branch(name="fmea", status="table_changed", refs=(source.id, source.ref))
    choice = declared(state, "decision", FMEA)
    if choice is not None and choice.value == DECLINED:  # a refusal of the branch holds until a new explicit choice
        return Branch(name="fmea", status="declined", refs=(choice.id,))
    if snap.page_fmea is not None and not any(item.revision == snap.page_fmea.revision for item in linked):
        return Branch(name="fmea", status="page_table_to_link", refs=(snap.page_fmea.ref,))
    current = [item for item in linked if table(snap, item.ref) is not None]
    if current:
        source = current[-1]
        ranked = [run.id for run in state.runs if run.capability_id == "fmea_rpn" and current_run(state, run)
                  and run.input_ref == source.ref and run.input_revision == source.revision
                  and any(dep.component == "weights" and dep.ref == source.ref and dep.revision == source.revision
                          for dep in run.depends_on)]
        return Branch(name="fmea", status="ranked" if ranked else "linked", refs=(source.id, *ranked))
    if choice is None:
        return Branch(name="fmea", status="not_chosen")
    return Branch(name="fmea", status="needs_table", refs=(choice.id,))


FMEA_PAGE_LINK, FMEA_PAGE_CORRECTED = "fmea_page_link", "fmea_page_corrected"
FMEA_LINK = "fmea_link"


def fmea_link(state: ProjectState) -> dict[str, str]:
    """The FMEA link current now, by the identity of its source in the graph: every Yes records a new one, also on
    scores linked before, so two passages with the same scores but another link between them are told apart."""
    latest = next((item for item in reversed(state.sources) if item.role == "fmea_table"), None)
    return {FMEA_LINK: latest.id} if latest is not None else {}


def fmea_page_revisions(state: ProjectState, page_ref: str, page_revision: str) -> tuple[str, ...]:
    """The context of the question on the FMEA page's table and of a correction of its scores: the page's revision,
    the revision of the FMEA copy linked now and the identity of that link. Scores already seen before another link
    are a new context, even when page and copy hold the same pair of scores as then: the memory of an earlier passage
    (a Yes, a No, an invalidation) never holds for it."""
    latest = next((item for item in reversed(state.sources) if item.role == "fmea_table"), None)
    if latest is None:
        return (f"{page_ref}:{page_revision}",)
    return (f"{page_ref}:{page_revision}", f"{latest.ref}:{latest.revision}", f"{FMEA_LINK}:{latest.id}")


def page_fmea_correction(state: ProjectState, snap: Snapshot) -> tuple[str, tuple[str, ...]] | None:
    """The scores of the FMEA page corrected after its table was linked (risk R1): the copy linked with Yes at an
    earlier revision of the page, still the latest FMEA table linked and still unchanged in the store, while the page
    now holds another revision. Returns (reference of that copy, context of the correction: page, copy and link),
    or None. Its rankings are to review whatever the answer to linking the new scores; the invalidation is recorded
    once per context, so a return to scores seen before another link is a correction again."""
    page = snap.page_fmea
    if page is None:
        return None
    linked_pages = {revision.partition(":")[2] for item in state.asked
                    if item.requirement == FMEA_PAGE_LINK and item.outcome == "answered"
                    for revision in item.revisions if revision.startswith(f"{page.ref}:")}
    latest = next((item for item in reversed(state.sources) if item.role == "fmea_table"), None)
    if latest is None or latest.revision not in linked_pages or latest.revision == page.revision:
        return None
    stored = table(snap, latest.ref)
    if stored is None or stored.revision != latest.revision:  # a change of the copy itself is `table_changed`
        return None
    revisions = fmea_page_revisions(state, page.ref, page.revision)
    if asked(state, FMEA_PAGE_CORRECTED, latest.ref, revisions) is not None:
        return None
    return latest.ref, revisions


def doe_branch(state: ProjectState, snap: Snapshot) -> Branch:
    """The experiment's data always come from the user, in a table apart that never replaces the dataset of the
    analysis (user decision 2 of 18 November). Data declared absent close the branch until new data arrive."""
    choice = declared(state, "decision", DOE)
    if choice is None:
        return Branch(name="doe", status="not_chosen")
    if choice.value == DECLINED:
        return Branch(name="doe", status="declined", refs=(choice.id,))
    linked = [item for item in state.sources if item.role == "doe_response"]
    for source in reversed(linked):
        loaded = snap.dataset_revision if source.ref == "dataset" else getattr(table(snap, source.ref), "revision", None)
        if loaded == source.revision:
            from src.agent.dmaic_flow.guide_events import experiment_data
            execution = find(state.experiment_executions, source.design_ref)
            question = primary_question(state)
            response = question.response if question else None
            if execution and response and experiment_data(state, snap, response, execution.factor_cols, source).accepted:
                return Branch(name="doe", status="data_linked", refs=(source.id, execution.id))
            return Branch(name="doe", status="needs_data", refs=(source.id,))
    if any(table(snap, item.ref) is not None for item in linked):
        return Branch(name="doe", status="data_changed", refs=tuple(item.id for item in linked))
    absent = asked(state, DOE_DATA, DOE, data_revisions(snap))
    if absent is not None and absent.outcome == "unavailable":
        return Branch(name="doe", status="data_declared_absent")
    unlinked = [item.ref for item in snap.tables if item.kind == DOE_TABLE_KIND]
    if unlinked:
        return Branch(name="doe", status="table_to_link", refs=tuple(unlinked))
    confirmed = [item for item in state.asked if item.requirement == DOE_CANDIDATES and item.outcome == "answered"
                 and f"dataset:{snap.dataset_revision}" in item.revisions]
    if confirmed:
        return Branch(name="doe", status="candidates_confirmed", refs=(confirmed[-1].subject,))
    return Branch(name="doe", status="needs_data")


def candidates_refused(state: ProjectState, snap: Snapshot, columns: tuple[str, ...] | list[str]) -> bool:
    """Candidate columns refused with No are not proposed again on the same data."""
    found = asked(state, DOE_CANDIDATES, ",".join(sorted(columns)), (f"dataset:{snap.dataset_revision}",))
    return found is not None and found.outcome == "refused"


# ------------------------------------------------------------------------------------------------ the position
def position(state: ProjectState, snap: Snapshot) -> Position:
    """The first pertinent condition not passing decides the stage. Define and Measure are checked first, so a condition
    just invalidated wins over an earlier exit of Analyze. A Stop keeps the position and holds every analysis; a veto
    of the turn holds the analyses of this turn only."""
    question = primary_question(state)
    asked_conditions = question_conditions(state, question, snap)
    baseline = usable_baseline(state, snap)
    conditions = _define(state) + _measure(state, snap, question, asked_conditions, baseline)
    blocking = next((item for item in conditions if item.status not in PASSING), None)
    outcome = None
    if blocking is None:
        conditions += _analyze(state, snap)
        exploration = next(c for c in conditions if c.stage == "A1")
        outcome = analyze_outcome(state) if exploration.status in PASSING else None
        if outcome is None:
            blocking = next((item for item in conditions if item.status not in PASSING), None)
    if blocking and blocking.status == "open":
        missing = declared(state, "unavailability", blocking.id)
        obstacle = state.guide.obstacle
        if missing or (obstacle and obstacle.kind == "methodological" and obstacle.requirement == blocking.id):
            held = blocking.model_copy(update={"status": "essential_obstacle", "reason": "requirement_unavailable",
                                               "sources": (*blocking.sources, missing.id if missing else obstacle.requirement)})
            conditions[conditions.index(blocking)] = held
            blocking = held
    stage = blocking.stage if blocking is not None else None if outcome is not None else "A3"
    found, hint = variation(state, baseline)
    branches = (fmea_branch(state, snap), doe_branch(state, snap))
    paused = blocking is not None and blocking.status == "essential_obstacle"
    actions, roles = _allowed(state, snap, stage, outcome, branches)
    if state.guide.stopped:
        next_step = "resume"
    elif outcome is not None:
        next_step = EXIT_STEP[outcome]
    else:
        next_step = "pause_review" if paused else NEXT_STEP.get(blocking.id, "verify") if blocking else "verify"
    user_phase = state.phase.phase if state.phase is not None and state.phase.provenance.origin == "user_statement" \
        else None
    return Position(
        stage=stage, stage_name=STAGE_NAMES.get(stage) if stage else None,
        phase=STAGE_PHASE[stage] if stage else "analyze", declared_phase=user_phase, conditions=tuple(conditions),
        focus=blocking.id if blocking is not None else None, question_ref=question.id if question else None,
        question_conditions=asked_conditions, variation=found, shape=hint,
        limits=(SHAPE_LIMITS[hint],) if found == "hint_from_shape" else (), outcome=outcome, paused=paused,
        stopped=state.guide.stopped, actions=actions, analysis_roles=roles, next_step=next_step, branches=branches,
        revisions=(f"state:{state.revision}", *data_revisions(snap)))


def _allowed(state: ProjectState, snap: Snapshot, stage: Stage | None, outcome: Outcome | None,
             branches: tuple[Branch, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if state.guide.stopped:
        return ("consult", "declare", "leave", "resume"), ()
    if snap.veto is not None:
        return ("consult", "declare", "leave", "stop"), ()
    actions = ("consult", "declare", "ask", "leave", "stop")
    if outcome is not None:
        return (*actions, "review"), ()
    roles = list(STAGE_ROLES[stage]) if stage is not None else []
    fmea, doe = branches
    if stage == "A2" and fmea.status in ("linked", "ranked"):
        roles.append("priority")
    if stage == "A3" and doe.status not in ("not_chosen", "declined"):
        roles.append("doe_design")
    if stage == "A3" and doe.status == "data_linked":
        roles.append("doe_analysis")
    return actions, tuple(roles)


# ------------------------------------------------------------------------------------------------ returns, signatures
def return_of(before: Position, after: Position) -> Return | None:
    """Back to Define when the need, the scope or the CTQ changed; back to the first condition of Measure touched when
    only the measure changed; back to A2 when a new hypothesis opens after a verification or an exit."""
    if before.phase == "analyze" and after.stage in ("D1", "D2"):
        return Return(to=after.stage, phase="define", reason="need_changed", condition=after.focus or "")
    if before.phase == "analyze" and after.stage in ("M1", "M2", "M3"):
        return Return(to=after.stage, phase="measure", reason="measure_changed", condition=after.focus or "")
    if (before.stage == "A3" or before.outcome is not None) and after.stage == "A2":
        return Return(to="A2", phase="analyze", reason="new_hypothesis", condition=after.focus or "")
    return None


def refusal_key(requirement: str, subject: str, revisions: tuple[str, ...] | list[str] = ()) -> str:
    """A refusal holds for its choice and its context: requirement, object and revisions, never the wording."""
    return memory_key(requirement, subject, revisions)


def may_ask(state: ProjectState, requirement: str, subject: str, revisions: tuple[str, ...] | list[str] = (), *,
            essential: bool, returned: bool = False) -> bool:
    """An optional question once per context; an essential one at the first useful moment, then again only when the
    user comes back to that point (new information changes the revisions, hence the key). A refusal is not asked again."""
    found = asked(state, requirement, subject, revisions)
    if found is None or found.outcome == "withdrawn":
        return True
    if found.outcome in ("refused", "answered"):
        return False
    return essential and returned


def review_signature(state: ProjectState, pos: Position) -> str:
    """The reason, the stage and the revisions of the evidence and the conditions behind a review: the same review is
    not repeated, and a new result, a claim or a change of revision makes a new one."""
    evidence = sorted([*(f"{use.run_ref}>{use.question_ref}:{use.state}" for use in state.uses),
                       *(f"{item.id}:{item.status}" for item in state.claims),
                       *(f"{item.id}:{item.on_prediction.status}:{item.on_mechanism.status}" for item in state.hypotheses)])
    body = {"reason": pos.outcome or pos.next_step, "stage": pos.stage, "focus": pos.focus,
            "conditions": [f"{item.id}:{item.status}" for item in pos.conditions], "evidence": evidence,
            "revisions": [item for item in pos.revisions if not item.startswith("state:")]}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def review_due(state: ProjectState, pos: Position) -> bool:
    """A review is due at an exit of Analyze, at a pause or after a Stop, once per signature."""
    return (pos.outcome is not None or pos.paused or pos.stopped) and \
        state.guide.review_shown != review_signature(state, pos)
