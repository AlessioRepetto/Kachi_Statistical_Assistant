"""What a result or a change of source allows the guided path to record: pure functions (GUIDED_DMAIC_PLAN, step 2).

Each function reads the state and returns a proposal: the operations `commit` would apply (with labels, as a patch of the
model) or the program events (`dataset_changed`, `table_changed`) and the questions due. Nothing is written or run
here, and no model is called. A result new, reused or adopted from the conversation is judged the same way: its
technical outcome, the role of the CTQ as the measured response (never a name found among the arguments), its source,
revision and question. The project loop applies these links after admission.
"""
from __future__ import annotations

from typing import Any, Literal

from src.agent.dmaic_flow.commit import Refused, _succeeded
from src.agent.dmaic_flow.guide import (
    DOE,
    DOE_TABLE_KIND,
    FMEA,
    CHOSEN,
    Snapshot,
    current_run,
    declared,
    doe_branch,
    fmea_branch,
    primary_ctq,
    shape_hint,
    table,
)
from src.agent.dmaic_flow.manifest import MANIFEST, rejects_null
from src.agent.dmaic_flow.state import AnalysisRun, OutcomeStatus, ProjectState, Record, find, use_of


# The arguments that hold the measured response of each analysis, and those that hold factors, groups or predictors.
# A CTQ named only as a group, an order or a predictor is not what the result measures.
RESPONSE_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "histogram_chart": ("column",), "boxplot_chart": ("column",), "bar_chart": ("column",),
    "scatter_chart": ("y_col",), "line_chart": ("y_col", "label_col"), "normality_shapiro": ("column",),
    "normality_anderson": ("column",), "one_sample_ttest": ("column",), "two_sample_ttest": ("value_col",),
    "mann_whitney_test": ("value_col",), "paired_ttest": ("before_col", "after_col"),
    "wilcoxon_test": ("before_col", "after_col"), "one_proportion_test_dataset": ("outcome_col",),
    "two_proportion_test_dataset": ("outcome_col",), "one_way_anova": ("response_col",),
    "two_way_anova": ("response_col",), "simple_linear_regression": ("y_col",),
    "multiple_linear_regression": ("y_col",), "pareto_analysis": ("count_col", "label_col"),
    "imr_chart": ("value_col",), "xbar_r_chart": ("value_col",), "p_chart": ("defective_col",),
    "c_chart": ("count_col", "label_col"), "normal_capability": ("value_col",),
    "grouped_numeric_summary": ("numeric_col", "label_col"), "doe_main_effects": ("response_col",),
    "doe_two_factor_interactions": ("response_col",), "doe_linear_model": ("response_col",),
    "doe_response_optimization": ("response_col",), "correlation_matrix": ("columns",),
    "correlation_heatmap": ("columns",),
}
FACTOR_ARGUMENTS = ("group_col", "factor_a", "factor_b", "factor_cols", "x_col", "x_cols", "category_col")
# Results that describe the whole dataset when no column is named (the projection tools).
WHOLE_DATASET = frozenset({"numeric_summary", "data_quality_profile", "iqr_outliers", "categorical_summary"})
BASELINE_ROLES = frozenset({"descriptive", "chart", "normality", "signal", "capability"})
Direction = Literal["a_greater", "a_less", "different", "positive", "negative"]
CLAIM_STATEMENT = "Result of the planned comparison for this hypothesis."
CLAIM_LABEL = "guided_prediction_claim"


class Proposal(Record):
    """What the guide would ask the commit to record, or why nothing can be recorded."""

    accepted: bool
    code: str
    detail: str = ""
    use: str | None = None
    operations: tuple[dict[str, Any], ...] = ()
    prediction: OutcomeStatus | None = None


class VerificationSpec(Record):
    """The concrete plan of a hypothesis: the comparison its prediction is about. Kept with the plan from step 3."""

    plan_ref: str
    hypothesis_ref: str
    question_ref: str
    capabilities: tuple[str, ...]
    response: str
    factors: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()  # (a, b): the prediction speaks of a against b
    direction: Direction | None = None
    source_ref: str = "dataset"
    reference: float | None = None  # the value a test against a reference compares with, from the requirements


class SourceEvent(Record):
    kind: str
    ref: str | None = None
    revision: str | None = None
    program_event: tuple[str, str] | None = None  # ("dataset_changed", revision) or ("table_changed", ref)
    ask: str | None = None  # the closed question due: "file_role", "link_table"
    identity_permissions: bool = True  # False while the role of a file is unknown


def _refuse(code: str, detail: str = "") -> Proposal:
    return Proposal(accepted=False, code=code, detail=detail)


def _value(run: AnalysisRun, name: str) -> Any:
    return run.arguments.get(name)


def measured(run: AnalysisRun, snap: Snapshot | None = None) -> tuple[str, ...]:
    """The dataset columns a result measures: its response arguments, read through the provenance of a summary table;
    for a summary of the whole dataset, the columns it was asked on (none named: every column of what it read, the
    origins of a summary table's columns)."""
    if run.capability_id in WHOLE_DATASET:
        if run.input_kind == "summary_table" and snap is not None:
            info = table(snap, run.input_ref)
            origins = ([info.origins.get(name, "") for name in run.scope_columns or info.origins]
                       if info is not None else [])
            return tuple(dict.fromkeys(name for name in origins if name))
        return tuple(run.scope_columns) or (tuple(snap.columns) if snap is not None else ())
    names: list[str] = []
    for argument in RESPONSE_ARGUMENTS.get(run.capability_id, ()):
        value = _value(run, argument)
        names += [str(item) for item in value] if isinstance(value, list) else [str(value)] if value is not None else []
    if run.input_kind == "summary_table" and snap is not None:
        info = table(snap, run.input_ref)
        names = [info.origins.get(name, "") for name in names] if info is not None else []
    return tuple(name for name in names if name)


def input_current(state: ProjectState, run: AnalysisRun, snap: Snapshot) -> bool:
    if run.input_kind == "dataset":
        return run.input_revision == snap.dataset_revision == state.dataset_revision
    if run.input_kind == "summary_table":
        info = table(snap, run.input_ref)
        return (info is not None and info.revision == run.input_revision
                and info.source_revision == snap.dataset_revision == state.dataset_revision)
    return True


def _checked(state: ProjectState, run_ref: str, snap: Snapshot) -> AnalysisRun | Proposal:
    try:
        run = _succeeded(state, run_ref)
    except Refused as exc:
        return _refuse(exc.code, exc.detail)
    if not current_run(state, run) or not input_current(state, run, snap):
        return _refuse("stale_result", "The result rests on inputs that changed: it can be historical only.")
    return run


# ------------------------------------------------------------------------------------------------ baseline and variation
def link_baseline(state: ProjectState, run_ref: str, snap: Snapshot, ctq_ref: str | None = None) -> Proposal:
    """The controlled link of a result to the baseline of a CTQ: the CTQ must be what the result measures, on the data
    loaded now and the current definition. A control chart on an attested order assesses the variation; a chart
    adopted as a description only, a normality test or a histogram describe the baseline. Repeating it adds nothing."""
    checked = _checked(state, run_ref, snap)
    if isinstance(checked, Proposal):
        return checked
    run = checked
    ctq = find(state.ctqs, ctq_ref) if ctq_ref is not None else primary_ctq(state)
    if ctq is None:
        return _refuse("ctq_missing", "A baseline belongs to a CTQ.")
    role = MANIFEST[run.capability_id].role
    if role not in BASELINE_ROLES:
        return _refuse("not_a_baseline_result", "A test, a model or a ranking does not describe the initial level.")
    if ctq.column is not None and ctq.column not in measured(run, snap):
        return _refuse("ctq_not_the_measured_response",
                       f"{ctq.column} is not what this result measures (a group, an order or a predictor is not).")
    if any(dep.component == "definition" and dep.ref == ctq.id and dep.revision != str(ctq.definition_revision)
           for dep in run.depends_on):
        return _refuse("old_definition", "The result was computed on an earlier definition of the CTQ.")
    baseline = next((item for item in reversed(state.baselines) if item.ctq_ref == ctq.id), None)
    variation = role == "signal"
    if variation and "statistical_signal" not in run.conclusion_ceiling:
        variation = False  # adopted without a confirmed order: a description of the baseline, never its variation
    attached = baseline is not None and run.id in baseline.run_refs
    assessed = baseline is not None and baseline.variability.run_ref == run.id
    if attached and (assessed or not variation):
        return Proposal(accepted=True, code="already_linked", use=_use(run, variation))
    ref = baseline.id if baseline is not None else "guided_baseline"
    operations: list[dict[str, Any]] = []
    if baseline is None:
        operations.append({"op": "add_baseline", "ctq_ref": ctq.id, "label": ref})
    if not attached:
        operations.append({"op": "attach_baseline_run", "baseline_id": ref, "run_ref": run.id})
    if variation:
        operations.append({"op": "assess_variability", "baseline_id": ref, "run_ref": run.id})
    code = "linked" if role != "signal" or variation else "chart_as_description_only"
    return Proposal(accepted=True, code=code, use=_use(run, variation), operations=tuple(operations))


def _use(run: AnalysisRun, variation: bool) -> str:
    if variation:
        return "variation"
    return "shape" if shape_hint(run) is not None else "description"


# ------------------------------------------------------------------------------------------------ verification
SIGNED_DIFFERENCE = {"two_sample_ttest": "difference_mean_a_minus_b", "two_proportion_test_dataset": "difference_a_minus_b",
                     "two_proportion_test_counts": "difference_a_minus_b", "one_sample_ttest": "difference",
                     "paired_ttest": "mean_difference_after_minus_before"}


def _contrast(run: AnalysisRun) -> tuple[float | None, float | None, float | None]:
    """The signed effect of the comparison, its p-value and alpha, as the result returned them (None when absent)."""
    metrics, tables = run.native.metrics, run.native.tables
    alpha = metrics.get("alpha", 0.05)
    if run.capability_id in SIGNED_DIFFERENCE:
        return metrics.get(SIGNED_DIFFERENCE[run.capability_id]), metrics.get("p_value"), alpha
    if run.capability_id == "mann_whitney_test":
        low, high = metrics.get("median_a"), metrics.get("median_b")
        return (low - high if low is not None and high is not None else None), metrics.get("p_value"), alpha
    if run.capability_id == "simple_linear_regression":
        row = next((item for item in tables.get("coefficients", []) if item.get("term") == _value(run, "x_col")), None)
        return (row.get("coefficient"), row.get("p_value"), alpha) if row else (None, None, alpha)
    if run.capability_id == "correlation_matrix":
        columns = _value(run, "columns") or []
        if len(columns) != 2:
            return None, None, alpha
        first, second = columns
        r = next((item.get(second) for item in tables.get("correlation", []) if item.get("variable") == first), None)
        p = next((item.get(second) for item in tables.get("p_values", []) if item.get("variable") == first), None)
        return r, p, alpha
    return None, metrics.get("p_value"), alpha


def prediction_status(run: AnalysisRun, spec: VerificationSpec, flipped: bool = False) -> tuple[OutcomeStatus | None, str]:
    """The outcome of the prediction read from the result: a difference not detected leaves it inconclusive; a detected
    one supports it only in the predicted direction and contradicts it in the opposite one. A direction the result
    cannot show is never declared confirmed."""
    effect, p_value, alpha = _contrast(run)
    decision = rejects_null(run.capability_id, run.native.metrics)
    if decision is None and p_value is not None and alpha is not None:
        decision = p_value < alpha
    if decision is None:
        return None, "no_decision_in_result"
    if not decision:
        return "inconclusive", "not_rejected"
    if spec.direction in (None, "different"):
        return "supported_in_scope", "difference_detected"
    if effect is None or effect == 0:
        return None, "direction_not_interpretable"
    sign = -effect if flipped else effect
    wanted = spec.direction in ("a_greater", "positive")
    return ("supported_in_scope" if (sign > 0) == wanted else "contradicted_in_scope",
            "same_direction" if (sign > 0) == wanted else "opposite_direction")


ONE_SIDED = {"greater": ("a_greater", "positive"), "less": ("a_less", "negative")}
# The argument holding the value a test compares the data with: it must be the reference of the plan.
REFERENCE_ARGUMENTS = {"one_sample_ttest": "target", "one_proportion_test_dataset": "target_prop",
                       "one_proportion_test_counts": "target_prop"}


def _other_direction(run: AnalysisRun, spec: VerificationSpec, flipped: bool) -> bool:
    """A one-sided test that checks the opposite of the direction the plan predicts."""
    alternative = _value(run, "alternative")
    if alternative not in ONE_SIDED or spec.direction in (None, "different"):
        return False
    return (spec.direction in ONE_SIDED[alternative]) == flipped


def link_verification(state: ProjectState, run_ref: str, spec: VerificationSpec, snap: Snapshot) -> Proposal:
    """The result of the planned comparison, linked to its question with a claim and the outcome of the prediction,
    written together by the commit. A result of another comparison is refused even when it uses the same tool."""
    checked = _checked(state, run_ref, snap)
    if isinstance(checked, Proposal):
        return checked
    run = checked
    plan, hypothesis = find(state.verification_plans, spec.plan_ref), find(state.hypotheses, spec.hypothesis_ref)
    if plan is None or hypothesis is None or find(state.questions, spec.question_ref) is None:
        return _refuse("unknown_reference", "The plan, the hypothesis or the question is not in the project.")
    if plan.hypothesis_ref != hypothesis.id or plan.status == "cancelled" or (
            hypothesis.question_ref not in (None, spec.question_ref)):
        return _refuse("plan_not_of_this_hypothesis", "The plan does not belong to this hypothesis and question.")
    if run.question_ref not in (None, spec.question_ref):
        return _refuse("result_of_another_question", "The result was asked for another question.")
    flipped, mismatch = _same_comparison(run, spec, snap)
    if mismatch:
        return _refuse("result_of_another_comparison", mismatch)
    if _other_direction(run, spec, flipped):
        return _refuse("test_in_the_other_direction", "The one-sided test checks the opposite of the prediction.")
    role = MANIFEST[run.capability_id].role
    claim_type = "association" if role in ("association", "regression") else "population_inference"
    if claim_type not in run.conclusion_ceiling:
        return _refuse("description_only", "This result was admitted as a description: it verifies no prediction.")
    status, reason = prediction_status(run, spec, flipped)
    decision = rejects_null(run.capability_id, run.native.metrics)
    assertion = "none" if decision is None else "difference_detected" if decision else "not_rejected"
    operations: list[dict[str, Any]] = []
    if use_of(state, run.id, spec.question_ref) is None:
        operations.append({"op": "link_result", "run_ref": run.id, "question_ref": spec.question_ref})
    operations.append({"op": "add_claim", "label": CLAIM_LABEL, "claim_type": claim_type, "assertion": assertion,
                       "statement": CLAIM_STATEMENT, "question_ref": spec.question_ref,
                       "hypothesis_ref": hypothesis.id, "run_refs": [run.id]})
    if status is not None:
        operations.append({"op": "assess_hypothesis", "hypothesis_id": hypothesis.id, "target": "observable_prediction",
                           "status": status, "claim_refs": [CLAIM_LABEL]})
    return Proposal(accepted=True, code=reason, use="verification", operations=tuple(operations), prediction=status)


def prediction_attribution(state: ProjectState, hypothesis_ref: str, run_ref: str, snap: Snapshot) -> Proposal:
    """A result attributed to the current prediction of a hypothesis, whatever writes it: the check of the link of the
    verification against the plan the guide reads for that hypothesis."""
    from src.agent.dmaic_flow.guide import plan_of
    from src.agent.dmaic_flow.guide_texts import plan_spec

    hypothesis = find(state.hypotheses, hypothesis_ref)
    plan = plan_of(state, hypothesis) if hypothesis is not None else None
    spec = plan_spec(state, plan.id) if plan is not None else None
    if spec is None:
        return _refuse("no_plan_for_this_prediction", "No current plan says which comparison verifies this prediction.")
    return link_verification(state, run_ref, spec, snap)


def _same_comparison(run: AnalysisRun, spec: VerificationSpec, snap: Snapshot) -> tuple[bool, str]:
    """Method, response, factors, groups and source of the result against the plan; True when its groups are the plan's
    two groups in the other order (the sign of the effect then reads the other way)."""
    if run.capability_id not in spec.capabilities:
        return False, f"{run.capability_id} is not a method of the plan."
    if spec.response not in measured(run, snap):
        return False, f"The result measures {', '.join(measured(run, snap)) or 'another column'}, not {spec.response}."
    factors: set[str] = set()
    for name in FACTOR_ARGUMENTS:
        value = _value(run, name)
        factors |= {str(item) for item in value} if isinstance(value, list) else {str(value)} if value else set()
    if factors != set(spec.factors):
        return False, "The factors or groups of the result are not those of the plan."
    source = run.input_ref if run.input_kind != "dataset" else "dataset"
    if source != spec.source_ref:
        return False, "The result reads another source."
    groups = tuple(str(item) for item in (_value(run, "group_a"), _value(run, "group_b")) if item is not None)
    if run.capability_id in ("paired_ttest", "wilcoxon_test"):
        groups = (str(_value(run, "after_col")), str(_value(run, "before_col")))
    if spec.groups and groups != tuple(spec.groups) and groups != tuple(reversed(spec.groups)):
        return False, "The groups compared are not those of the plan."
    flipped = bool(spec.groups) and groups == tuple(reversed(spec.groups)) and groups != tuple(spec.groups)
    name = REFERENCE_ARGUMENTS.get(run.capability_id)
    if name is not None:
        value = _value(run, name)
        if spec.reference is None:
            return flipped, ("The plan does not state the reference value of this test: record it with "
                             "declare_requirement (kind reference) or name it in the references of the question.")
        if not isinstance(value, (int, float)) or abs(float(value) - spec.reference) > 1e-9 * max(1.0, abs(spec.reference)):
            return flipped, f"The plan compares with the reference {spec.reference:g}, not with {value}."
    return flipped, ""


# ------------------------------------------------------------------------------------------------ DOE and FMEA
def doe_admissible(state: ProjectState, snap: Snapshot, response: str, factors: tuple[str, ...] | list[str],
                   source_ref: str, source_revision: str | None) -> Proposal:
    """An analysis of an experiment reads only data the user supplied or confirmed for it (user decision 2 of 18
    November): the branch chosen, a source of responses linked at this revision, the execution the user reported with
    this response and these factors, two levels each. Same factor names in another experiment, or a design alone with
    no responses, are refused."""
    branch = doe_branch(state, snap)
    if branch.status not in ("data_linked", "needs_data") or not any(s.role == "doe_response" for s in state.sources):
        return _refuse(f"doe_{branch.status}", "No experiment data supplied or confirmed for this analysis.")
    source = next((item for item in reversed(state.sources) if item.role == "doe_response" and item.ref == source_ref
                   and item.revision == source_revision), None)
    if source is None:
        return _refuse("other_experiment", "These data are not the responses linked to the project's experiment.")
    return experiment_data(state, snap, response, factors, source)


def experiment_data(state, snap, response, factors, source) -> Proposal:
    """Validate the linked source and the executed experiment before returning to verification."""
    source_ref = source.ref
    loaded = snap.dataset_revision if source_ref == "dataset" else getattr(table(snap, source_ref), "revision", None)
    if source.revision != loaded:
        return _refuse("other_experiment")
    execution = find(state.experiment_executions, source.design_ref)
    if execution is None:
        designs = [item for item in state.experiment_plans if set(factors) <= {factor.name for factor in item.factors}]
        return _refuse("design_only" if designs else "execution_not_linked",
                       "A design holds settings, not responses: the runs carried out are not linked.")
    if execution.response_col != response or not set(factors) <= set(execution.factor_cols):
        return _refuse("other_experiment", "Response or factors differ from the experiment the user reported.")
    info = None if source_ref == "dataset" else table(snap, source_ref)
    columns = snap.columns if source_ref == "dataset" else (info.columns if info is not None else ())
    levels = snap.levels if source_ref == "dataset" else (info.levels if info is not None else {})
    missing = [name for name in (response, *factors) if name not in columns]
    if missing:
        return _refuse("column_not_in_experiment_data", ", ".join(missing))
    if not factors or any(levels.get(name) != 2 for name in factors):
        return _refuse("factor_not_two_levels", "Each factor of a two-level design has exactly two levels.")
    return Proposal(accepted=True, code="doe_admissible", use="doe_analysis")


def ranking_admissible(state: ProjectState, snap: Snapshot, table_ref: str) -> Proposal:
    """A FMEA ranking only on the user's own table, chosen explicitly and linked at its current revision."""
    choice = declared(state, "decision", FMEA)
    if choice is None or choice.value != CHOSEN:
        return _refuse("fmea_not_chosen", "The FMEA is an explicit choice of the user.")
    branch = fmea_branch(state, snap)
    source = next((item for item in reversed(state.sources) if item.role == "fmea_table" and item.ref == table_ref), None)
    info = table(snap, table_ref)
    if source is None or info is None:
        return _refuse("fmea_table_not_linked", "The user's FMEA table is not linked to the project.")
    if branch.status == "table_changed" or info.revision != source.revision:
        return _refuse("fmea_table_changed", "The scores changed after the link: the table is to be linked again.")
    return Proposal(accepted=True, code="fmea_admissible", use="priority")


# ------------------------------------------------------------------------------------------------ the task of the stage
# The structure of the source, readable in Measure before the CTQ is measured (M1, M2).
STRUCTURE_READING = frozenset({"data_quality_profile", "categorical_summary"})
# Where the work of each role belongs on the path, for the lead kept until then.
ROLE_STAGE = {"descriptive": "M3", "chart": "M3", "normality": "M3", "signal": "M3", "capability": "M3",
              "association": "A1", "priority": "A2", "test": "A3", "proportion": "A3", "anova": "A3",
              "regression": "A3", "doe_design": "A3", "doe_analysis": "A3"}


class TaskFit(Record):
    """Whether an analysis serves the task of the stage reached, and the identity of what it serves."""

    accepted: bool
    code: str
    detail: str = ""
    stage: str | None = None
    task: str | None = None
    later: str | None = None  # the stage where the work belongs, when it is refused now
    question_ref: str | None = None
    question_version: int | None = None
    plan_ref: str | None = None

    def identity(self) -> dict[str, Any]:
        return {"stage": self.stage, "question_ref": self.question_ref, "question_version": self.question_version,
                "plan_ref": self.plan_ref}


class _Planned(Record):
    """An analysis not run yet, read as `measured` and the plan comparison read a run."""

    capability_id: str
    arguments: dict[str, Any] = {}
    scope_columns: tuple[str, ...] = ()
    input_kind: str = "dataset"
    input_ref: str | None = None


def task_fit(state: ProjectState, pos: Any, snap: Snapshot, capability_id: str, arguments: dict[str, Any], *,
             scope_columns: tuple[str, ...] | list[str] = (), input_kind: str = "dataset", input_ref: str | None = None,
             question_ref: str | None = None, requested: bool = False, columns_known: bool = True) -> TaskFit:
    """The work each stage admits (02, 03 section 6), the same for a proposal, a confirmation, a click, an execution, a reuse
    and an adoption. D1/D2 run nothing; M1/M2 read the structure of the source; M3 measures the primary CTQ; A1
    explores the question; A2 ranks the user's FMEA table when chosen; A3 runs the planned comparison or the DOE branch.
    With `columns_known` False (a summary table before its admission) only the stage and the method are judged."""
    from src.agent.dmaic_flow.guide import STAGE_ROLES, primary_question
    from src.agent.dmaic_flow.guide_texts import plan_spec

    entry = MANIFEST.get(capability_id)
    question = primary_question(state)
    base: dict[str, Any] = {"stage": pos.stage, "task": pos.next_step, "question_ref": question.id if question else None,
                            "question_version": question.version if question else None}
    if entry is None:  # the admission refuses what the application does not have
        return TaskFit(accepted=True, code="not_in_manifest", **base)
    role = entry.role
    later = ROLE_STAGE.get(role)

    def refuse(code: str, detail: str) -> TaskFit:
        return TaskFit(accepted=False, code=code, detail=detail, later=later, **base)

    if pos.outcome is not None:
        return refuse("path_at_exit", "Analyze has reached an exit: its results can be consulted, not extended.")
    if question_ref is not None and (question is None or question_ref != question.id):
        return refuse("question_not_current", "The analysis names a question that is not the current one.")
    stage = pos.stage
    ctq = primary_ctq(state)
    planned = _Planned(capability_id=capability_id, arguments=arguments, scope_columns=tuple(scope_columns),
                       input_kind=input_kind, input_ref=input_ref)
    check_columns = columns_known and entry.input_kind != "count_input"

    def measures(column: str | None) -> bool:
        return not check_columns or column is None or column in measured(planned, snap)

    if stage in ("D1", "D2"):
        return refuse("define_runs_nothing", "Define states the problem and its measure before any calculation.")
    if stage in ("M1", "M2"):
        if capability_id in STRUCTURE_READING:
            return TaskFit(accepted=True, code="structure_of_the_source", **base)
        return refuse("measure_definition_first", "Measure first defines the measure and identifies its data.")
    if stage == "M3":
        if role not in STAGE_ROLES["M3"]:
            return refuse("not_a_baseline_analysis", "The baseline describes the primary measure; comparisons wait.")
        if not measures(ctq.column if ctq else None):
            return refuse("not_the_primary_measure", "The baseline is measured on the primary CTQ.")
        if role != "signal" and any(arguments.get(name) for name in FACTOR_ARGUMENTS):
            return TaskFit(accepted=False, code="stratification_waits_for_exploration", later="A1",
                           detail="A comparison by groups explores the question, after the baseline.", **base)
        return TaskFit(accepted=True, code="baseline_of_the_ctq", **base)
    if stage == "A1":
        response = question.response if question and question.response else ctq.column if ctq else None
        if role not in STAGE_ROLES["A1"]:
            return refuse("not_an_exploration", "Exploration describes where the effect concentrates.")
        if not measures(response):
            return refuse("not_the_question_response", "Exploration looks at the response of the question.")
        return TaskFit(accepted=True, code="exploration_of_the_question", **base)
    if stage == "A2":
        if capability_id == "fmea_rpn":
            verdict = ranking_admissible(state, snap, str(arguments.get("table_ref")))
            if verdict.accepted:
                return TaskFit(accepted=True, code="fmea_priority", **base)
            return refuse(verdict.code, verdict.detail)
        return refuse("hypothesis_and_plan_first", "Analyze needs a hypothesis and its plan before verifying it.")
    # A3: the DOE branch, or the comparison of the plan under verification
    if role == "doe_design":
        choice = declared(state, "decision", DOE)
        if requested or (choice is not None and choice.value == CHOSEN):
            return TaskFit(accepted=True, code="doe_design", **base)
        return refuse("doe_not_chosen", "A design of experiments is an explicit choice of the user.")
    focus = next((item for item in pos.conditions if item.id == "A3.verification"), None)
    if role == "doe_analysis":  # the admission reads only the experiment data the user supplied or confirmed
        spec = plan_spec(state, focus.sources[1]) if focus is not None and len(focus.sources) > 1 else None
        if spec is None or not any(getattr(MANIFEST.get(item), "role", None) == "doe_analysis"
                                   for item in spec.capabilities):
            return TaskFit(accepted=True, code="doe_branch", **base)
        fit = {**base, "plan_ref": spec.plan_ref}  # the experiment of the plan: its source and its executed design
        if capability_id not in spec.capabilities:
            return TaskFit(accepted=False, code="not_a_method_of_the_plan",
                           detail=f"The plan verifies with {', '.join(spec.capabilities)}.", **fit)
        if check_columns:
            _, mismatch = _same_comparison(planned, spec, snap)
            if mismatch:
                return TaskFit(accepted=False, code="not_the_planned_comparison", detail=mismatch, **fit)
        return TaskFit(accepted=True, code="doe_branch", **fit)
    if focus is None or pos.focus != "A3.verification" or focus.status == "essential_obstacle":
        return refuse("verification_waiting", "The verification waits for what its plan still needs.")
    spec = plan_spec(state, focus.sources[1] if len(focus.sources) > 1 else None)
    if spec is None:
        return refuse("plan_not_structured", "The plan does not say which comparison verifies the hypothesis.")
    fit = {**base, "plan_ref": spec.plan_ref}
    if capability_id not in spec.capabilities:
        return TaskFit(accepted=False, code="not_a_method_of_the_plan",
                       detail=f"The plan verifies with {', '.join(spec.capabilities)}.", **fit)
    if check_columns:
        flipped, mismatch = _same_comparison(planned, spec, snap)
        if not mismatch and _other_direction(planned, spec, flipped):
            mismatch = "The one-sided test checks the opposite of the direction the plan predicts."
        if mismatch:
            return TaskFit(accepted=False, code="not_the_planned_comparison", detail=mismatch, **fit)
    return TaskFit(accepted=True, code="planned_comparison", **fit)


# ------------------------------------------------------------------------------------------------ the life of the sources
def source_events(state: ProjectState, snap: Snapshot) -> tuple[SourceEvent, ...]:
    """What changed in the sources since the project last read them, with the program event and the question due.
    A new file is a new baseline only when its role says so; with the role unknown, nothing that rests on the identity
    of the data is allowed until the user says what the file is for."""
    events: list[SourceEvent] = []
    if snap.dataset_revision is not None and snap.dataset_revision != state.dataset_revision:
        here = [item for item in state.sources if item.ref == "dataset" and item.revision == snap.dataset_revision]
        change = ("dataset_changed", snap.dataset_revision)
        if any(item.role == "baseline" for item in here):
            events.append(SourceEvent(kind="ordinary_replacement", ref="dataset", revision=snap.dataset_revision,
                                      program_event=change))
        elif any(item.role == "doe_response" for item in here):
            # risk R5: the file of the experiment replaced the dataset of the analysis instead of being a table apart
            events.append(SourceEvent(kind="experiment_file_as_dataset", ref="dataset",
                                      revision=snap.dataset_revision, program_event=change))
        else:
            events.append(SourceEvent(kind="ambiguous_file", ref="dataset", revision=snap.dataset_revision,
                                      program_event=change, ask="file_role", identity_permissions=False))
    for source in state.sources:
        if source.role != "derived_table":
            continue
        info = table(snap, source.ref)
        if info is None or info.revision != source.revision or info.source_revision != snap.dataset_revision:
            events.append(SourceEvent(kind="summary_historical", ref=source.ref, revision=source.revision))
    fmea = fmea_branch(state, snap)
    if fmea.status == "table_changed":
        events.append(SourceEvent(kind="fmea_table_changed", ref=fmea.refs[1],
                                  program_event=("table_changed", fmea.refs[1])))
    elif fmea.status == "page_table_to_link":
        events.append(SourceEvent(kind="fmea_page_table_to_link", ref=fmea.refs[0], ask="link_table"))
    doe = doe_branch(state, snap)
    if doe.status == "table_to_link":
        events += [SourceEvent(kind="doe_table_to_link", ref=ref, ask="link_table") for ref in doe.refs]
    elif doe.status == "data_changed":
        events.append(SourceEvent(kind="doe_data_changed", ref=doe.refs[-1], ask="link_table"))
    elif declared(state, "decision", DOE) is None and any(item.kind == DOE_TABLE_KIND for item in snap.tables):
        events += [SourceEvent(kind="doe_table_present", ref=item.ref) for item in snap.tables
                   if item.kind == DOE_TABLE_KIND]
    return tuple(events)

