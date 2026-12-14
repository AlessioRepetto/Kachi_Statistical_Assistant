"""Admission of a proposed action: what Python can decide without the model.

Order of precedence: technical contract, compatibility of the method, limit of the conclusions. Maturity, technical
validity and that limit are separate fields, and an explicit request never overrides a violated contract. Every
execution goes through the shared gates of `execute_batch`: this module adds rules, it never replaces them.
"""
from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

import pandas as pd

from src.agent import summary_table
from src.agent.capability_registry import get_capability
from src.agent.contracts import COLUMN_KINDS
from src.agent.conversation_actions import quoted_request
from src.agent.conversation_tools import calls_to_plan, execute_batch
from src.agent.counts import outcome_counts
from src.agent.dmaic_flow.manifest import (
    MANIFEST,
    MANIFEST_VERSION,
    ROLES_WITHOUT_CONCLUSIONS,
    ManifestEntry,
    protocol_mode,
)
from src.agent.dmaic_flow.review import reusable_run, reuse_key
from src.agent.dmaic_flow.state import (
    CountInput,
    Dependency,
    ProjectState,
    Record,
    StructureFact,
    confirmation_key,
    current_requirements,
    find,
    structure_fact,
)
from src.agent.nodes.assess_suitability import assess_suitability_node
from src.agent.planning import CAPABILITY_OPERATION, PROJECTION_OPERATIONS
from src.agent.schemas import IssueCode, WorkflowStatus
from src.agent.validation import check_dataset_contract, dataset_fingerprint, resolve_parameters
from src.data.dates import PERIOD_PARTS, derived_columns, period_part


Outcome = Literal["DENY_TECHNICAL", "NEED_INFORMATION", "ALLOW_DESCRIPTIVE", "ALLOW_CONDITIONAL", "ALLOW_SUPPORTED"]
ALLOWED = frozenset({"ALLOW_DESCRIPTIVE", "ALLOW_CONDITIONAL", "ALLOW_SUPPORTED"})
CONFIRMATIONS = {"rows_are_pairs": "pairing", "rational_subgroups_confirmed": "rational_subgroups",
                 "constant_opportunity_confirmed": "constant_exposure"}
ASK_CODES = frozenset({IssueCode.MISSING_PARAMETER, IssueCode.CONFIRMATION_REQUIRED})
GROUP_COLUMNS = ("value_col", "response_col", "outcome_col", "group_col", "factor_a", "factor_b", "row_col", "col_col")
COMPONENT_OF_STRUCTURE = {"pairing": "pairing", "rational_subgroups": "subgroups", "constant_exposure": "exposure",
                          "time_order": "order"}
MEASURED_COLUMNS = ("value_col", "count_col", "defective_col", "sample_size_col", "label_col")
MIN_EVENTS = 5
EXPLORATORY_CEILING = ("data_description",)
DESCRIPTION_CEILING = ("data_description", "diagnostic_description")
# Limits written by the admission (user decisions of 30 October after stage 1).
INDEPENDENCE_ASSUMED = "Groups assumed independent, not confirmed."
RUNS_NOT_RECONCILED = "Runs not reconciled with a plan."
STRUCTURE_PENDING = ("The structure of the data is not confirmed: this result counts as a description only until the "
                     "user confirms it.")
NO_SUBSTITUTE_ROLES = frozenset({"descriptive", "chart"})


class Reason(Record):
    code: str
    field: str | None = None
    message: str


class Proposal(Record):
    capability_id: str
    arguments: dict[str, Any] = {}
    question_ref: str | None = None
    dataset_refs: tuple[str, ...] = ()
    count_input_ref: str | None = None
    exploratory: bool = False
    conditions_assessed: bool = False
    user_words: str | None = None
    measurement_system: bool = False  # the model's judgement: this calculation would assess the measurement system
    adoption: bool = False  # set by the program only: a result of the conversation brought into the project
    doe_table: str | None = None  # the user's table of an experiment, apart from the analysis dataset (step 3)


class AdmissionRecord(Record):
    id: str
    state_revision: int
    capability_id: str
    outcome: Outcome
    protocol_mode: Literal["BASE", "LIMITATO", "ASSISTITO"] | None = None
    arguments: dict[str, Any] = {}
    scope_columns: tuple[str, ...] = ()
    input_kind: str | None = None
    input_ref: str | None = None
    input_revision: str | None = None
    conclusion_ceiling: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    reasons: tuple[Reason, ...] = ()
    warnings: tuple[str, ...] = ()
    needs_button: bool = False
    question_ref: str | None = None
    exploratory: bool = False
    depends_on: tuple[Dependency, ...] = ()
    reuse_key: str | None = None
    reusable_run: str | None = None
    request_key: str | None = None
    already_asked: bool = False
    ask_kind: str | None = None
    ask_columns: tuple[str, ...] = ()
    ask_question: str | None = None  # a structure question, answered with Yes/No buttons
    yes_value: bool | None = None  # what «Yes» means for the structure fact (or for the counts: independent)
    ask_counts: str | None = None  # the declared counts the question is about, when it is not about columns
    valid_values: dict[str, Any] = {}
    return_to_candidates: bool = False
    adopted_only: bool = False  # a result already computed: it is recorded, never executed
    doe_code: str | None = None  # why the guided path holds an analysis of an experiment (decision 2 of 18 November)


class _Stop(Exception):
    def __init__(self, outcome: Outcome, code: str, message: str, field: str | None = None, **extra: Any) -> None:
        super().__init__(code)
        self.outcome, self.reason, self.extra = outcome, Reason(code=code, field=field, message=message), extra


def _deny(code: str, message: str, field: str | None = None, **extra: Any) -> _Stop:
    return _Stop("DENY_TECHNICAL", code, message, field, **extra)


def _ask(code: str, message: str, field: str | None = None, **extra: Any) -> _Stop:
    return _Stop("NEED_INFORMATION", code, message, field, **extra)


def _ask_once(state: ProjectState, code: str, message: str, kind: str, columns: tuple[str, ...],
              revision: str | None, field: str | None = None, *, question: str, yes_value: bool,
              counts: str | None = None) -> _Stop:
    """The confirmation is requested through one question only: the record says whether it was asked already. The
    question is a Yes/No one and `yes_value` is the fact that «Yes» records."""
    key = confirmation_key(kind, columns, revision)
    asked = any(item.request_key == key and item.status != "obsolete" for item in state.requests)
    return _ask(code, message, field, request_key=key, already_asked=asked, ask_kind=kind,
                ask_columns=tuple(str(item) for item in columns), ask_question=question, yes_value=yes_value,
                ask_counts=counts)


def _input_kind_gate(proposal: Proposal, entry: ManifestEntry, data: pd.DataFrame | None) -> None:
    if len(proposal.dataset_refs) > 1:
        raise _deny("one_dataset_only", "Each analysis reads one dataset: distinct datasets are not joined or reshaped "
                                        "implicitly. A single prepared file with the needed columns is required.")
    if entry.input_kind == "dataset":
        if proposal.count_input_ref is not None:
            raise _deny("wrong_input_kind", "This analysis reads a dataset, not counts given by hand.")
        if data is None:
            raise _deny("dataset_missing", "This analysis needs a dataset: none is loaded.")
    elif proposal.dataset_refs:
        raise _deny("wrong_input_kind", "This analysis does not read a dataset.")


def declared_counts(item: CountInput, capability_id: str) -> dict[str, int] | None:
    """The arguments of a test on counts as the declared record gives them; None when the groups do not fit the test."""
    two = capability_id.startswith("two_")
    if len(item.groups) != (2 if two else 1):
        return None
    first = item.groups[0]
    return ({"successes_a": first.events, "nobs_a": first.total, "successes_b": item.groups[1].events,
             "nobs_b": item.groups[1].total} if two else {"successes": first.events, "nobs": first.total})


def _count_arguments(state: ProjectState, proposal: Proposal, entry: ManifestEntry, arguments: dict[str, Any],
                     said: bool, limits: list[str]) -> tuple[dict[str, Any], CountInput]:
    """The counts come from the record the user declared, never from numbers written in the call."""
    item = find(state.count_inputs, proposal.count_input_ref)
    if item is None:
        raise _ask("count_input_missing", "The counts have to be declared before this test.", "count_input_ref")
    if item.event_kind == "defect":
        raise _deny("defects_are_not_defectives", "A proportion counts defective units out of the units inspected: "
                                                  "defects per opportunity are a different measure.")
    two = entry.capability_id.startswith("two_")
    filled = declared_counts(item, entry.capability_id)
    if filled is None:
        raise _deny("wrong_number_of_groups", "The declared counts do not have the groups this test needs.")
    if any(name in arguments and arguments[name] != value for name, value in filled.items()):
        raise _deny("count_argument_mismatch", "The counts of the call differ from those declared by the user.")
    if two and item.structure == "paired":
        raise _deny("paired_counts", "These counts are paired: the test for independent proportions does not apply.")
    if two and item.structure == "unknown" and said:
        limits.append(INDEPENDENCE_ASSUMED)  # the user named this test: their choice, with its limit
    elif two and item.structure == "unknown":
        raise _ask_once(state, "structure_unknown", "Are the two samples independent, or the same units observed twice?",
                        "pairing", (item.id,), None, question=QUESTIONS["independent_counts"], yes_value=True,
                        counts=item.id)
    return {**arguments, **filled}, item


def _columns_used(capability, arguments: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for spec in capability.parameters:
        value = arguments.get(spec.name)
        if spec.kind in COLUMN_KINDS and value is not None:
            names += list(value) if isinstance(value, list) else [value]
    return names


def _rows_follow(data: pd.DataFrame, column: str) -> bool:
    if column not in data.columns:
        return False
    series = data[column]
    return bool(series.notna().all() and series.is_unique and series.is_monotonic_increasing)


def _period_origin(arguments: dict[str, Any], source: Any, dataset: pd.DataFrame | None) -> tuple[str, str] | None:
    """The date column of the file that the order column of a chart is a period of (its days, weeks, months or hours),
    with that period: read from the provenance a summary table keeps (its grouping) or from the marks the application
    wrote when it created the column in the file, never from the name (user decision of 26 November). The repeating
    parts of a date (month number, weekday...) are not periods and have none."""
    column = arguments.get("order_col") if arguments.get("order_mode") == "column" else None
    if column is None or dataset is None:
        return None
    if source is not None:
        item = next((item for item in source.meta["spec"]["by"] if summary_table.group_name(item) == column), None)
        if item is None:
            return None
        if item.get("period") in PERIOD_PARTS:
            return str(item["column"]), item["period"]
        column = item["column"]  # the table is grouped by a column of the file as it is
    part = period_part(dataset, column) if column in dataset.columns else None
    return (derived_columns(dataset)[str(column)]["column"], part) if part is not None else None


def _with_origin(state: ProjectState, own: StructureFact | None, origin: tuple[str, str] | None,
                 revision: str | None) -> StructureFact | None:
    """A period column also takes a «Yes» on the time order of the date column it is computed from, when that «Yes» is
    the latest answer on that column: if the column orders the rows, it orders their periods. A «No» on it, and any
    answer on the period column, say nothing of the other (user decision of 26 November). The latest of the two
    applicable facts decides."""
    parent = structure_fact(state, "time_order", (origin[0],), revision) if origin is not None else None
    if parent is None or not parent.value:
        return own
    if own is None:
        return parent
    places = {id(fact): index for index, fact in enumerate(state.structure_facts)}
    return own if places[id(own)] > places[id(parent)] else parent


def _order_fact(state: ProjectState, arguments: dict[str, Any], columns: tuple[str, ...], revision: str | None,
                data: pd.DataFrame | None, origin: tuple[str, str] | None = None) -> StructureFact | None:
    """A chart on the row order also takes an order the user confirmed with columns when the rows of the file already
    follow each of them (one value per row, none missing, always increasing): whether the user meant the rows or those
    columns, the sequence is the same (user decision of 12 November). The chart's own measured columns name the
    series, not an order. Any other confirmation with columns keeps meaning the order of those columns; a period
    column also takes a «Yes» on its date column (`_with_origin`)."""
    if columns or data is None:
        return _with_origin(state, structure_fact(state, "time_order", columns, revision), origin, revision)
    measured = {arguments.get(name) for name in MEASURED_COLUMNS}
    return next((fact for fact in reversed(state.structure_facts)
                 if fact.kind == "time_order" and fact.dataset_revision == revision
                 and all(_rows_follow(data, column) for column in fact.columns if column not in measured)), None)


def order_admitted(state: ProjectState, run: Any, data: pd.DataFrame | None, tables: Any) -> bool:
    """Whether the user's answers of now still admit the time order of a chart already computed: the rule of a chart
    asked now (`_order_fact`), on the run's own arguments and input (its summary table, or the dataset). The commit
    asks it after a new answer on the time order (user decision of 26 November). Without the data (a write made
    outside the turn) the rule reads the answers on the columns only, as `_order_fact` does."""
    entry = tables.get(run.input_ref) if tables is not None and run.input_kind == "summary_table" else None
    source = entry if entry is not None and entry.meta and "spec" in entry.meta else None
    frame = source.frame if source is not None else data
    arguments = run.arguments
    origin = _period_origin(arguments, source, data)
    fact = _order_fact(state, arguments, _structure_columns("time_order", arguments), state.dataset_revision, frame,
                       origin)
    return fact is not None and fact.value


def _structure_gate(state: ProjectState, proposal: Proposal, entry: ManifestEntry, arguments: dict[str, Any],
                    revision: str | None, said: bool, limits: list[str],
                    data: pd.DataFrame | None, origin: tuple[str, str] | None = None) -> dict[str, tuple[str, str]]:
    """The confirmations on the structure hold only when the user gave them: a boolean of the call counts for nothing.
    A test between groups the user named in their own words runs, with the limit that independence is assumed; one
    proposed by the model asks once. The true confirmations (pairs, subgroups, exposure, order) stay the user's."""
    links: dict[str, tuple[str, str]] = {}
    if entry.independent_groups:
        columns = tuple(arguments[name] for name in GROUP_COLUMNS if arguments.get(name) is not None)
        fact = structure_fact(state, "pairing", columns, revision, proposal.question_ref)
        if fact is None and said:
            limits.append(INDEPENDENCE_ASSUMED)
        elif fact is None:
            raise _ask_once(state, "structure_unknown", "Are the groups made of different units, or of the same units "
                                                        "measured twice?", "pairing", columns, revision,
                            question=QUESTIONS["independent_groups"], yes_value=False)
        elif fact.value:
            raise _deny("paired_structure", "The measures are paired: a test for independent groups does not apply.")
        else:
            links["pairing"] = (fact.id, "1")
    for kind in entry.structure:
        columns = _structure_columns(kind, arguments)
        fact = (_order_fact(state, arguments, columns, revision, data, origin) if kind == "time_order" else
                structure_fact(state, kind, columns, revision))
        if fact is None:
            # the question on a period column says what it asks: its periods in sequence (user decision of 26 Nov.)
            question = (PERIOD_QUESTIONS[origin[1]].format(column=origin[0]) if kind == "time_order" and origin
                        else QUESTIONS[kind])
            raise _ask_once(state, f"{kind}_unconfirmed", _CONFIRMATION_QUESTION[kind], kind, columns, revision, kind,
                            question=question, yes_value=True)
        if not fact.value:
            raise _deny(_REFUSAL[kind][0], _REFUSAL[kind][1], kind)
        links[COMPONENT_OF_STRUCTURE[kind]] = (fact.id, "1")
    return links


_CONFIRMATION_QUESTION = {
    "pairing": "Is each row the same unit measured twice?",
    "rational_subgroups": "Are the subgroups rational, with variation only within the subgroup?",
    "constant_exposure": "Does each unit have the same defect opportunity?",
    "time_order": "Is this the real time order of the observations? A date column alone does not confirm it.",
}
# The questions of the application on the structure, each answered with Yes/No (user decision of 3 November).
QUESTIONS = {
    "independent_groups": "Are the groups made of different units, never the same units measured twice?",
    "independent_counts": "Are the two samples made of different units, never the same units observed twice?",
    "pairing": "Is each row the same unit measured twice?",
    "rational_subgroups": "Are the subgroups rational, with variation only within each subgroup?",
    "constant_exposure": "Does each unit have the same opportunity for defects?",
    "time_order": "Is this the real time order of the observations?",
}
# The question on the time order of a period column, which names the date column of the file it is computed from in
# the sentence: it asks about the periods in sequence, not about the rows (user decision of 26 November).
PERIOD_QUESTIONS = {
    "date": "Are the days of {column}, taken in sequence, the real time order of the samples?",
    "week_start": "Are the weeks of {column}, taken in sequence, the real time order of the samples?",
    "month_start": "Are the months of {column}, taken in sequence, the real time order of the samples?",
    "hour_start": "Are the hours of {column}, taken in sequence, the real time order of the samples?",
}
_REFUSAL = {
    "pairing": ("not_paired", "The rows are not pairs: a paired test does not apply."),
    "rational_subgroups": ("subgroups_not_rational", "The subgroups are not rational: this chart does not apply."),
    "constant_exposure": ("variable_exposure", "With variable exposure the C chart is not compatible and the u chart "
                                               "is not available here; nothing is used in its place."),
    "time_order": ("order_not_chronological", "The declared order is not chronological: a control chart cannot be "
                                              "built on it."),
}


def _structure_columns(kind: str, arguments: dict[str, Any]) -> tuple[str, ...]:
    if kind == "pairing":
        return (arguments["before_col"], arguments["after_col"])
    if kind == "rational_subgroups":
        return (arguments["subgroup_col"],)
    if kind == "constant_exposure":
        return (arguments["count_col"],)
    return (arguments["order_col"],) if arguments.get("order_mode") == "column" else ()


def _specification_gate(state: ProjectState, arguments: dict[str, Any]) -> tuple[str, str]:
    """A capability runs on limits the user declared: never on limits read from the data or an older revision."""
    declared = [item for item in current_requirements(state)
                if item.kind == "specification" and item.column == arguments["value_col"]]
    if not declared:
        raise _ask("specification_not_declared", "The specification limits have to be declared by the user.", "usl")
    for item in declared:
        if item.lsl == arguments.get("lsl") and item.usl == arguments.get("usl"):
            return item.id, str(item.revision)
    raise _deny("stale_specification", "The limits of the call are not the current declared specification.", "usl")


def _few_events(counts: list[tuple[int, int]]) -> bool:
    return any(min(events, total - events) < MIN_EVENTS for events, total in counts)


def _approximation_gate(entry: ManifestEntry, arguments: dict[str, Any], data: pd.DataFrame | None,
                        exploratory: bool) -> tuple[str, ...]:
    """Few events: no inferential decision from the normal approximation. A caution does not repair it; only an
    exploration the user asked for runs, and it concludes nothing."""
    if entry.role != "proportion":
        return ()
    if entry.input_kind == "count_input":
        counts = [(arguments["successes_a"], arguments["nobs_a"]), (arguments["successes_b"], arguments["nobs_b"])] \
            if "successes_a" in arguments else [(arguments["successes"], arguments["nobs"])]
    elif "group_col" in arguments:
        counts = [outcome_counts(data, arguments["outcome_col"], arguments["success_value"], arguments["group_col"],
                                 arguments[name]) for name in ("group_a", "group_b")]
    else:
        counts = [outcome_counts(data, arguments["outcome_col"], arguments["success_value"])]
    if not _few_events(counts):
        return ()
    if not exploratory:
        raise _deny("approximation_inadequate", "Fewer than 5 events or non-events: the normal approximation does not "
                                                "support a decision, and no exact test is available here.")
    return ("Exploratory calculation only: the normal approximation is inadequate and the p-value supports no "
            "decision.",)


def _doe_gate(state: ProjectState, arguments: dict[str, Any], revision: str | None, user_said: bool,
              limits: list[str]) -> str | None:
    """The analysis reads what was really carried out; a saturated model is not reduced just to obtain p-values.
    The question on the runs carried out is asked only when the project generated a plan for these factors; without a
    plan the file with the response is enough, with the limit that the runs are not reconciled with a plan."""
    response, factors = arguments["response_col"], set(arguments["factor_cols"])
    execution = next((item for item in reversed(state.experiment_executions) if item.dataset_revision == revision
                      and item.response_col == response and factors <= set(item.factor_cols)), None)
    planned = any(factors <= {factor.name for factor in plan.factors} for plan in state.experiment_plans)
    if execution is None and planned:
        raise _ask("experiment_execution_missing", "Which runs of the plan were really carried out, with which "
                                                   "responses and deviations? They come before the analysis.",
                   "response_col")
    if execution is None:
        limits.append(RUNS_NOT_RECONCILED)
    if arguments.get("include_interactions") is False and not user_said and any(
            run.capability_id == "doe_linear_model" and run.status == "succeeded" and run.input_revision == revision
            and run.arguments["response_col"] == response and set(run.arguments["factor_cols"]) == factors
            and run.native.metrics.get("saturated_or_no_error_df") for run in state.runs):
        raise _deny("opportunistic_reduction", "Removing terms from a saturated model only to obtain p-values is not "
                                               "allowed: a different model needs a reason stated by the user.")
    return execution.id if execution is not None else None


def _interaction_gate(arguments: dict[str, Any], data: pd.DataFrame, user_said: bool) -> None:
    if arguments.get("include_interaction") is not False or user_said:
        return
    frame = data[[arguments["response_col"], arguments["factor_a"], arguments["factor_b"]]].dropna()
    groups = frame.groupby([arguments["factor_a"], arguments["factor_b"]]).size()
    cells = frame[arguments["factor_a"]].nunique() * frame[arguments["factor_b"]].nunique()
    if len(groups) < cells:
        raise _deny("interaction_removed_to_pass", "Removing the interaction changes the question: with empty cells it "
                                                   "is not a technical fix and needs a reason stated by the user.")


def _dependencies(state: ProjectState, entry: ManifestEntry, columns: list[str], revision: str | None,
                  links: dict[str, tuple[str, str]], arguments: dict[str, Any]) -> tuple[Dependency, ...]:
    pairs: dict[str, list[tuple[str, str]]] = {"measurement": [("process", "1")], "configuration": [("process", "1")],
                                               "protocol": [(MANIFEST_VERSION, "1")], "values": [("dataset", str(revision))]}
    pairs["definition"] = [(item.id, str(item.definition_revision)) for item in state.ctqs
                           if not columns or item.column in columns]  # no column named: all the columns are read
    pairs["grouping"] = [(str(arguments[name]), "1") for name in ("group_col", "factor_a", "factor_b")
                         if arguments.get(name) is not None]
    pairs["classification"] = [(str(arguments[name]), "1") for name in ("outcome_col", "defective_col")
                               if arguments.get(name) is not None]
    for component, link in links.items():
        pairs[component] = [link]
    return tuple(Dependency(component=name, ref=ref, revision=item) for name in sorted({*entry.depends_on, *links})
                 for ref, item in pairs.get(name, []))


def _call(capability_id: str, arguments: dict[str, Any], scope: tuple[str, ...] | list[str], call_id: str,
          source: str | None = None) -> tuple[Any, dict]:
    args = {**arguments, "_execute": True, **({"columns": list(scope)} if scope else {}),
            **({summary_table.FIELD: source} if source else {})}
    plan, step_arguments, _ = calls_to_plan([{"name": capability_id, "args": args, "id": call_id}], [capability_id])
    return plan, step_arguments


def _suitability_gate(capability_id: str, arguments: dict[str, Any], scope: list[str], data: pd.DataFrame) -> list[str]:
    """The shared methodological gate, asked before the run: an unsuitable variable is a refusal, not a failed run."""
    plan, _ = _call(capability_id, arguments, scope, "admission")
    gate = assess_suitability_node({"plan": plan, "interpretation": {}}, data)
    errors = gate.get("validation_errors", [])
    if errors:
        raise _deny("unsuitable_variable", errors[0]["message"], errors[0].get("field"))
    return [item["message"] for item in gate.get("validation_warnings", [])]


def _verdict(entry: ManifestEntry, mode: str, proposal: Proposal) -> Outcome:
    if entry.role in ROLES_WITHOUT_CONCLUSIONS:
        return "ALLOW_DESCRIPTIVE"
    if mode == "BASE" and proposal.conditions_assessed and not proposal.exploratory:
        return "ALLOW_SUPPORTED"
    return "ALLOW_CONDITIONAL"


def _guided_doe_gate(state: ProjectState, arguments: dict[str, Any], snapshot: Any, doe_source: Any,
                     revision: str | None) -> str:
    """The guided path (decision 2 of 18 November, risk R3): an analysis of an experiment reads only data the user
    supplied or confirmed for it, in the dataset or in a table apart; never columns that only have the same names."""
    from src.agent.dmaic_flow.guide_events import doe_admissible
    from src.agent.dmaic_flow.guide_texts import DOE_DATA_HOW

    ref = doe_source.ref if doe_source is not None else "dataset"
    source_revision = doe_source.revision if doe_source is not None else revision
    factors = tuple(str(item) for item in arguments["factor_cols"])
    verdict = doe_admissible(state, snapshot, str(arguments["response_col"]), factors, ref, source_revision)
    if not verdict.accepted:
        raise _ask("experiment_data_needed", DOE_DATA_HOW, "response_col", doe_code=verdict.code)
    source = next(item for item in reversed(state.sources) if item.role == "doe_response" and item.ref == ref
                  and item.revision == source_revision)
    return source.design_ref


def _admit(state: ProjectState, proposal: Proposal, message: str, data: pd.DataFrame | None, dataset_name: str,
           tables: Any, description_only: bool = False, guide_snapshot: Any = None) -> dict[str, Any]:
    capability, entry = get_capability(proposal.capability_id), MANIFEST.get(proposal.capability_id)
    if capability is None or entry is None:
        raise _deny("capability_not_available", "This application has no such analysis.", return_to_candidates=True)
    if proposal.measurement_system and entry.role not in NO_SUBSTITUTE_ROLES:
        raise _deny("measurement_system_unavailable", "A measurement system analysis (gage R&R) is not available here "
                                                      "and no other analysis replaces it; a study done elsewhere can "
                                                      "be registered as an external result.", return_to_candidates=True)
    said = quoted_request(proposal.user_words, message) is not None
    limits: list[str] = list(entry.limits)
    dataset = data  # the project's dataset, also when a summary table or a DOE table becomes the input
    arguments = dict(proposal.arguments)
    summary, clicked = arguments.pop(summary_table.FIELD, None), arguments.pop(summary_table.LABEL_FIELD, None)
    summary = None if summary_table.absent(summary) else summary
    projects = CAPABILITY_OPERATION[capability.id] in PROJECTION_OPERATIONS
    scope = arguments.pop("columns", []) if projects else []
    outside = set(arguments) - {spec.name for spec in capability.parameters}
    if outside:
        raise _deny("parameter_outside_manifest", "Parameters outside the contract: " + ", ".join(sorted(map(str, outside))),
                    sorted(map(str, outside))[0], return_to_candidates=True)
    # A request the model wrote (ask_user) is a question to the user: it stops neither a calculation the user names
    # (3 November) nor the model's own proposal (4 November); the application's questions stop work in their gates.
    _input_kind_gate(proposal, entry, data)
    counts = None
    if entry.input_kind == "count_input":
        arguments, counts = _count_arguments(state, proposal, entry, arguments, said, limits)
    frame = data if capability.dataset_required else None
    revision = dataset_fingerprint(data, dataset_name) if capability.dataset_required else None
    warnings: list[str] = []
    source = None
    if capability.dataset_required:
        if revision != state.dataset_revision:
            raise _deny("dataset_not_aligned", "The project was not told about these data: nothing can run on them yet.")
        if summary is not None:
            # from here on the summary table is the input (its rows, its revision); the confirmations of the structure
            # and the dependencies stay on the project's dataset, from which the table is computed
            source = _summary_source(capability.id, summary, clicked, data, dataset_name, tables)
            data = frame = source.frame
            arguments, scope, used = summary_table.renamed(capability, arguments, list(scope), source)
            if used:
                limits.append(summary_table.renamed_sentence(used))
    elif summary is not None:
        raise _deny("contract_violated", "This analysis does not read a dataset or a summary table.", summary_table.FIELD)
    doe_source = None
    if proposal.doe_table is not None:  # the experiment's own table: the analysis dataset stays as it is
        if entry.role != "doe_analysis" or summary is not None:
            raise _deny("contract_violated", "Only an analysis of an experiment reads a DOE table.", "_doe_table")
        doe_source = tables.get(proposal.doe_table) if tables is not None else None
        if doe_source is None or doe_source.kind != "doe":
            raise _deny("doe_table_unknown", "No DOE table with this reference in the session.", "_doe_table")
        data = frame = doe_source.frame
    if capability.dataset_required:
        contract = check_dataset_contract(capability, data)
        if contract.errors:
            raise _deny("dataset_contract", contract.errors[0].message)
        warnings += [issue.message for issue in contract.warnings]
        unknown = [str(item) for item in scope if item not in data.columns]
        if unknown:
            raise _deny("column_not_in_dataset", "Columns not in the dataset: " + ", ".join(unknown), "columns")

    probe = {**arguments, **{name: True for name in CONFIRMATIONS if name in {s.name for s in capability.parameters}}}
    resolution = resolve_parameters(capability, probe, frame, tables)
    first = next(iter(resolution.issues), None)
    if first is not None and first.code in ASK_CODES:
        raise _ask("information_missing", first.message, first.field, valid_values=resolution.collected)
    if first is not None:
        raise _deny("contract_violated", first.message, first.field)
    resolved = resolution.approved
    if capability.table_kind:
        entry_table = tables.get(resolved.get("table_ref")) if tables is not None else None
        problems = capability.table_checks(entry_table).errors if entry_table is not None else []
        if problems:
            raise _deny("table_contract", problems[0].message, "table_ref")
    described = proposal.adoption and description_only
    origin = _period_origin(resolved, source, dataset) if capability.dataset_required else None
    links = {} if described else _structure_gate(state, proposal, entry, resolved, revision, said, limits, frame,
                                                 origin)
    if described:
        limits.append(STRUCTURE_PENDING)
    if capability.dataset_required:
        warnings += _suitability_gate(capability.id, resolved, scope, data)

    if capability.id == "normal_capability":
        links["specification"] = _specification_gate(state, resolved)
    if resolved.get("equal_var") is True and not said:
        raise _ask("pooled_assumption_not_declared", "Equal variances are an assumption: the user has to state it.",
                   "equal_var")
    if capability.id == "two_way_anova":
        _interaction_gate(resolved, data, said)
    linear_response = any(spec.name == "y_col" and spec.kind == "numeric_column" for spec in capability.parameters)
    if entry.role == "regression" and linear_response and not said and data[resolved["y_col"]].nunique(dropna=True) == 2:
        raise _deny("binary_response", "Choose logistic regression for the binary response unless the user explicitly asks "
                                       "for a linear model.", "y_col")
    limits += _approximation_gate(entry, resolved, data, proposal.exploratory and said)
    if entry.role == "doe_analysis" and guide_snapshot is not None:
        execution = _guided_doe_gate(state, resolved, guide_snapshot, doe_source, revision)
        _doe_gate(state, resolved, revision, said, [])  # the saturated model is never reduced to obtain p-values
        links["design"] = (execution, "1")
    elif entry.role == "doe_analysis":
        execution = _doe_gate(state, resolved, revision, said, limits)
        if execution is not None:
            links["design"] = (execution, "1")
    if counts is not None:
        links["counts"] = (counts.id, str(counts.revision))
    if capability.table_kind:
        links["weights"] = (str(resolved.get("table_ref")), tables.get(resolved.get("table_ref")).revision)

    columns = _columns_used(capability, resolved) + [str(item) for item in scope]
    mode = protocol_mode(entry, resolved, data)
    key_revision = (source.revision if source is not None else doe_source.revision if doe_source is not None else
                    revision if capability.dataset_required else
                    links["weights"][1] if capability.table_kind else
                    f"{counts.id}:{counts.revision}" if counts is not None else None)
    key = reuse_key(capability.id, key_revision, resolved, scope)
    depends_on = _dependencies(state, entry, columns, revision, links, resolved)
    reused = reusable_run(state, key, depends_on)
    ceiling = (EXPLORATORY_CEILING if proposal.exploratory else
               tuple(item for item in DESCRIPTION_CEILING if item in entry.claims) if described else entry.claims)
    return {
        "outcome": "ALLOW_DESCRIPTIVE" if described else _verdict(entry, mode, proposal), "protocol_mode": mode,
        "arguments": resolved, "adopted_only": proposal.adoption,
        "scope_columns": tuple(scope),
        "input_kind": ("summary_table" if source is not None else "structured_table" if doe_source is not None
                       else entry.input_kind),
        "input_revision": key_revision,
        "input_ref": (source.ref if source is not None else doe_source.ref if doe_source is not None
                      else counts.id if counts is not None else resolved.get("table_ref")),
        "conclusion_ceiling": tuple(item for item in ceiling if item in entry.claims), "limits": tuple(limits),
        "warnings": tuple([*warnings, *(issue.message for issue in resolution.warnings)]),
        "needs_button": mode == "ASSISTITO" and not said and not proposal.adoption,
        "exploratory": proposal.exploratory,
        "depends_on": depends_on, "reuse_key": key,
        "reusable_run": reused.id if reused is not None else None,
    }


def _summary_source(capability_id: str, summary: Any, clicked: Any, data: pd.DataFrame, dataset_name: str, tables: Any):
    """The summary table a call names, built from the aligned dataset or reused; a question or a refusal otherwise."""
    if capability_id in summary_table.REFUSED:
        raise _deny("summary_table_refused", summary_table.REFUSED[capability_id], summary_table.FIELD)
    try:
        parsed = summary_table.parse(summary)
        if clicked is not None:
            parsed = summary_table.parse(summary_table.clicked(parsed, clicked))
    except ValueError as exc:
        raise _deny("contract_violated", str(exc), summary_table.FIELD) from exc
    source, issues, _ = summary_table.resolve(parsed, data, dataset_name, tables)
    if issues:
        first = issues[0]
        if first.code in ASK_CODES:
            raise _ask("information_missing", first.message, first.field)
        raise _deny("contract_violated", first.message, first.field)
    return source


def admit(state: ProjectState, proposal: Proposal, *, message: str = "", data: pd.DataFrame | None = None,
          dataset_name: str = "dataset", tables: Any = None, description_only: bool = False,
          guide_snapshot: Any = None) -> AdmissionRecord:
    """Judge one proposed action on the current state. Nothing is executed or written here. With `guide_snapshot`
    (the guided path of the project mode) an analysis of an experiment reads only the data the user gave for it."""
    base = {"id": uuid4().hex, "state_revision": state.revision, "capability_id": proposal.capability_id,
            "question_ref": proposal.question_ref}
    try:
        return AdmissionRecord(**base, **_admit(state, proposal, message, data, dataset_name, tables, description_only,
                                                guide_snapshot))
    except _Stop as stop:
        return AdmissionRecord(**base, outcome=stop.outcome, reasons=(stop.reason,), **stop.extra)


STRUCTURE_CODES = frozenset({"structure_unknown", "pairing_unconfirmed", "rational_subgroups_unconfirmed",
                             "constant_exposure_unconfirmed", "time_order_unconfirmed"})


def admit_existing(state: ProjectState, proposal: Proposal, *, message: str = "", data: pd.DataFrame | None = None,
                   dataset_name: str = "dataset", tables: Any = None, guide_snapshot: Any = None) -> AdmissionRecord:
    """A result computed in the conversation enters the project only through the admission, like a new calculation
    (user decision of 30 October). When only a confirmation of the structure is missing it enters as a description,
    until the user gives it; every other refusal keeps it out."""
    proposal = proposal.model_copy(update={"adoption": True})
    record = admit(state, proposal, message=message, data=data, dataset_name=dataset_name, tables=tables,
                   guide_snapshot=guide_snapshot)
    if record.outcome == "NEED_INFORMATION" and record.reasons[0].code in STRUCTURE_CODES:
        return admit(state, proposal, message=message, data=data, dataset_name=dataset_name, tables=tables,
                     description_only=True, guide_snapshot=guide_snapshot)
    return record


def execute_admitted(record: AdmissionRecord, data: pd.DataFrame | None, dataset_name: str, evidence, tables, artifacts,
                     *, clicked: bool = False) -> dict:
    """The only way from the project mode to the executors: one admitted call through the shared gates."""
    if record.outcome not in ALLOWED:
        raise ValueError("This action was not admitted.")
    if record.adopted_only:
        raise ValueError("A result already computed is recorded, never executed again.")
    if record.needs_button and not clicked:
        raise ValueError("An assisted method runs only after the button.")
    if record.input_kind == "dataset" and dataset_fingerprint(data, dataset_name) != record.input_revision:
        raise ValueError("The data changed after the admission.")
    source = record.input_ref if record.input_kind == "summary_table" else None
    if source is not None and (tables is None or tables.get(source) is None
                               or tables.get(source).revision != record.input_revision):
        raise ValueError("The data changed after the admission.")
    if record.input_kind == "structured_table" and MANIFEST[record.capability_id].role == "doe_analysis":
        table = tables.get(record.input_ref) if tables is not None else None
        if table is None or table.revision != record.input_revision:
            raise ValueError("The data changed after the admission.")
        data, dataset_name = table.frame, table.ref  # the experiment's table is the input; the dataset stays as it is
    plan, step_arguments = _call(record.capability_id, record.arguments, record.scope_columns, record.id, source)
    work = {"user_request": "", "interpretation": {}, "plan": plan, "step_arguments": step_arguments,
            "dataset_fingerprint": dataset_fingerprint(data, dataset_name) if data is not None else None,
            "status": WorkflowStatus.OK}
    execute_batch(work, data, dataset_name, evidence, tables, artifacts)
    return work

