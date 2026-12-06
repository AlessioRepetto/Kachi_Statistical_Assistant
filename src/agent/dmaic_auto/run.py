"""Execution, register and reading of the actions of the cycle (08 §4; 06 §2, §4, §5.2; file 17, step B). Every item
passes alone through `calls_to_plan` and `execute_batch`, the single path with all the shared gates (the work dict of
`dmaic_flow/admission.py`, copied). Done = status OK and a validated result; not possible = a rule of 06 or a
refusal of the gates, with its message as the reason. No second attempt. The cycle itself is in `choice.py`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import pandas as pd
from scipy import stats

from src.agent.artifacts import ArtifactStore
from src.agent.conversation import calculation_key
from src.agent.conversation_tools import calls_to_plan, execute_batch
from src.agent.dmaic_auto.sheet import Sheet
from src.agent.dmaic_auto.worklist import PERIOD_PARTS, Item, WorkList
from src.agent.evidence import EvidenceStore
from src.agent.schemas import WorkflowStatus
from src.agent.validation import dataset_fingerprint

ALPHA = 0.05  # 06 §5.2: the person's comparison at 5%; the others at 5% divided by the tests run on the causes
TESTED = ("comparison", "cause", "period")  # the items read as tests (06 §5.2; file 16 §5.1)
COUNTED = ("cause", "period")  # the tests that divide the threshold (user decision 8 of file 16)
FULL_ENDINGS = ("define", "closed", "delivered", "technical")  # full deliveries (file 17, step B; decision 3 of §4)
PARTIAL_ENDINGS = ("stopped", "refusals", "unavailable")  # partial deliveries (file 16 §5.1 §§5, 7; decision 4 of §4)


@dataclass
class Closed:
    item: Item
    done: bool
    result: dict | None = None
    reason: str = ""  # the rule key (worklist) or the message of the shared gates
    keys: list = field(default_factory=list)  # evidence keys, artifact ids and calculation keys of the session
    artifacts: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    selection: dict | None = None  # «distinguish»: the method, its steps and the reading of every candidate column
    chosen_in: int | None = None  # the model's choice call that chose it; None for the profile and the final charts


@dataclass
class Choice:
    """A choice call of the model (file 17, step B): what it had received and what it decided."""
    stage: str
    received: int  # the closed actions the model had received: `len(project.closed)` when the call was made
    decision: str | None  # "run", "advance", "close", "deliver"; None when the answer could not be read
    actions: list = field(default_factory=list)
    reason: str = ""
    refused: str | None = None  # key of `texts.REFUSED`
    arguments: dict | None = None  # the structured arguments read from the answer, as given (file 18, point 12)
    notice: dict | None = None  # the detailed notice of a refusal (file 18, point 11; file 20 §4)
    parser_error: str | None = None  # the structured parser did not read the answer (file 20 §5): its error
    emptied: list = field(default_factory=list)  # the model's texts emptied by the checks (file 13; file 20 §3)


@dataclass
class Outcome:
    item: Item
    result: dict
    p: float
    threshold: float
    outcome: str  # supported, contradicted, not_confirmed
    exploratory: bool = False  # user decision 9 of file 16 (5.1 §7): see `exploratory`
    provisional: bool = False  # read during the cycle: the threshold can still change

    column = property(lambda self: self.item.column)
    kind = property(lambda self: self.item.kind)
    tool = property(lambda self: self.item.tool)


def columns_of(args: dict, data: pd.DataFrame) -> list[str]:
    """The columns of the table an item's arguments name, in the order of the table."""
    named = {x for v in args.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)}
    return [c for c in data.columns if c in named]


def identity(item: Item, data: pd.DataFrame, name: str = "dataset") -> tuple:
    """The identity of a calculation (file 17, step A): the fingerprint of the data it reads (the columns its arguments
    name, the whole table without them), the tool and the arguments passed to the gates, column selection included
    (`calculation_key`). An item closed by a rule of 06, or the reading of a result, has no calculation: its key and
    its reason identify it, also when its tool is named (the c chart of a stream with too few defects: two such charts
    are not the same calculation)."""
    if item.tool is None or item.not_possible:
        return ("no calculation", item.key, item.not_possible)
    used = columns_of(item.args, data)
    return (dataset_fingerprint(data[used] if used else data, name), *calculation_key(item.tool, item.args))


@dataclass
class Project:
    sheet: Sheet
    worklist: WorkList
    closed: list[Closed] = field(default_factory=list)
    stop: str | None = None  # the work ended in Measure: "no_values", "pairs_rows" or "inadequate"
    outcomes: list[Outcome] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    data: pd.DataFrame | None = None  # the data the work runs on (period columns, numbered subgroups)
    read: bool = False  # the tests read at the end: the charts of the supported columns are pending
    choices: list[Choice] = field(default_factory=list)  # the model's choice calls, in order (file 17, step B)
    stage: str = "define"
    name: str = "dataset"
    ids: list[tuple] = field(default_factory=list)  # the identity of each closed action, as `menu.State.ids`
    budget: int = 0  # the choice calls admitted (`choice.BUDGET`, provisional: decision 1 of file 17 §4)
    used: int = 0  # the choice calls made
    refusals: int = 0  # refused groups in a row (file 16 §5.1 §7)
    ending: str | None = None  # one of FULL_ENDINGS or PARTIAL_ENDINGS
    pending: list = field(default_factory=list)  # (Item, chosen_in) still to run, in order
    held: list = field(default_factory=list)  # (Item, chosen_in) chosen, not run at once: charts of a supported test,
    # second ways of a refused chart (06 §§4.2, 5.1)
    notice: dict | None = None  # why the previous choice was refused, per action, given to the next call

    @property
    def queue(self) -> list:
        """What the page's Stop button reads (`pages/15_AI_Assistant.py`): not empty while the work is not over (as
        `choice.due`): the pending items, otherwise the marker of what is due."""
        from src.agent.dmaic_auto.choice import due  # choice imports this module: read at call time
        found = due(self)
        return [] if found is None else ([i for i, _ in self.pending] or [found])

    def found(self, item: Item) -> Closed | None:
        """File 17 §5, note for step B: a result looked for by the identity of its calculation, not by kind, because
        the same calculation made by another action is the same result; on changed data it is not found."""
        if self.data is None:
            return None
        key = identity(item, self.data, self.name)
        return next((c for c, i in zip(self.closed, self.ids) if c.done and i == key), None)


def run_item(item: Item, data: pd.DataFrame, name: str, evidence, artifacts) -> Closed:
    """One item through the single path to the calculations; never retried. The candidate columns of a multiple
    regression go through the formal method of `select`."""
    if item.not_possible:
        return Closed(item, False, reason=item.not_possible)
    if item.kind == "multiple":
        return select(item, data, name, evidence, artifacts)
    return _call(item, data, name, evidence, artifacts)


def _call(item: Item, data: pd.DataFrame, name: str, evidence, artifacts) -> Closed:
    try:
        plan, step_args, _ = calls_to_plan([{"name": item.tool, "args": {**item.args, "_execute": True},
                                              "id": "c1"}], [item.tool])
    except ValueError as error:
        return Closed(item, False, reason=str(error))
    work = {"user_request": "", "interpretation": {}, "plan": plan, "step_arguments": step_args,
            "dataset_fingerprint": dataset_fingerprint(data, name), "status": WorkflowStatus.OK}
    execute_batch(work, data, name, evidence, None, artifacts)
    if work.get("status") == WorkflowStatus.OK and work.get("tool_result"):
        return Closed(item, True, result=work["tool_result"], keys=list(work.get("evidence_keys", {}).values()),
                      artifacts=list(work.get("artifact_ids", {}).values()),
                      calls=[calculation_key(e["capability_id"], e["arguments"]) for e in work.get("evidence", [])])
    issues = work.get("validation_errors") or work.get("errors") or []
    reason = "; ".join(str(i.get("message") if isinstance(i, dict) else i) for i in issues)
    return Closed(item, False, reason=reason or str(work.get("message") or work.get("status")))


def rows(result: dict | None, table: str) -> list[dict]:
    return ((result or {}).get("tables_as_records") or {}).get(table) or []


def metrics(result: dict | None) -> dict:
    return (result or {}).get("key_metrics") or {}


def coefficient(item: Item, result: dict) -> dict:
    """08 §4: slope and p-value of a regression from the `coefficients` row with `term == x_col`."""
    return next(r for r in rows(result, "coefficients") if r["term"] == item.args["x_col"])


def group_stats(item: Item, result: dict) -> tuple[float, float] | None:
    """The statistic of group a and of group b (08 §4: only these fields; ranks: the medians, a starting value)."""
    m = metrics(result)
    for a, b in (("proportion_a", "proportion_b"), ("mean_a", "mean_b"), ("median_a", "median_b")):
        if a in m and b in m:
            return m[a], m[b]
    return None


def no_direction(item: Item, result: dict) -> bool:
    """06 §5.2: a rank test whose medians show no direction (equal medians of the two groups, median difference after
    minus before 0): the test says that the values differ, not which way."""
    if item.tool == "wilcoxon_test":
        return metrics(result).get("median_difference_after_minus_before") == 0
    if item.tool == "mann_whitney_test":
        a, b = group_stats(item, result)
        return a == b
    return False


def tukey_pairs(result: dict, threshold: float) -> list[dict]:
    """Decision 2: the ANOVA's Tukey pairs below the threshold (`meandiff` = mean of group2 − group1)."""
    return [r for r in rows(result, "tukey_table") if r["p-adj"] < threshold]


def term(result: dict | None, column: str) -> dict | None:
    """The coefficient row of a column in a multiple regression: the column itself, or its only encoded level (a
    column of a pair of groups; `encoding` of the tool)."""
    encoded = next((r["encoded_columns"] for r in rows(result, "encoding") if r["variable"] == column), [column])
    return next((r for r in rows(result, "coefficients") if r["term"] == encoded[0]), None) if len(encoded) == 1 \
        else None


def terms(result: dict | None, column: str) -> list[dict]:
    """The coefficient rows of all the terms of a column in a multiple regression: its encoded columns (`encoding` of
    the tool, groups against the reference group), or its own row for a numeric column."""
    encoded = next((r["encoded_columns"] for r in rows(result, "encoding") if r["variable"] == column), [column])
    found = {r["term"]: r for r in rows(result, "coefficients")}
    return [found[t] for t in encoded if t in found]


def partial_f(big: Closed, small: Closed | None) -> float | None:
    """The p-value of the partial F test of the terms a bigger model adds to a smaller one fitted on the same rows,
    from the tool's own outputs: q = p_big − p_small, df = n − p_big − 1, F = ((R²_big − R²_small) / q) /
    ((1 − R²_big) / df). Without a smaller model the intercept alone (R² 0, no term). A model refused, other rows, or
    nothing to test: None."""
    if not big.done or (small is not None and not small.done):
        return None
    m = metrics(big.result)
    s = metrics(small.result) if small is not None else {"n": m.get("n"), "n_predictors_after_encoding": 0,
                                                          "r_squared": 0.0}
    n, p_big, r2 = m.get("n"), m.get("n_predictors_after_encoding"), m.get("r_squared")
    if None in (n, p_big, r2, s.get("r_squared")) or s.get("n") != n:
        return None
    q, df = p_big - s["n_predictors_after_encoding"], n - p_big - 1
    if q < 1 or df < 1 or r2 >= 1:
        return None
    return float(stats.f.sf(max(((r2 - s["r_squared"]) / q) / ((1 - r2) / df), 0.0), q, df))


def estimable(closed: Closed) -> bool:
    """File 17 §4, decision 4 (b): the tool estimates the full model with its residuals read and every VIF computed."""
    m, vif = metrics(closed.result), rows(closed.result, "vif")
    return (closed.done and m.get("residual_bend") is not None and m.get("residual_fan") is not None and bool(vif)
            and all(r["vif"] is not None and math.isfinite(r["vif"]) for r in vif))


def select(item: Item, data: pd.DataFrame, name: str, evidence, artifacts) -> Closed:
    """Correction 8 of file 15, «distinguish competing explanations»: the candidate columns chosen by the model, then
    the formal method of file 17 §4. Every model goes through the shared gates (`_call`); the intermediate models
    stay out of the session's results, the final model goes in.

    PROVISIONAL CRITERION (user decision of 2 December 2026, file 17 §4): it will be changed later. The full model when
    the tool estimates it with its residuals read and every VIF computed (`estimable`); otherwise forward selection:
    at each step the candidate with the lowest p-value in the model with the columns already in enters, if it is below
    5% divided by the number of candidate columns; every coefficient is estimated again and the residuals are read
    again; it stops when no column passes. Reading of each column in the final model, at the same threshold: holds,
    does not hold, or not separable from another (it holds alone and not together with it).

    The p-value of a column is the p-value of the partial F test of all its terms (`partial_f`): the model with the
    column against the same model without it, both fitted on the same rows (those complete for the measure and the
    columns of the bigger model); the smaller model goes through the shared gates on that row subset of the table.
    Exception to "no new calculation in the package" decided by the user on 2 December 2026, limited to this test; for
    a column with one term it gives the same p-value as the t test of its coefficient (F = t²); method of the
    application, not of the course material (03b §8.1 declares no protocol for nominal columns)."""
    y, names = item.args["y_col"], list(item.args["x_cols"])
    threshold = ALPHA / len(names)
    originals = (item.column or "").split(",")
    sources = dict(zip(names, originals)) if len(originals) == len(names) else {c: c for c in names}
    fits: dict = {}

    def complete(columns: list[str]) -> pd.Series:
        return data[[y, *columns]].notna().all(axis=1)

    def fit(columns: list[str], on: pd.Series | None = None, stores=None) -> Closed:
        used = data if on is None or bool(on.all()) else data.loc[on]
        key = (tuple(columns), None if used is data else on.to_numpy().tobytes())
        if stores is None and key in fits:
            return fits[key]
        model = Item("analyze", "fit", ",".join(columns), item.tool, {"y_col": y, "x_cols": list(columns),
                                                                      "alpha": ALPHA})
        closed = _call(model, used, name, *(stores or (EvidenceStore(), ArtifactStore())))
        if stores is None:
            fits[key] = closed
        return closed

    def p_value(c: str, others: list[str], big: Closed | None = None) -> float | None:
        """Column c given the others: the model with c against the others alone, on the rows of the bigger model."""
        big = fit(others + [c]) if big is None else big
        return partial_f(big, fit(others, complete(others + [c])) if others else None)

    def residuals(closed: Closed) -> dict:
        m = metrics(closed.result)
        return {"residual_bend": m.get("residual_bend"), "residual_fan": m.get("residual_fan"),
                "beyond_2_sd": m.get("n_std_residual_above_2"), "beyond_3_sd": m.get("n_std_residual_above_3")}

    alone = {c: fit([c]) for c in names}
    p_alone = {c: p_value(c, [], alone[c]) for c in names}
    full = fit(names)
    steps: list[dict] = []
    if estimable(full):
        method, final_columns = "full", names
    else:
        method, final_columns = "forward", []
        while True:
            trials = {c: alone[c] if not final_columns else fit(final_columns + [c])
                      for c in names if c not in final_columns}
            p = {c: v for c, t in trials.items() if (v := p_value(c, final_columns, t)) is not None}
            best = min(p, key=lambda c: (p[c], names.index(c)), default=None)
            if best is None or p[best] >= threshold:
                break
            final_columns = final_columns + [best]
            steps.append({"column": best, "p_value": p[best], "columns": list(final_columns), **residuals(trials[best])})
    final = fit(final_columns, stores=(evidence, artifacts)) if final_columns else None
    in_model = {c: p_value(c, [z for z in final_columns if z != c], final) for c in final_columns}
    holds = [c for c in final_columns if (v := in_model[c]) is not None and v < threshold]
    passing = [c for c in names if (v := p_alone[c]) is not None and v < threshold]
    reading = {}
    for c in names:
        if c in holds:
            reading[c] = {"reading": "holds"}
        elif c in passing:
            others = [z for z in passing if z != c] or [z for z in final_columns if z != c]
            partners = [z for z in holds if z != c] or others  # the columns that hold, else the others
            apart = [z for z in partners if (v := p_value(c, [z])) is None or v >= threshold]
            reading[c] = {"reading": "not_separable", "from": apart or partners}
        else:
            reading[c] = {"reading": "does_not_hold"}
        reading[c] |= {"p_value_alone": p_alone[c], "p_value_in_model": in_model.get(c)}
    selection = {"method": method, "test": "partial F", "threshold": threshold, "candidates": names,
                 "columns": final_columns, "full_model_refused": None if full.done else full.reason,
                 "full_model_estimable": method == "full", "steps": steps, "reading": reading,
                 "terms": {c: metrics(alone[c].result).get("n_predictors_after_encoding") if alone[c].done else None
                           for c in names}, "sources": sources,
                 **(residuals(final) if final is not None else {})}
    if final is None:
        return Closed(item, True, selection=selection)
    return replace(final, item=item, selection=selection)


def _expected(project: Project, c: Closed, p: float) -> str:
    """06 §5.2, the person's comparison: the outcome against the expected direction, from the sign."""
    s, m, tool = project.sheet, metrics(c.result), c.item.tool
    worse = {"lower": 1, "higher": -1}.get(s.direction)  # +1: a higher value is worse
    if tool == "one_way_anova":  # the expected worse group against each other group (Tukey, 5%)
        if s.worse_group is None or worse is None:
            return "supported" if p < ALPHA else "not_confirmed"
        signs = [(r["p-adj"] < ALPHA, worse * (-r["meandiff"] if str(r["group1"]) == str(s.worse_group)
                                               else r["meandiff"]))
                 for r in rows(c.result, "tukey_table") if str(s.worse_group) in (str(r["group1"]), str(r["group2"]))]
        return ("contradicted" if any(low and gap < 0 for low, gap in signs) else "supported"
                if signs and all(low and gap > 0 for low, gap in signs) else "not_confirmed")
    if p >= ALPHA:
        return "not_confirmed"
    if tool in ("one_sample_ttest", "one_proportion_test_dataset"):
        side = {"above": 1, "below": -1}.get(s.expected_side)
        return "supported" if side is None or side * m["difference"] > 0 else "contradicted"
    if no_direction(c.item, c.result):  # the values differ, in no direction the medians show: never «contradicted»
        return "supported"
    if tool in ("paired_ttest", "wilcoxon_test"):
        gap = m.get("mean_difference_after_minus_before", m.get("median_difference_after_minus_before"))
        return "supported" if worse is None or worse * gap < 0 else "contradicted"
    if s.worse_group is None:  # a pair of groups with no group expected worse: never «contradicted»
        return "supported"
    a, b = group_stats(c.item, c.result)  # group a is the expected worse group (worklist)
    return "supported" if worse is None or worse * (a - b) > 0 else "contradicted"


def read_outcomes(project: Project, final: bool = True) -> None:
    """06 §5.2: supported / contradicted / observed, not confirmed; the direction from the sign of the difference.
    The person's comparison at 5%; every other test (a whole column, a pair of groups, a pair of periods) at 5%
    divided by the tests of those kinds done (user decision 8 of file 16: the person's comparison, the items not
    possible and the multiple regression, with its own provisional threshold, do not count). Read again from the start
    at every call; during the cycle (`final` false) every outcome is provisional (file 17, step B)."""
    project.outcomes = []
    tests = [c for c in project.closed if c.item.kind in TESTED and c.done]
    k = sum(c.item.kind in COUNTED for c in tests)
    for c in tests:
        p = (coefficient(c.item, c.result)["p_value"] if c.item.tool == "simple_linear_regression"
             else metrics(c.result).get("p_value"))
        if p is None:
            project.log.append(f"no p-value for {c.item.key}")
            continue
        threshold = ALPHA if c.item.kind == "comparison" else ALPHA / k
        outcome = (_expected(project, c, float(p)) if c.item.kind == "comparison" else
                   "supported" if p < threshold else "not_confirmed")
        project.outcomes.append(Outcome(c.item, c.result, float(p), threshold, outcome, exploratory(project, c),
                                        not final))


def comes_from(project: Project, column: str, source: str) -> bool:
    """A column of the work comes from `source`: the column itself, a column Python added from it (the slot «source»
    of `worklist.why`), or a period of its dates (`PERIOD_PARTS`)."""
    why = project.worklist.why.get(column)
    return (column == source or (why is not None and why[1].get("source") == source)
            or column in {f"{source}_{part}" for part in PERIOD_PARTS})


def subjects(project: Project, item: Item) -> list[str]:
    """What a test looks at besides the measure: its column (a whole column or a pair of its groups), the time order
    for a pair of periods, the candidate columns of the multiple regression (their original names)."""
    if item.kind == "period":
        return [project.sheet.order_col] if project.sheet.order_col else []
    return (item.column or "").split(",") if item.kind == "multiple" else [item.column]


def exploratory(project: Project, closed: Closed) -> bool:
    """User decision 9 of file 16 (5.1 §7): a test is exploratory when, before choosing it, the model had received a
    result that put together its subject and the measure: a done action among the results of that choice call whose
    argument columns hold a column coming from the measure (or from a column of the pairs) and a column coming from a
    subject of the test. Never the person's comparison, decided before the data, nor an action no choice chose."""
    if closed.item.kind == "comparison" or closed.chosen_in is None:
        return False
    s = project.sheet
    measures = [m for m in (s.measure_col, *(s.pairs or ())) if m]
    looked = [x for x in subjects(project, closed.item) if x]
    for c in project.closed[:project.choices[closed.chosen_in].received]:
        used = columns_of(c.item.args, project.data) if c.done else []
        if (any(comes_from(project, u, m) for u in used for m in measures)
                and any(comes_from(project, u, x) for u in used for x in looked)):
            return True
    return False
