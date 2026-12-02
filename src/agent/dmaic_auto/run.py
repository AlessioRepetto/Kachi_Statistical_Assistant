"""Execution, closing and reading of the work list (08 §4; 06 §2, §4, §5.2). Every item passes alone through
`calls_to_plan` and `execute_batch`, the single path with all the shared gates (the work dict of
`dmaic_flow/admission.py`, copied). Done = status OK and a validated result; not possible = a rule of 06 or a
refusal of the gates, with its message as the reason. No second attempt."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.agent.artifacts import ArtifactStore
from src.agent.conversation import calculation_key
from src.agent.conversation_tools import calls_to_plan, execute_batch
from src.agent.dmaic_auto.sheet import Sheet
from src.agent.dmaic_auto.worklist import Item, WorkList, build, stop_reason
from src.agent.evidence import EvidenceStore
from src.agent.schemas import WorkflowStatus
from src.agent.validation import dataset_fingerprint

ALPHA = 0.05  # 06 §5.2: the person's comparison at 5%; the others at 5% divided by the tests run on the causes


@dataclass
class Closed:
    item: Item
    done: bool
    result: dict | None = None
    reason: str = ""  # the rule key (worklist) or the message of the shared gates
    keys: list = field(default_factory=list)  # evidence keys, artifact ids and calculation keys of the session
    artifacts: list = field(default_factory=list)
    calls: list = field(default_factory=list)


@dataclass
class Outcome:
    item: Item
    result: dict
    p: float
    threshold: float
    outcome: str  # supported, contradicted, not_confirmed

    column = property(lambda self: self.item.column)
    kind = property(lambda self: self.item.kind)
    tool = property(lambda self: self.item.tool)


@dataclass
class Project:
    sheet: Sheet
    worklist: WorkList
    closed: list[Closed] = field(default_factory=list)
    stop: str | None = None  # the work ended in Measure: "no_values", "pairs_rows" or "inadequate"
    outcomes: list[Outcome] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    data: pd.DataFrame | None = None  # the data the work runs on (period columns, numbered subgroups)
    queue: list[Item] = field(default_factory=list)  # the items still due, in order
    read: bool = False  # the tests read: the charts of the supported columns are in the queue

    def result(self, kind: str, column: str | None = None) -> dict | None:
        return next((c.result for c in self.closed if c.item.kind == kind and c.done
                     and (column is None or c.item.column == column)), None)


def run_item(item: Item, data: pd.DataFrame, name: str, evidence, artifacts) -> Closed:
    """One item through the single path to the calculations; never retried."""
    if item.not_possible:
        return Closed(item, False, reason=item.not_possible)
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


def read_outcomes(project: Project) -> None:
    """06 §5.2: supported / contradicted / observed, not confirmed; the direction from the sign of the difference."""
    tests = [c for c in project.closed if c.item.kind in ("comparison", "cause") and c.done]
    k = sum(c.item.kind == "cause" for c in tests)
    for c in tests:
        p = (coefficient(c.item, c.result)["p_value"] if c.item.tool == "simple_linear_regression"
             else metrics(c.result).get("p_value"))
        if p is None:
            project.log.append(f"no p-value for {c.item.key}")
            continue
        threshold = ALPHA if c.item.kind == "comparison" else ALPHA / k
        outcome = (_expected(project, c, float(p)) if c.item.kind == "comparison" else
                   "supported" if p < threshold else "not_confirmed")
        project.outcomes.append(Outcome(c.item, c.result, float(p), threshold, outcome))


def start(sheet: Sheet, data: pd.DataFrame) -> Project:
    """The list for a sheet and the queue of the items due (charts of supported columns after the reading)."""
    project = Project(sheet, build(sheet, data))
    if not project.worklist.define_missing:
        project.queue = [item for item in project.worklist.items if not item.when_supported and not item.when_refused]
    return project


def advance(project: Project, data: pd.DataFrame, name: str, evidence, artifacts) -> Closed | None:
    """One item of the queue closed into the project; after the last test the reading queues the charts."""
    if project.stop or not project.queue:
        return None
    item = project.queue.pop(0)
    if item.kind == "level":  # 06 §4.1: the checks that stop the work after the profile
        project.stop = stop_reason(project.sheet, data)
        if project.stop:
            project.queue = []
            return None
    closed = run_item(item, data, name, evidence, artifacts)
    project.closed.append(closed)
    if not closed.done:  # 06 §4.2: the second way of a refused chart, already in the list
        project.queue[:0] = [i for i in project.worklist.items if i.when_refused == item.key]
    if not project.queue and not project.read:
        project.read = True
        read_outcomes(project)
        supported = {o.item.key for o in project.outcomes if o.outcome == "supported"}
        project.queue = [i for i in project.worklist.items if i.when_supported and i.when_supported in supported]
    return closed


def execute(sheet: Sheet, data: pd.DataFrame, name: str = "dataset") -> tuple[Project, pd.DataFrame]:
    """The whole work for a sheet, item after item, on a copy of the data with the columns Python adds."""
    project = start(sheet, data)
    if project.worklist.define_missing:
        return project, data
    copy = data.copy()
    for column, values in project.worklist.added.items():
        copy[column] = values
    project.data = copy
    evidence, artifacts = EvidenceStore(), ArtifactStore()
    while advance(project, copy, name, evidence, artifacts):
        pass
    return project, copy
