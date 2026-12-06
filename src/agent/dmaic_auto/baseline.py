"""Verified Measure results and their compact handoff to Analyze."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

from src.agent.counted_label import SHOWN_BY, label_column
from src.agent.validation import numeric_values

SAMPLE_ROWS = 4
MAX_VIEWS = 4
SUMMARY_FIELDS = ("count", "missing", "mean", "median", "std", "min", "max")
TIME_FIELDS = ("n", "n_points", "n_excluded", "n_groups", "n_units", "n_samples", "n_subgroups",
               "violations_total", "violations_individual_count", "violations_mr_count", "reading",
               "pattern_reading", "n_steps", "n_spikes", "repeat_every_points", "slope_per_unit", "total_change")
NORMALITY = ("normality_shapiro", "normality_anderson")


@dataclass(frozen=True)
class TableIndex:
    columns: tuple[str, ...]
    row_keys: tuple[tuple, ...]


@dataclass(frozen=True)
class ResultRef:
    artifact_id: str
    evidence_key: str
    revision: str
    capability: str
    arguments: dict
    scope_columns: list[str]
    metrics: tuple[str, ...]
    tables: dict[str, TableIndex]

    def pointer(self, table=None, row=None, metrics=()) -> dict:
        pointer = {"artifact": self.artifact_id, "analysis": self.capability}
        if table is not None:
            pointer["table"] = table
        if row is not None:
            pointer["row"] = row
        if metrics:
            pointer["fields"] = list(metrics)
        return pointer


def _columns(args, *names) -> tuple:
    return tuple(args[name] for name in names if args.get(name))


def _table_indices(artifact) -> dict[str, TableIndex]:
    args = artifact.arguments
    keys = {"numeric_summary": ("column",), "capability_summary": (), "distribution_summary": (), "counts": ("group",),
            "grouped_summary": _columns(args, "group_col", "group_col_2"),
            "label_counts": _columns(args, *SHOWN_BY.get(artifact.capability_id, ())),
            "series_groups": ("group",), "calendar_profile": ("period",),
            "p_chart_data": _columns(args, "order_col"),
            "summary": _columns(args, "subgroup_col")}
    return {name: TableIndex(keys[name], tuple(tuple(row.get(col) for col in keys[name]) for row in rows))
            for name, rows in artifact.payload.get("tables_as_records", {}).items() if name in keys}


def collect(index: dict[str, ResultRef], work: dict, artifacts, evidence, revision: str) -> None:
    """Use only the two local references returned for each validated step of this exchange."""
    plan = work.get("plan")
    if work.get("proposal") or plan is None or revision is None:
        return
    for item in work.get("evidence", ()):
        step = item["step_id"]
        artifact_id = work.get("artifact_ids", {}).get(step)
        evidence_key = work.get("evidence_keys", {}).get(step)
        artifact = artifacts.get(artifact_id)
        entry = evidence.entry(evidence_key)
        if artifact is None or entry is None:
            continue
        if (artifact.scope != "dataset" or entry["scope"] != "dataset"
                or artifact.revision != revision or entry["revision"] != revision
                or artifact.plan_id != plan.plan_id or entry["plan_id"] != plan.plan_id
                or artifact.step_id != step or entry["step_id"] != step
                or artifact.capability_id != item["capability_id"] or entry["capability_id"] != item["capability_id"]
                or artifact.arguments != entry["arguments"] or entry["scope_columns"] != item["scope_columns"]):
            continue
        columns = entry["scope_columns"]
        identity = json.dumps([revision, artifact.capability_id, artifact.arguments, sorted(columns)],
                              sort_keys=True, ensure_ascii=False)
        if identity not in index:
            index[identity] = ResultRef(artifact_id, evidence_key, revision, artifact.capability_id,
                                        artifact.arguments, columns, tuple(artifact.payload["key_metrics"]),
                                        _table_indices(artifact))


def _fields(row: dict, names) -> dict:
    return {key: row[key] for key in names if row.get(key) is not None}


def _count(number):
    return type(number) in (int, float) and math.isfinite(number) and number >= 0 and number == int(number)


def _same_event(a, b) -> bool:
    return b is not None and type(a) is type(b) and a == b


def _measure(ref, measure, event):
    args = ref.arguments
    if ref.capability == "one_proportion_test_dataset":
        return args.get("outcome_col") == measure and _same_event(args.get("success_value"), event)
    if label_column(ref.capability, args) is not None:
        return label_column(ref.capability, args) == measure and _same_event(args.get("counted_label"), event)
    return event is None and any(args.get(name) == measure
                                 for name in ("column", "value_col", "y_col", "numeric_col", "count_col"))


def _event_level(ref, payload, rows, available):
    comparison = ref.capability == "one_proportion_test_dataset"
    fields = ("successes", "nobs", "rows_excluded_missing_outcome") if comparison else (
        "label_rows", "label_rows_used", "label_rows_without_value")
    metrics = payload["key_metrics"]
    count, valid, excluded = (metrics.get(field) for field in fields)
    if (all(_count(value) for value in (count, valid, excluded)) and 0 <= count <= valid
            and valid == available and valid + excluded == rows and valid):
        return {"events": count, "n": valid, "excluded": excluded, "share": count / valid,
                "source": ref.pointer(metrics=fields)}
    return None


def _specification(ref, payload, limits, available, rows):
    if ref.capability != "normal_capability" or available == 0:
        return None
    metrics = payload["key_metrics"]
    if (tuple(ref.arguments.get(key) for key in ("lsl", "usl")) != limits
            or tuple(metrics.get(key) for key in ("lsl", "usl")) != limits
            or metrics.get("n") != available):
        return None
    fields = ("observed_below_lsl", "observed_above_usl")
    below, above = (metrics.get(key) for key in fields)
    expected = zip(limits, (below, above))
    if not all(count is None if limit is None else _count(count) for limit, count in expected):
        return None
    outside = metrics.get("observed_outside_limits")
    if not _count(outside) or outside != (below or 0) + (above or 0) or outside > available:
        return None
    return {"status": "observed", "outside": outside, "below": below, "above": above,
            "n": available, "excluded": rows - available,
            "source": ref.pointer(metrics=(*fields, "observed_outside_limits", "n", "lsl", "usl"))}


def _exactly_one(rows):
    return rows[0] if len(rows) == 1 else None


def _numeric_level(ref, artifact, measure, rows, available):
    tables = artifact.payload["tables_as_records"]
    if ref.capability == "numeric_summary":
        row = _exactly_one([row for row in tables.get("numeric_summary", ()) if row.get("column") == measure])
        if row is None:
            return None, None
        pointer = ref.pointer("numeric_summary", {"column": measure}, SUMMARY_FIELDS)
        extrema = _fields(row, ("min", "max"))
        if row.get("count") == available and row.get("missing") == rows - available and available:
            return {**_fields(row, SUMMARY_FIELDS), "n": available, "excluded": rows - available,
                    "source": pointer}, (extrema, pointer)
    if ref.capability == "histogram_chart":
        row = artifact.payload["key_metrics"]
        fields = ("mean", "median", "std", "min", "max", "n_values", "n_excluded")
        if row.get("n_values") == available and row.get("n_excluded") == rows - available and available:
            pointer = ref.pointer(metrics=fields)
            return {**_fields(row, fields), "n": available, "excluded": rows - available,
                    "source": pointer}, (_fields(row, ("min", "max")), pointer)
    if ref.capability in NORMALITY:
        row = _exactly_one(tables.get("distribution_summary", ()))
        fields = ("n", "mean", "median", "std", "min", "max")
        if row is not None and row.get("n") == available and available:
            pointer = ref.pointer("distribution_summary", metrics=fields)
            return {**_fields(row, fields), "excluded": rows - available,
                    "source": pointer}, (_fields(row, ("min", "max")), pointer)
    if ref.capability == "normal_capability":
        row = _exactly_one(tables.get("capability_summary", ()))
        if row is not None and row.get("n") == available and available:
            fields = ("n", "mean", "std_overall")
            return {**_fields(row, fields), "excluded": rows - available,
                    "source": ref.pointer("capability_summary", metrics=fields)}, None
    return None, None


def _minimum_violation(extrema, limits):
    for values, source in extrema:
        for field, side, limit in zip(("min", "max"), ("lower", "upper"), limits):
            value = values.get(field)
            if (limit is not None and type(value) in (int, float) and math.isfinite(value)
                    and (value < limit if side == "lower" else value > limit)):
                return {"status": "at_least_one", "side": side, "extreme": value, "limit": limit,
                        "reason": "The validated extreme is outside the limit. The observed total is unmeasured.",
                        "source": {**source, "fields": [field]}}
    return None


def _group_views(ref, payload, order_columns):
    for table in ("label_counts", "grouped_summary"):
        if table not in ref.tables:
            continue
        keys = ref.tables[table].columns
        rows = payload["tables_as_records"][table]
        fields = SUMMARY_FIELDS if table == "grouped_summary" else (
            "rows", "rows_with_value", "rows with the label", "share of rows with the label")
        yield {"key_columns": list(keys), "period_columns": [key for key in keys if key in order_columns],
               "total_rows": len(rows), "sample_rows": [_fields(row, (*keys, *fields)) for row in rows[:SAMPLE_ROWS]],
               "source": ref.pointer(table)}
        if table == "label_counts":
            break  # prefer the count and denominator over the summary of the same indicators


def _time_view(ref, payload, order_columns):
    args = ref.arguments
    if ref.capability == "line_chart":
        order = args.get("x_col")
    elif ref.capability in ("imr_chart", "xbar_r_chart", "p_chart", "c_chart") and args.get("order_mode") == "column":
        order = args.get("order_col")
    else:
        return None
    if order not in order_columns:
        return None
    metrics = _fields(payload["key_metrics"], TIME_FIELDS)
    view = {"order": order, "metrics": metrics, "source": ref.pointer(metrics=metrics)}
    if group := args.get("group_col") or args.get("subgroup_col"):
        view["group"] = group
    if rows := payload["tables_as_records"].get("series_groups"):
        view["group_readings"] = {"total_rows": len(rows), "sample_rows": rows[:SAMPLE_ROWS],
                                  "source": ref.pointer("series_groups")}
    return view


def build(index, artifacts, data, confirmed, order_columns) -> dict:
    """Read only current dataset artifacts. The data supply coverage, never a new count against limits."""
    measure, event, limits = confirmed.measure, confirmed.event, confirmed.limits
    rows = len(data)
    series = data[measure]
    available = int(series.notna().sum()) if event is not None else len(numeric_values(data, measure))
    view = {"provenance": "Validated Measure results on the confirmed dataset revision",
            "measure": measure, "population": confirmed.view["population"],
            "file_rows": rows, "usable_measure_rows": available, "excluded_measure_rows": rows - available}
    level, specification, extrema, groups, time = None, None, [], [], []
    for ref in index.values():
        artifact = artifacts.get(ref.artifact_id)
        if artifact is None or artifact.revision != ref.revision or ref.revision != confirmed.revision:
            continue
        payload = artifact.payload
        matching = _measure(ref, measure, event)
        if event is not None and matching:
            level = level or _event_level(ref, payload, rows, available)
        elif event is None and (matching or ref.capability == "numeric_summary"):
            found, extremes = _numeric_level(ref, artifact, measure, rows, available)
            if found and (level is None or ref.capability == "numeric_summary"):
                level = found
            if extremes:
                extrema.append(extremes)
            if any(limit is not None for limit in limits):
                specification = specification or _specification(ref, payload, limits, available, rows)
        if matching:
            groups.extend(_group_views(ref, payload, order_columns))
            if ordered := _time_view(ref, payload, order_columns):
                time.append(ordered)
    view["level"] = level or {"reason": "No validated Measure result covers the usable rows of this measure and event."
                             if event is not None else
                             "No validated numeric summary covers the usable rows of this measure."}
    view["ordered"] = {"results": time[:MAX_VIEWS], "total": len(time)} if time else {
        "reason": "No validated Measure analysis examined this measure in its confirmed order."}
    view["groups_or_periods"] = {"results": groups[:MAX_VIEWS], "total": len(groups)} if groups else {
        "reason": "No validated Measure result gives a group or period baseline for this measure."}
    if any(limit is not None for limit in limits):
        view["specification"] = specification or _minimum_violation(extrema, limits) or {
            "status": "unmeasured", "reason": "No validated Measure result counts observations against these limits "
                                              "for the usable rows of the confirmed measure."}
    return view
