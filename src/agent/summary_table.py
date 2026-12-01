"""Summary table (DATA_AGGREGATION_PLAN.md phase 2, ways «T» and «L»; user decisions of 2026-11-12).

One row per value of the grouping columns (a unit, a line, or a period of a date column computed by Python as the
period columns are), with statistics from a closed list; optionally two columns per value for two levels of a factor
(the wide form of the paired tests). Python computes it from the user's dataset only: no row is invented, no empty period
is created or filled, a statistic that cannot be computed stays an empty cell and is counted. The dataset never changes.
The table lives in the session's store of structured tables (kind `summary`) with its provenance and the fingerprint of
the dataset it comes from; when that dataset changes the table goes (`drop_stale`), and with it every result on it. An
analysis call names it in `summary_table`, as a description (built, or reused when the same one exists) or as the
reference of an existing table; the label of a count or a share is the person's, never chosen here."""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.agent.contracts import COLUMN_KINDS
from src.agent.counted_label import indicator, missing_label
from src.agent.counted_label import levels as label_levels
from src.agent.schemas import Issue, IssueCode
from src.agent.structured_inputs import StructuredInputStore, TableEntry
from src.agent.validation import dataset_fingerprint, level_preview, match_level
from src.data.dates import PERIOD_PARTS, SUFFIXES, _part_values

FIELD = "summary_table"
LABEL_FIELD = "summary_label"  # the value a button gives to the counts and shares without a valid label
KIND = "summary"
STATISTICS = ("rows", "count", "share", "sum", "mean", "median", "min", "max", "std")
LABELLED = ("count", "share")
NUMERIC = ("sum", "mean", "median", "min", "max", "std")
MAX_BY, MAX_VALUES, LEVELS = 2, 8, 2
MAX_GROUPS = 10_000
MAX_SUMMARIES = 5
REF = re.compile(r"summary_\d{1,4}")
# The tools whose description shows `summary_table` (ways «T» and «L» of section 3 of the plan); Python accepts it in any
# dataset tool but the capability, refused with a fixed sentence (values per period would inflate its indices).
TOOLS = frozenset({
    "numeric_summary", "iqr_outliers", "normality_shapiro", "normality_anderson", "one_sample_ttest",
    "two_sample_ttest", "mann_whitney_test", "paired_ttest", "wilcoxon_test", "one_way_anova", "correlation_matrix",
    "simple_linear_regression", "multiple_linear_regression", "imr_chart", "p_chart", "c_chart", "doe_main_effects",
    "doe_two_factor_interactions", "doe_linear_model", "doe_response_optimization", "histogram_chart",
    "boxplot_chart", "scatter_chart", "line_chart", "correlation_heatmap"})
REFUSED = {"normal_capability": (
    "A capability is not computed on a summary table: means, sums or shares per period or per unit have less "
    "variation than the single measures and would inflate the indices. The capability is computed on the single "
    "measures of the dataset. I did not run any analysis.")}
ONE_SOURCE = ("The calculations of one message use one source: the rows of the dataset or one summary table. Ask "
              "for the others separately. I did not run any analysis.")
STATISTIC_WORDS = {"rows": "rows", "count": "rows with label", "share": "share of rows with label", "sum": "sum",
                   "mean": "mean", "median": "median", "min": "minimum", "max": "maximum",
                   "std": "standard deviation"}
# Every optional field also accepts null: the model fills every field of a tool's schema (measured on 2026-11-13: a
# field without null was filled with an empty text or with invented values, and the call was refused).
SCHEMA = {
    "anyOf": [
        {"type": "string", "maxLength": 20},
        {"type": "object", "additionalProperties": False, "required": ["by", "values"], "properties": {
            "by": {"type": "array", "minItems": 1, "maxItems": MAX_BY, "items": {
                "type": "object", "additionalProperties": False, "required": ["column"], "properties": {
                    "column": {"type": "string", "maxLength": 200},
                    "period": {"anyOf": [{"enum": list(PERIOD_PARTS)}, {"type": "null"}]}}}},
            "values": {"type": "array", "minItems": 1, "maxItems": MAX_VALUES, "items": {
                "type": "object", "additionalProperties": False, "required": ["statistic"], "properties": {
                    "statistic": {"enum": list(STATISTICS)},
                    "column": {"type": ["string", "null"], "maxLength": 200},
                    "label": {"type": ["string", "number", "boolean", "null"]}}}},
            "levels": {"anyOf": [
                {"type": "object", "additionalProperties": False, "required": ["column", "values"],
                 "properties": {"column": {"type": "string", "maxLength": 200},
                                "values": {"type": "array", "minItems": LEVELS, "maxItems": LEVELS,
                                           "items": {"type": ["string", "number", "boolean"]}}}},
                {"type": "null"}]}}},
        {"type": "null"},
    ],
    "description": (
        "Optional (null for an analysis on the rows); only when the question uses values per period or per unit as "
        "observations (daily means, "
        "weekly counts, pairs by day). The application computes a summary table, a row per value of `by` (a column "
        "or the period of a date column), and runs the analysis on it. Columns: the `by` column or "
        "<column>_<period> (e.g. opened_at_date); rows; <column>_<statistic> (e.g. volume_mean, defect_count); with "
        "`levels` (a column and two of its values) <name>_<value> per level. The other parameters name these "
        "columns. `label` of count and share: the value the user's words name (when they name the event that the "
        "column's name describes: 1 for a 0/1 column, true for a true/false column); omit it when they do not say, and "
        "the application asks. Or the ref of a "
        "table listed in `tables`."),
}


# ---- the description written by the model --------------------------------------------------------------------------
def _scalar(value: Any) -> bool:
    return type(value) in (str, int, float, bool) and not (isinstance(value, str) and not value.strip()) and not (
        isinstance(value, float) and not np.isfinite(value))


def _text(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 200


def absent(spec: Any) -> bool:
    """No summary table: null or an empty text, as the model writes an optional field it does not use."""
    return spec is None or (isinstance(spec, str) and not spec.strip())


def parse(spec: Any) -> dict[str, Any]:
    """The shape of a description or of a reference, checked without the data; ValueError when it is not valid.
    Null fields count as absent; a field a statistic does not use (a column of rows, a label of a mean) is ignored."""
    if isinstance(spec, dict) and set(spec) == {"ref"}:  # already read
        spec = spec["ref"]
    if isinstance(spec, str):
        if not REF.fullmatch(spec.strip()):
            raise ValueError("Invalid summary table reference.")
        return {"ref": spec.strip()}
    if not isinstance(spec, dict) or set(spec) - {"by", "values", "levels", "fill_label"} \
            or not {"by", "values"} <= set(spec):
        raise ValueError("Invalid summary table description.")
    by, values, levels = spec["by"], spec["values"], spec.get("levels")
    if isinstance(levels, dict) and set(levels) == {"column", "values"} and levels["column"] is None:
        levels = None
    if not isinstance(by, list) or not 1 <= len(by) <= MAX_BY or not isinstance(values, list) \
            or not 1 <= len(values) <= MAX_VALUES:
        raise ValueError("Invalid summary table description.")
    groups = []
    for item in by:
        if not isinstance(item, dict) or set(item) - {"column", "period"} or not _text(item.get("column")) \
                or item.get("period") not in (None, *PERIOD_PARTS):
            raise ValueError("Invalid summary table grouping.")
        groups.append({"column": item["column"], **({"period": item["period"]} if item.get("period") else {})})
    stats = []
    for item in values:
        if not isinstance(item, dict) or set(item) - {"statistic", "column", "label"} \
                or item.get("statistic") not in STATISTICS:
            raise ValueError("Invalid summary table statistic.")
        statistic = item["statistic"]
        if statistic == "rows":  # it counts the rows of the group: a column or a label would mean nothing here
            stats.append({"statistic": "rows"})
            continue
        if not _text(item.get("column")) or (statistic in LABELLED and item.get("label") is not None
                                              and not _scalar(item["label"])):
            raise ValueError("Invalid summary table statistic.")
        stats.append({"statistic": statistic, "column": item["column"],
                      **({"label": item["label"]} if statistic in LABELLED and item.get("label") is not None else {})})
    parsed: dict[str, Any] = {"by": groups, "values": stats}
    if levels is not None:
        if not isinstance(levels, dict) or set(levels) != {"column", "values"} or not _text(levels["column"]) \
                or not isinstance(levels["values"], list) or len(levels["values"]) != LEVELS \
                or not all(_scalar(value) for value in levels["values"]):
            raise ValueError("Invalid summary table levels.")
        parsed["levels"] = {"column": levels["column"], "values": list(levels["values"])}
    if "fill_label" in spec:
        if not _scalar(spec["fill_label"]):
            raise ValueError("Invalid value to count.")
        parsed["fill_label"] = spec["fill_label"]
    return parsed


def with_label(spec: dict[str, Any], column: str, label: Any) -> dict[str, Any]:
    """The description with the label a button gave, for the counts and shares of that column."""
    values = [{**item, "label": label} if item.get("statistic") in LABELLED and item.get("column") == column else item
              for item in spec.get("values", [])]
    return {**spec, "values": values}


def clicked(spec: dict[str, Any], label: Any) -> dict[str, Any]:
    """A description with the value a button gave (`summary_label`): it serves the counts and shares whose own label
    is missing or not a value of their column, when it is a value of that column; checked with the data."""
    return {**spec, "fill_label": label} if "ref" not in spec else spec


def label_column(spec: Any, data: pd.DataFrame | None) -> str | None:
    """The column of the first count or share whose label is missing or not a value of it (what a button answers)."""
    try:
        parsed = parse(spec)
    except ValueError:
        return None
    for item in parsed.get("values", []):
        column = item.get("column")
        if item["statistic"] in LABELLED and data is not None and column in data.columns and (
                item.get("label") is None or match_level(data[column], item["label"]) is None):
            return column
    return None


def group_name(item: dict[str, Any]) -> str:
    return f"{item['column']}_{SUFFIXES[item['period']]}" if item.get("period") else str(item["column"])


def value_name(item: dict[str, Any]) -> str:
    return "rows" if item["statistic"] == "rows" else f"{item['column']}_{item['statistic']}"


# ---- the calculation ------------------------------------------------------------------------------------------------
def _issue(code: IssueCode, message: str, field: str = FIELD, **details: Any) -> Issue:
    return Issue(code=code, field=field, message=message, details=details)


def _check(data: pd.DataFrame, spec: dict[str, Any]) -> tuple[dict[str, Any], list[Issue]]:
    """Fail-closed checks of a description against the dataset; returns it with the labels and levels typed."""
    columns = [str(column) for column in data.columns]
    issues: list[Issue] = []

    def present(column: str) -> bool:
        if column in data.columns:
            return True
        issues.append(_issue(IssueCode.MISSING_COLUMN, f"Column '{column}' is not present in the dataset.",
                             available_columns=columns))
        return False

    for item in spec["by"]:
        if present(item["column"]) and item.get("period") \
                and not pd.api.types.is_datetime64_any_dtype(data[item["column"]]):
            issues.append(_issue(IssueCode.WRONG_TYPE, f"Column '{item['column']}' is not a column of dates: a period "
                                 "is computed only from dates.", column=item["column"]))
    filled = spec.get("fill_label")
    spec = {key: value for key, value in spec.items() if key != "fill_label"}
    typed = []
    for item in spec["values"]:
        column = item.get("column")
        if column is None:
            typed.append(item)
            continue
        if not present(column):
            continue
        series = data[column]
        if item["statistic"] in NUMERIC and (not pd.api.types.is_numeric_dtype(series)
                                             or pd.api.types.is_bool_dtype(series)):
            issues.append(_issue(IssueCode.WRONG_TYPE, f"Column '{column}' is not numeric: the {item['statistic']} "
                                 "needs numbers; for the rows with a value use count or share.", column=column))
        elif item["statistic"] in LABELLED:
            if filled is not None and (item.get("label") is None or match_level(series, item["label"]) is None) \
                    and match_level(series, filled) is not None:
                item = {**item, "label": filled}
            if item.get("label") is None:
                issues.append(missing_label(data, column, LABEL_FIELD))
                continue
            label = match_level(series, item["label"])
            if label is None:
                issues.append(_issue(IssueCode.GROUP_NOT_FOUND, f"The value {item['label']!r} is not a level of column "
                                     f"'{column}' (the type must match).", LABEL_FIELD,
                                     available_levels=level_preview(series), column=column))
                continue
            item = {**item, "label": label}
        typed.append(item)
    levels = spec.get("levels")
    if levels is not None and present(levels["column"]):
        if levels["column"] in {item["column"] for item in spec["by"]}:
            issues.append(_issue(IssueCode.INVALID_PARAMETER, "The column of the two levels cannot also group the rows."))
        found = [match_level(data[levels["column"]], value) for value in levels["values"]]
        if any(value is None for value in found):
            issues.append(_issue(IssueCode.GROUP_NOT_FOUND, f"The two levels must be values of column "
                                 f"'{levels['column']}' (the type must match).",
                                 available_levels=level_preview(data[levels["column"]]), column=levels["column"]))
        elif found[0] == found[1]:
            issues.append(_issue(IssueCode.INVALID_PARAMETER, "The two levels must be different."))
        else:
            levels = {**levels, "values": found}
    names = [group_name(item) for item in spec["by"]] + [value_name(item) for item in spec["values"]]
    if len(set(names)) != len(names):
        issues.append(_issue(IssueCode.INVALID_PARAMETER, "Two columns of the summary table would have the same name: "
                             "group by different columns or ask each statistic once."))
    return {**spec, "values": typed, **({"levels": levels} if levels is not None else {})}, issues


def compute(data: pd.DataFrame, spec: dict[str, Any]) -> tuple[pd.DataFrame | None, dict[str, Any], list[Issue]]:
    """The summary table of a checked description, its provenance and the issues that stop it."""
    spec, issues = _check(data, spec)
    if issues:
        return None, {}, issues
    keys = pd.DataFrame({group_name(item): (_part_values(data[item["column"]], item["period"]) if item.get("period")
                                            else data[item["column"]]) for item in spec["by"]}, index=data.index)
    grouping = list(keys.columns)
    used = keys.notna().all(axis=1)
    without_group = int((~used).sum())
    levels = spec.get("levels")
    other_levels = 0
    if levels is not None:
        level_values = data[levels["column"]]
        in_levels = level_values.isin(levels["values"]) & level_values.notna()
        other_levels = int((used & ~in_levels).sum())
        used &= in_levels
        keys["__level__"] = level_values
    rows = data.loc[used]
    frame = keys.loc[used].copy()
    columns: dict[str, pd.Series] = {}
    for item in spec["values"]:
        name = value_name(item)
        if item["statistic"] == "rows":
            columns[name] = pd.Series(1.0, index=rows.index)
        elif item["statistic"] in LABELLED:
            columns[name] = indicator(rows[item["column"]], item["label"])
        else:
            columns[name] = rows[item["column"]].astype(float)
    work = pd.concat([frame, pd.DataFrame(columns, index=rows.index)], axis=1)
    by = [*grouping, *(["__level__"] if levels is not None else [])]
    grouped = work.groupby(by, sort=True, dropna=True)
    parts = {}
    for item in spec["values"]:
        name, statistic = value_name(item), item["statistic"]
        series = grouped[name]
        if statistic == "rows":
            parts[name] = series.size().astype(int)
        elif statistic == "count":
            parts[name] = series.sum(min_count=1)
        elif statistic == "share":
            parts[name] = series.mean()
        elif statistic == "sum":
            parts[name] = series.sum(min_count=1)
        else:
            parts[name] = getattr(series, statistic)()
    sizes = grouped.size()
    table = pd.DataFrame(parts).reset_index()
    sizes = sizes.reset_index(name="__rows__")
    units_without_both = 0
    if levels is not None:
        names = [value_name(item) for item in spec["values"]]
        wide = table.pivot(index=grouping, columns="__level__", values=names)
        size_wide = sizes.pivot(index=grouping, columns="__level__", values="__rows__")
        complete = size_wide.reindex(columns=levels["values"]).notna().all(axis=1)
        units_without_both = int((~complete).sum())
        wide = wide.loc[complete]
        table = pd.DataFrame(index=wide.index)
        for name in names:
            for value in levels["values"]:
                table[f"{name}_{value}"] = wide[(name, value)]
        table = table.reset_index()
        group_rows = size_wide.loc[complete].reindex(columns=levels["values"]).sum(axis=1)
    else:
        group_rows = sizes["__rows__"]
    if table.empty:
        return None, {}, [_issue(IssueCode.INSUFFICIENT_VALID_VALUES, "No row of the dataset has a value in every "
                                 "grouping column" + (" and one of the two levels" if levels is not None else "")
                                 + ": the summary table would be empty.")]
    if len(table) > MAX_GROUPS:
        return None, {}, [_issue(IssueCode.INVALID_PARAMETER, f"The summary table would have {len(table)} rows: at "
                                 f"most {MAX_GROUPS} are allowed; group by a longer period or by fewer columns.")]
    if len(table.columns) != len(set(map(str, table.columns))):
        return None, {}, [_issue(IssueCode.INVALID_PARAMETER, "Two columns of the summary table would have the same "
                                 "name: choose other levels or statistics.")]
    for item in spec["values"]:  # the counts of a label are whole numbers
        for name in ([value_name(item)] if levels is None else
                     [f"{value_name(item)}_{value}" for value in levels["values"]]):
            if item["statistic"] in ("rows", "count") and table[name].notna().all():
                table[name] = table[name].astype(int)
    value_columns = [column for column in table.columns if column not in grouping]
    meta = {
        "spec": _plain(spec), "source_rows": int(len(data)), "rows_used": int(used.sum()),
        "rows_without_group": without_group, "rows_other_levels": other_levels,
        "units_without_both_levels": units_without_both,
        "empty_cells": int(table[value_columns].isna().sum().sum()),
        "group_columns": grouping, "rows_per_group": [int(group_rows.min()), int(group_rows.max())],
        "columns": {**{group_name(item): _described_group(item) for item in spec["by"]},
                    **_described_values(spec)},
        "without_value": {value_name(item): int(rows[item["column"]].isna().sum())
                          for item in spec["values"] if item.get("column")},
    }
    return table, meta, []


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value.item() if hasattr(value, "item") else value


def _described_group(item: dict[str, Any]) -> str:
    return f"{item['period']} of '{item['column']}'" if item.get("period") else f"values of '{item['column']}'"


def _described_values(spec: dict[str, Any]) -> dict[str, str]:
    described = {}
    for item in spec["values"]:
        text = STATISTIC_WORDS[item["statistic"]]
        if item.get("column"):
            text += (f" {item['label']!r} of '{item['column']}'" if item["statistic"] in LABELLED
                     else f" of '{item['column']}'")
        names = ([value_name(item)] if "levels" not in spec else
                 [f"{value_name(item)}_{value}" for value in spec["levels"]["values"]])
        for name, value in zip(names, [None] if "levels" not in spec else spec["levels"]["values"]):
            described[name] = text + (f", rows with '{spec['levels']['column']}' = {value!r}" if value is not None
                                      else "")
    return described


# ---- the store ------------------------------------------------------------------------------------------------------
def summaries(tables: StructuredInputStore | None) -> list[TableEntry]:
    return tables.of_kind(KIND) if tables is not None else []


def drop_stale(tables: StructuredInputStore | None, data: pd.DataFrame | None, name: str) -> list[str]:
    """Remove the summary tables made from a dataset other than the current one; returns their references."""
    revision = dataset_fingerprint(data, name) if data is not None else None
    gone = [entry.ref for entry in summaries(tables) if entry.meta.get("source_revision") != revision]
    for ref in gone:
        tables.remove(ref)
    return gone


def _next_ref(tables: StructuredInputStore) -> str:
    numbers = [int(entry.ref.split("_")[1]) for entry in summaries(tables)]
    return f"summary_{max(numbers, default=0) + 1}"


def resolve(spec: Any, data: pd.DataFrame | None, name: str,
            tables: StructuredInputStore) -> tuple[TableEntry | None, list[Issue], str | None]:
    """The summary table a call names: an existing reference, the same description already built, or a new table
    (stored; when `MAX_SUMMARIES` exist the oldest is replaced, and its reference is returned as the third item)."""
    if data is None:
        return None, [_issue(IssueCode.NO_DATASET, "A summary table is computed from a dataset provided by you.")], None
    try:
        spec = parse(spec)
    except ValueError as exc:
        return None, [_issue(IssueCode.INVALID_PARAMETER, str(exc))], None
    revision = dataset_fingerprint(data, name)
    if "ref" in spec:
        entry = tables.get(spec["ref"])
        if entry is None or entry.kind != KIND or entry.meta.get("source_revision") != revision:
            return None, [_issue(IssueCode.NO_TABLE, f"There is no current summary table '{spec['ref']}'.",
                                 candidates=[item.ref for item in summaries(tables)])], None
        return entry, [], None
    frame, meta, issues = compute(data, spec)
    if issues:
        return None, issues, None
    for entry in summaries(tables):
        if entry.meta.get("spec") == meta["spec"] and entry.meta.get("source_revision") == revision:
            return entry, [], None
    replaced = None
    existing = summaries(tables)
    if len(existing) >= MAX_SUMMARIES:
        replaced = existing[0].ref
        tables.remove(replaced)
    meta.update(source=name, source_revision=revision, provenance=provenance(meta, len(frame)))
    try:
        entry = tables.add(KIND, frame, meta, label="Summary table", ref=_next_ref(tables))
    except ValueError as exc:
        return None, [_issue(IssueCode.INVALID_PARAMETER, str(exc))], None
    return entry, [], replaced


# ---- what the model and the person read ----------------------------------------------------------------------------
def provenance(meta: dict[str, Any], rows: int) -> dict[str, Any]:
    """What the model reads of a summary table besides its name, rows and columns: names, counts and descriptions
    (with the label and the levels the person named), never a value of the table."""
    return {"rows": rows, "by": meta["group_columns"], "columns": meta["columns"], "source_rows": meta["source_rows"],
            "rows_used": meta["rows_used"], "rows_without_group": meta["rows_without_group"],
            **({"rows_other_levels": meta["rows_other_levels"],
                "units_without_both_levels": meta["units_without_both_levels"]} if "levels" in meta["spec"] else {}),
            "empty_cells": meta["empty_cells"]}


def provenance_sentence(entry: TableEntry) -> str:
    """Fixed English sentence repeated by every result computed on the table (numbers are counts only)."""
    meta = entry.meta
    by = " and ".join(meta["columns"][name] for name in meta["group_columns"])
    text = (f"Computed on the summary table {entry.ref} ({len(entry.frame)} rows, by {by}), made by the application "
            f"from {meta['rows_used']} of the {meta['source_rows']} rows of the dataset")
    left = []
    if meta["rows_without_group"]:
        left.append(f"{meta['rows_without_group']} rows without a value in the grouping columns")
    if meta.get("rows_other_levels"):
        left.append(f"{meta['rows_other_levels']} rows with other levels")
    if meta.get("units_without_both_levels"):
        left.append(f"{meta['units_without_both_levels']} units without both levels")
    text += (" (left out: " + "; ".join(left) + ")" if left else "") + "."
    if meta["empty_cells"]:
        text += f" {meta['empty_cells']} cells are empty because their statistic could not be computed."
    return text


def _origins(entry: TableEntry) -> dict[str, set[str]]:
    """The columns of the table that come from each column of the dataset."""
    spec, origins = entry.meta["spec"], {}
    levels = spec.get("levels")
    for item in spec["by"]:
        origins.setdefault(item["column"], set()).add(group_name(item))
    for item in spec["values"]:
        if item.get("column"):
            names = ([value_name(item)] if not levels else
                     [f"{value_name(item)}_{value}" for value in levels["values"]])
            origins.setdefault(item["column"], set()).update(names)
    return origins


def _parts(entry: TableEntry) -> dict[str, tuple[str, list[str], list[str]]]:
    """For each statistic column of the table: its source column, the parts a name of it holds after the source (the
    level value) and those it may hold (statistic, label, level column)."""
    spec, parts = entry.meta["spec"], {}
    levels = spec.get("levels")
    for item in spec["values"]:
        if not item.get("column"):
            continue
        optional = [str(item["statistic"])] + ([str(item["label"])] if item.get("label") is not None else [])
        if levels:
            for value in levels["values"]:
                parts[f"{value_name(item)}_{value}"] = (str(item["column"]), [str(value)],
                                                        [*optional, str(levels["column"])])
        else:
            parts[value_name(item)] = (str(item["column"]), [], optional)
    return parts


def _words(text: str) -> Counter:
    return Counter(word for word in text.split("_") if word)


def read_name(name: str, entry: TableEntry) -> str | None:
    """The only statistic column of the table that a name not in it means: its source column followed only by parts of
    its own definition, in any order (`ore_Milano` or `ore_median_sede_Milano` for `ore_median_Milano`;
    `priorita_urgente_share` for `priorita_share` counting «urgente»); never another statistic, label or level."""
    present = {str(column) for column in entry.frame.columns}
    found = []
    for column, (source, required, optional) in _parts(entry).items():
        if column not in present or not name.startswith(source + "_"):
            continue
        rest, base = _words(name[len(source) + 1:]), sum((_words(part) for part in required), Counter())
        if any(rest == base + sum((_words(part) for part in chosen), Counter())
               for size in range(len(optional) + 1) for chosen in combinations(optional, size)):
            found.append(column)
    return found[0] if len(found) == 1 else None


def renamed(capability: Any, arguments: dict[str, Any], scope: list[str],
            entry: TableEntry) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """The column parameters of a call on a summary table that name a column of the dataset (measured on 2026-11-13:
    the model often writes `volume_ml` for `volume_ml_mean`): each becomes the column of the table that comes from it,
    only when exactly one does; a name in neither is read with `read_name` (user decision of 2026-11-17); otherwise it
    is left as written and the usual question follows. Returns the arguments, the projection and what was changed (said
    in the result)."""
    present = {str(column) for column in entry.frame.columns}
    unique = {source: next(iter(names)) for source, names in _origins(entry).items()
              if len(names) == 1 and source not in present}
    used: dict[str, str] = {}

    def swap(value: Any) -> Any:
        if isinstance(value, str) and value in unique:
            used[value] = unique[value]
            return unique[value]
        if isinstance(value, str) and value not in present and (read := read_name(value, entry)) is not None:
            used[value] = read
            return read
        return value

    result = dict(arguments)
    for spec in capability.parameters:
        if spec.kind in COLUMN_KINDS and spec.name in result:
            value = result[spec.name]
            result[spec.name] = [swap(item) for item in value] if isinstance(value, list) else swap(value)
    return result, [swap(item) for item in scope], used


def renamed_sentence(used: dict[str, str]) -> str:
    """Fixed English sentence on the names read as columns of the table (names only, no number)."""
    return "Names read as columns of the summary table: " + "; ".join(
        f"'{source}' as '{target}'" for source, target in used.items()) + "."


def different_exposure(entry: TableEntry, column: str | None) -> str | None:
    """The fixed warning of a C chart on a count or a sum per row of the table when the rows behind them differ."""
    low, high = entry.meta["rows_per_group"]
    described = entry.meta["columns"].get(column or "", "")
    if low == high or not described.startswith(("rows with label", "sum")):
        return None
    return (f"The rows of the summary table {entry.ref} come from different numbers of rows of the dataset (from "
            f"{low} to {high}): the C chart assumes the same opportunity for defects in each; with a different "
            "exposure the u chart would be needed, which this application does not have.")
