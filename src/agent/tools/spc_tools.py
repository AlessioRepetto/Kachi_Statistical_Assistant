from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent import chart_reading as reading
from src.agent.checks_quality import order_basis
from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent.tools.figure_reading import CHART_NULLS, control_chart_reading, distribution_reading, nulls, with_reading
from src.eda import shape_descriptors as shapes
from src.quality.capability import calculate_capability, interpret_capability
from src.quality.control_charts import (
    calculate_c_chart,
    calculate_imr_chart,
    calculate_p_chart,
    calculate_xbar_r_chart,
    interpret_control_chart,
)


SIGNAL_NOTE = (" Signals computed by the implemented rules ({rules}); the absence of signals does not prove stability in the "
               "general sense and the 'index' column indicates the position (from 0) in the ordered sequence. The order was "
               "declared by the user ({basis}).")


def _order_column(arguments: dict[str, Any]) -> str | None:
    return arguments["order_col"] if arguments["order_mode"] == "column" else None


# Correction of 11 December 2026 (caso_P_periodo_settimana): each signal is written with its point, as on the X axis,
# and its value of the order, so that whoever reads the result never rebuilds a date or a row from a position.
SIGNALS = " Signals, each at its point (numbered from 1 as on the X axis of the chart) with its value of the order: {points}."
SIGNALS_HEAD = SIGNALS.split(":")[0]
XBAR_S_HEAD = " Subgroups of different sizes ("  # the start of the note of the Xbar-S chart, right after the signals


def signals_length(text: str) -> int:
    """The length of the signals sentence this module wrote in an interpretation (0 without it): it starts with
    `SIGNALS_HEAD` and ends where the fixed note after it starts (`SIGNAL_NOTE`, or the Xbar-S note before it). Used by
    whoever fits a result in a size limit, so that the limit grows with the signals (limits follow content)."""
    start = text.find(SIGNALS_HEAD) if isinstance(text, str) else -1
    if start < 0:
        return 0
    ends = [i for head in (XBAR_S_HEAD, SIGNAL_NOTE.split("(")[0]) if (i := text.find(head, start + 1)) >= 0]
    return (min(ends) if ends else len(text)) - start


SIGNAL_RULES = {"Point beyond control limits": "beyond the control limits",
                "8 points on same side of center line": "the 8th or later point in a row on the same side of the centre line"}


def _shown(value: Any) -> str:
    """A value of the order as a person reads it: a day without a time as its date, a whole number without decimals."""
    if isinstance(value, pd.Timestamp) or isinstance(value, np.datetime64):
        stamp = pd.Timestamp(value)
        return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else str(stamp)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value.item() if isinstance(value, np.generic) else value)


def _table_rows(data: pd.DataFrame, column: str) -> np.ndarray:
    """The rows of the table (numbered from 1) that have a numeric value in `column`, in the order of the table: with the
    row order they are the points of the chart, one by one."""
    values = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return np.flatnonzero(values.notna().to_numpy()) + 1


def _signals(charts: list[tuple[str, pd.DataFrame]], places: list[str]) -> str:
    """The sentence of the signals: for each chart its name, and for each signal its point, its value of the order
    (`places`, one for each point of the chart, in its order) and its rule. `charts`: (name, violations, whose column
    `index` is the position of the point from 0). Consecutive points of the same rule are written as one stretch, with
    the value of the order of its first and last point: every point between them is a signal, nothing is left out.
    Empty without signals."""
    parts = []
    for name, violations in charts:
        if violations is None or violations.empty:
            continue
        for rule, rows in violations.groupby("rule", sort=False):
            positions = sorted({int(position) for position in rows["index"]})
            stretches = []
            for position in positions:
                if stretches and position == stretches[-1][1] + 1:
                    stretches[-1][1] = position
                else:
                    stretches.append([position, position])
            said = SIGNAL_RULES.get(str(rule), str(rule))
            for first, last in stretches:
                parts.append(f"{name}point {first + 1}, {places[first]} ({said})" if first == last else
                             f"{name}points {first + 1} to {last + 1}, from {places[first]} to {places[last]} ({said})")
    return SIGNALS.format(points="; ".join(parts)) if parts else ""


def _row_places(data: pd.DataFrame, frame: pd.DataFrame, arguments: dict[str, Any], column: str) -> list[str]:
    """The value of the order of each point of a chart of single rows (I-MR, C): the order column, or the row of the
    table with the row order."""
    order = _order_column(arguments)
    if order:
        return [f"`{order}` = {_shown(value)}" for value in frame[order]]
    return [f"row {row} of the table" for row in _table_rows(data, column)]


def imr_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Build an I-MR control chart for individual measurements in a declared order.

    Use this tool only when the user states that the observations are individual measurements and
    declares their order: `order_mode` is `column` (with the numeric or date column `order_col`) or
    `row_order` (rows already chronological, an unverifiable declaration). Required input is
    `value_col` with at least three finite values. Ties in the order column that change the sequence
    are blocked; missing values are excluded and reported. Do not use it for subgroups, proportions
    or defect counts.

    It calls the existing deterministic `calculate_imr_chart` and returns the individual and
    moving-range limits, the violations of the implemented rules (an empty table is a valid result)
    and the existing interpretation. Control limits come from the moving range; process capability
    is not assessed.
    It adds what the chart draws within the limits, in the order of the chart (points numbered from 1
    as on its X axis): up to 10 blocks (`series_blocks`), a gradual trend or up to 3 points where the
    mean changes into a segment with a different mean (`series_steps`), a regular repetition, isolated
    points (`series_spikes`, at most 5 positions), the share of points within 1, 2 and 3 sigma of the
    centre line against a normal distribution (`zone_shares`, from 25 points; sigma from the moving range, as the limits),
    `shape_measures` and a reading in plain visual words. This is a description, not a signal: no
    signal rule is added and the signals and limits are unchanged.
    """
    result = calculate_imr_chart(data, arguments["value_col"], _order_column(arguments))
    limits_i, limits_mr = result["individual_limits"], result["mr_limits"]
    violations_i, violations_mr = result["violations_individual"], result["violations_mr"]
    metrics = {"n": int(len(result["values"])), "center": limits_i["center"], "ucl": limits_i["ucl"],
               "lcl": limits_i["lcl"], "sigma": limits_i["sigma"], "mr_center": limits_mr["center"],
               "mr_ucl": limits_mr["ucl"], "mr_lcl": limits_mr["lcl"],
               "violations_individual_count": int(len(violations_i)), "violations_mr_count": int(len(violations_mr)),
               "violations_total": int(len(violations_i) + len(violations_mr)), "order_basis": order_basis(arguments)}
    pattern = control_chart_reading(result["values"], limits_i["center"], limits_i["sigma"], "imr_chart")
    metrics = {**metrics, **pattern["metrics"]}
    note = SIGNAL_NOTE.format(rules="I chart: points outside the limits and 8 consecutive points on the same side; MR chart: points outside the limits",
                              basis=order_basis(arguments))
    # a moving range is drawn at the later of its two points: its index is that point
    signals = _signals([("I chart, ", violations_i), ("MR chart, moving range ending at ", violations_mr)],
                       _row_places(data, result["data"], arguments, arguments["value_col"]))
    return AgentToolResult(
        capability_id="imr_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"individual_limits": [json_safe(limits_i)], "mr_limits": [json_safe(limits_mr)],
                           "violations_individual": frame_records(violations_i),
                           "violations_mr": frame_records(violations_mr), **pattern["tables"]},
        null_reasons=nulls(metrics, CHART_NULLS),
        deterministic_interpretation=with_reading(interpret_control_chart(result) + signals + note, pattern["sentences"]),
        artifacts={"result": result, "value_col": arguments["value_col"]},
    )


def xbar_r_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Build the chart of the subgroup means: Xbar-R for rational subgroups of the same size from 2 to 10; Xbar-S
    (limits of each subgroup computed with its own size) when the sizes differ, for example after missing values, or
    are larger than 10.

    Use this tool only when the user states that the observations form rational subgroups
    (`rational_subgroups_confirmed`) identified by `subgroup_col`, and declares the order of the
    subgroups (`order_mode` column or row_order). Required input is `value_col`. Validation requires
    at least two subgroups of the same size between 2 and 10; ties in the order column across
    different subgroups are blocked. Do not use it for individual measurements, proportions or
    counts, and do not treat a datetime column alone as proof of rational subgroups.

    It calls the existing deterministic `calculate_xbar_r_chart` and returns the subgroup summary,
    the Xbar and R limits, the violations of the implemented rules (possibly empty) and the existing
    interpretation. Process capability is not assessed.
    It adds what the chart draws within the limits, in the order of the chart (points numbered from 1
    as on its X axis): up to 10 blocks (`series_blocks`), a gradual trend or up to 3 points where the
    mean changes into a segment with a different mean (`series_steps`), a regular repetition, isolated
    points (`series_spikes`, at most 5 positions), the share of points within 1, 2 and 3 sigma of the
    centre line against a normal distribution (`zone_shares`, from 25 points; sigma of the subgroup means from the same limits, (UCL - centre) / 3),
    `shape_measures` and a reading in plain visual words. This is a description, not a signal: no
    signal rule is added and the signals and limits are unchanged.
    """
    result = calculate_xbar_r_chart(data, arguments["value_col"], arguments["subgroup_col"], _order_column(arguments))
    if result["chart_type"] == "Xbar-S":
        return _xbar_s_result(result, arguments, data)
    limits_x, limits_r = result["xbar_limits"], result["r_limits"]
    violations_x, violations_r = result["violations_xbar"], result["violations_r"]
    metrics = {"n_subgroups": int(len(result["summary"])), "subgroup_size": int(result["n"]),
               "xbar_center": limits_x["center"], "xbar_ucl": limits_x["ucl"], "xbar_lcl": limits_x["lcl"],
               "r_center": limits_r["center"], "r_ucl": limits_r["ucl"], "r_lcl": limits_r["lcl"],
               "violations_xbar_count": int(len(violations_x)), "violations_r_count": int(len(violations_r)),
               "violations_total": int(len(violations_x) + len(violations_r)), "order_basis": order_basis(arguments),
               "chart_type": "Xbar-R", "subgroup_sizes": f"{int(result['n'])}", "s_center": None, "s_ucl": None,
               "s_lcl": None}
    pattern = control_chart_reading(result["summary"]["xbar"], limits_x["center"],
                                    (limits_x["ucl"] - limits_x["center"]) / 3, "xbar_r_chart")
    metrics = {**metrics, **pattern["metrics"]}
    note = SIGNAL_NOTE.format(rules="Xbar chart: points outside the limits and 8 consecutive points on the same side; R chart: points outside the limits",
                              basis=order_basis(arguments))
    signals = _signals([("Xbar chart, ", violations_x), ("R chart, ", violations_r)],
                       _subgroup_places(data, result["summary"], arguments))
    return AgentToolResult(
        capability_id="xbar_r_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"summary": frame_records(result["summary"]),
                           "limits": json_safe([{"chart": "Xbar", **limits_x}, {"chart": "R", **limits_r}]),
                           "violations_xbar": frame_records(violations_x), "violations_r": frame_records(violations_r),
                           "violations_s": [], **pattern["tables"]},
        null_reasons=nulls(metrics, {**CHART_NULLS, **R_CHART_NULLS}),
        deterministic_interpretation=with_reading(interpret_control_chart(result) + signals + note, pattern["sentences"]),
        artifacts={"result": result, "value_col": arguments["value_col"], "subgroup_col": arguments["subgroup_col"]},
    )


R_CHART_NULLS = {name: "Subgroups of the same size from 2 to 10: the chart of the ranges (R) is used, not of the "
                       "standard deviations (S)." for name in ("s_center", "s_ucl", "s_lcl")}
S_CHART_NULLS = {**{name: "Subgroups of different sizes or larger than 10: the chart of the standard deviations (S) is "
                          "used, not of the ranges (R)." for name in ("r_center", "r_ucl", "r_lcl")},
                 "subgroup_size": "The subgroups do not all have the same size: see subgroup_sizes."}


def _subgroup_places(data: pd.DataFrame, summary: pd.DataFrame, arguments: dict[str, Any]) -> list[str]:
    """The value of the order of each point of the chart of the subgroup means: its subgroup, and the first value of the
    order column among its rows (with the row order, its first row of the table)."""
    subgroup, order, value = arguments["subgroup_col"], _order_column(arguments), arguments["value_col"]
    used = data[pd.to_numeric(data[value], errors="coerce").notna() & data[subgroup].notna()]
    if order:
        first = used.groupby(subgroup, sort=False)[order].min()
        where = {key: f"first `{order}` = {_shown(item)}" for key, item in first.items()}
    else:
        rows = pd.Series(np.flatnonzero(data.index.isin(used.index)) + 1, index=used.index)
        first = rows.groupby(used[subgroup], sort=False).min()
        where = {key: f"first row {item} of the table" for key, item in first.items()}
    return [f"`{subgroup}` = {_shown(key)}, {where[key]}" for key in summary[subgroup]]


def _xbar_s_result(result: dict, arguments: dict[str, Any], data: pd.DataFrame) -> AgentToolResult:
    """Xbar-S: the limits change with the size of each subgroup; the metrics give them at the most common size."""
    summary, limits_x, limits_s = result["summary"], result["xbar_limits"], result["s_limits"]
    violations_x, violations_s = result["violations_xbar"], result["violations_s"]
    sizes = ", ".join(f"{count} of {size}" for size, count in result["sizes"].items())
    metrics = {"n_subgroups": int(len(summary)), "subgroup_size": None, "subgroup_sizes": sizes,
               "chart_type": "Xbar-S", "xbar_center": limits_x["center"], "xbar_ucl": limits_x["ucl"],
               "xbar_lcl": limits_x["lcl"], "r_center": None, "r_ucl": None, "r_lcl": None,
               "s_center": limits_s["center"], "s_ucl": limits_s["ucl"], "s_lcl": limits_s["lcl"],
               "violations_xbar_count": int(len(violations_x)), "violations_r_count": int(len(violations_s)),
               "violations_total": int(len(violations_x) + len(violations_s)), "order_basis": order_basis(arguments)}
    sigma = result["sigma"] / np.sqrt(summary["n"].to_numpy(dtype=float))
    pattern = control_chart_reading(summary["xbar"], limits_x["center"], sigma, "xbar_r_chart")
    metrics = {**metrics, **pattern["metrics"]}
    note = (f" Subgroups of different sizes ({sizes}): the X-bar and S chart is used, with the limits of each "
            f"subgroup computed with its own size; the limits in the metrics are those of the subgroups of "
            f"{result['typical_size']}. violations_r_count counts the points of the S chart. "
            + SIGNAL_NOTE.format(rules="Xbar chart: points outside the limits of their subgroup and 8 consecutive "
                                       "points on the same side; S chart: points outside the limits of their subgroup",
                                 basis=order_basis(arguments)))
    signals = _signals([("Xbar chart, ", violations_x), ("S chart, ", violations_s)],
                       _subgroup_places(data, summary, arguments))
    return AgentToolResult(
        capability_id="xbar_r_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"summary": frame_records(summary),
                           "limits": json_safe([{"chart": "Xbar", **limits_x}, {"chart": "S", **limits_s}]),
                           "violations_xbar": frame_records(violations_x), "violations_r": [],
                           "violations_s": frame_records(violations_s), **pattern["tables"]},
        null_reasons=nulls(metrics, {**CHART_NULLS, **S_CHART_NULLS}),
        deterministic_interpretation=with_reading(interpret_control_chart(result) + signals + note, pattern["sentences"]),
        artifacts={"result": result, "value_col": arguments["value_col"], "subgroup_col": arguments["subgroup_col"]},
    )


def p_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Build a P control chart for the proportion of defective units.

    Use this tool only for defective units (not defect counts per unit). `input_mode` is explicit:
    `counts` (columns `defective_col` and `sample_size_col`: integer defectives not above a positive
    integer inspected total) or `bernoulli` (the rows of `defective_col` equal to `counted_label`, the
    value the user named, turned into 0/1 by `src/agent/counted_label.py` and aggregated by the values of
    the sample column given as `order_col`; row-level samples of size one are not allowed). The order
    is declared by the user; ties that change the sequence are blocked and incomplete rows are
    excluded and reported. Do not use it for variable-exposure counts (use C only with constant
    opportunity).

    It calls the existing deterministic `calculate_p_chart` and returns the per-sample proportions
    with variable limits, the violations (possibly empty) and the existing interpretation.
    It adds what the chart draws within the limits, in the order of the chart (points numbered from 1
    as on its X axis): up to 10 blocks (`series_blocks`), a gradual trend or up to 3 points where the
    mean changes into a segment with a different mean (`series_steps`), a regular repetition, isolated
    points (`series_spikes`, at most 5 positions), the share of points within 1, 2 and 3 sigma of the
    centre line against a normal distribution (`zone_shares`, from 25 points; the sigma of each sample, sqrt(p(1 - p)/n) with the centre line p, the formula of its limits),
    `shape_measures` and a reading in plain visual words. This is a description, not a signal: no
    signal rule is added and the signals and limits are unchanged.
    """
    mode = arguments["input_mode"]
    size_col = arguments.get("sample_size_col") if mode == "counts" else None
    result = calculate_p_chart(data, arguments["defective_col"], size_col, _order_column(arguments))
    frame = result["data"]
    sizes = frame[size_col] if size_col else frame["sample_size"]
    defectives = frame[arguments["defective_col"]]
    violations = result["violations"]
    metrics = {"input_mode": mode, "n_samples": int(len(frame)), "center": result["center"],
               "total_defectives": float(defectives.sum()), "total_inspected": float(sizes.sum()),
               "violations_total": int(len(violations)), "order_basis": order_basis(arguments)}
    pbar = result["center"]
    sigma = np.sqrt(pbar * (1 - pbar) / sizes.to_numpy(dtype=float))
    pattern = control_chart_reading(frame["p"], pbar, sigma, "p_chart")
    metrics = {**metrics, **pattern["metrics"]}
    note = SIGNAL_NOTE.format(rules="points outside the variable limits", basis=order_basis(arguments))
    if mode == "bernoulli":
        note += f" The rows counted were aggregated by the values of '{arguments['order_col']}'."
    order = _order_column(arguments)
    if order and order in frame.columns:
        places = [f"`{order}` = {_shown(value)}" for value in frame[order]]
    else:  # the samples are rows of the table, in its order (the row labels kept in `sample` or in the index)
        labels = frame["sample"] if "sample" in frame.columns else frame.index
        places = [f"row {data.index.get_loc(label) + 1} of the table" for label in labels]
    # the label of a signal in `frame`: its position there is its point
    signals = _signals([("", violations.assign(index=[frame.index.get_loc(label) for label in violations.index]))],
                       places)
    return AgentToolResult(
        capability_id="p_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"p_chart_data": frame_records(frame), "violations": frame_records(violations),
                           **pattern["tables"]},
        null_reasons=nulls(metrics, CHART_NULLS),
        deterministic_interpretation=with_reading(interpret_control_chart(result) + signals + note, pattern["sentences"]),
        artifacts={"result": result},
    )


def c_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Build a C control chart for defect counts per inspection unit of constant size.

    Use this tool only when the user confirms that the opportunity for defects is constant across
    units (`constant_opportunity_confirmed`) and declares the order of the units (`order_mode`
    column or row_order). Required input is `count_col`: integer non-negative counts for at least two
    units; incomplete rows are excluded and reported and ties in the order column that change the
    sequence are blocked. Do not use it with variable exposure or unit size, nor for proportions of
    defective units.

    With `label_col` and `counted_label` it runs, through `src/agent/counted_label.py`, on the rows of that
    column whose value is the label the user named (one count for each value of `order_col`); the result also
    gives the label, its rows and the table `label_counts`.

    It calls the existing deterministic `calculate_c_chart` and returns the limits, the violations of
    the implemented rules (possibly empty) and the existing interpretation.
    It adds what the chart draws within the limits, in the order of the chart (points numbered from 1
    as on its X axis): up to 10 blocks (`series_blocks`), a gradual trend or up to 3 points where the
    mean changes into a segment with a different mean (`series_steps`), a regular repetition, isolated
    points (`series_spikes`, at most 5 positions), the share of points within 1, 2 and 3 sigma of the
    centre line against a normal distribution (`zone_shares`, from 25 points; sigma = sqrt(c) with the centre line c, as the limits),
    `shape_measures` and a reading in plain visual words. This is a description, not a signal: no
    signal rule is added and the signals and limits are unchanged.
    """
    result = calculate_c_chart(data, arguments["count_col"], _order_column(arguments))
    limits, violations = result["limits"], result["violations"]
    metrics = {"n_units": int(len(result["data"])), "center": limits["center"], "ucl": limits["ucl"],
               "lcl": limits["lcl"], "total_defects": float(result["data"][arguments["count_col"]].sum()),
               "violations_total": int(len(violations)), "order_basis": order_basis(arguments)}
    pattern = control_chart_reading(result["data"][arguments["count_col"]], limits["center"], np.sqrt(limits["center"]),
                                    "c_chart")
    metrics = {**metrics, **pattern["metrics"]}
    note = SIGNAL_NOTE.format(rules="points outside the limits and 8 consecutive points on the same side", basis=order_basis(arguments))
    signals = _signals([("", violations)], _row_places(data, result["data"], arguments, arguments["count_col"]))
    return AgentToolResult(
        capability_id="c_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"limits": [json_safe(limits)], "violations": frame_records(violations), **pattern["tables"]},
        null_reasons=nulls(metrics, CHART_NULLS),
        deterministic_interpretation=with_reading(interpret_control_chart(result) + signals + note, pattern["sentences"]),
        artifacts={"result": result, "count_col": arguments["count_col"]},
    )


NULL_REASONS = {
    "lsl": "Lower limit not provided.",
    "usl": "Upper limit not provided.",
    "target": "Target not provided.",
    "cp": "Cp requires both specification limits: with a single limit it is not defined.",
    "pp": "Pp requires both specification limits: with a single limit it is not defined.",
    "estimated_sigma_level": "The sigma level is not defined when the estimated DPMO is 0 or 1,000,000.",
    "normality_statistic": "The normality test is not computed beyond 5000 observations.",
    "normality_p_value": "The normality test is not computed beyond 5000 observations.",
    "observed_below_lsl": "Lower limit not provided.",
    "observed_ppm_below_lsl": "Lower limit not provided.",
    "observed_above_usl": "Upper limit not provided.",
    "observed_ppm_above_usl": "Upper limit not provided.",
    "estimated_ppm_below_lsl": "Lower limit not provided.",
    "estimated_ppm_above_usl": "Upper limit not provided.",
    "mean_offset_from_center_sd": "The centre of the limits requires both specification limits.",
    "mean_offset_from_center_pct": "The centre of the limits requires both specification limits.",
    "n_peaks": "At least 50 values are needed to count the peaks of the histogram.",
}


def normal_capability_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Estimate normal-process capability indices against user-provided specification limits.

    Use this tool when the user provides at least one specification limit: `lsl` and/or `usl`
    (with `lsl` below `usl` when both are given) and optionally `target`, for the numeric column
    `value_col` (at least five finite values with positive standard deviation). Optional inputs are
    `cpk_threshold` (default 1.33) and `alpha` (default 0.05, used only by the interpretation
    caution on normality). The indices are conditional estimates: process stability is NOT verified
    and the assumption of a normal distribution is only screened. Do not use it to certify capability
    or stability.

    It calls the existing deterministic `calculate_capability` and `interpret_capability`. The
    implementation uses a single overall standard deviation, so Cp equals Pp and Cpk equals Ppk (no
    within-subgroup estimate). Cp/Pp are null with one limit and the sigma level is null at the edges,
    each with an explicit reason. It adds what the panel figures draw: the values observed outside the
    limits (count and ppm, next to the normal estimate `estimated_dpmo` and its part beyond each limit),
    the position of the mean between the limits (in standard deviations and % of the tolerance, with
    both limits), every bar of
    the histogram (`histogram_bins`) with its number of peaks, the Q-Q quantiles (`qq_quantiles`),
    `shape_measures` and a reading in plain visual words.
    """
    threshold, alpha = arguments["cpk_threshold"], arguments["alpha"]
    lsl, usl = arguments["lsl"], arguments["usl"]
    result = calculate_capability(data, arguments["value_col"], lsl=lsl, usl=usl, target=arguments["target"])
    row = result["summary"].iloc[0].to_dict()
    values = result["values"].to_numpy(dtype=float)
    figures = distribution_reading(values, None)
    spec = shapes.spec_reading(values, lsl, usl)
    summary = json_safe({**row, "cpk_threshold": threshold, "alpha": alpha, "stability_verified": False})
    metrics = {**summary, **json_safe(spec), **json_safe(figures["metrics"]),
               "optimistic_estimate_beyond": reading.optimistic_sides(figures["tails"], lsl, usl)}
    reasons = {key: reason for key, reason in NULL_REASONS.items() if metrics.get(key) is None}
    interpretation = (interpret_capability(result, cpk_threshold=threshold, alpha=alpha)
                      + " With a single overall standard deviation Cp equals Pp and Cpk equals Ppk.")
    sentences = [*reading.capability_sentences(spec, int(row["n"]), float(row["estimated_dpmo"]), figures["tails"], lsl, usl),
                 *figures["sentences"]]
    return AgentToolResult(
        capability_id="normal_capability",
        key_metrics=metrics,
        tables_as_records={"capability_summary": [summary], **figures["tables"]},
        warnings=["Process stability is not verified by this analysis: the indices are conditional estimates "
                  "(control chart and normality do not prove capability)."],
        null_reasons=reasons,
        deterministic_interpretation=with_reading(interpretation, sentences),
        artifacts={"result": result, "value_col": arguments["value_col"], "bins": figures["bins"]},
    )
