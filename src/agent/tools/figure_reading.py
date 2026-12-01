"""Readings of the figures of the analysis panels (chart reading plan, phases B and C).

Each function returns the metrics, tables and sentences one tool adds to its result; the numbers come from
`src/eda/shape_descriptors.py`, the sentences from `src/agent/chart_reading.py`. The existing results are untouched.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent import chart_reading as reading
from src.agent.tools.common import frame_records, json_safe
from src.agent.tools.graphics_tools import MAX_GROUP_ROWS, _measures, _series
from src.eda import shape_descriptors as shapes


def with_reading(text: str, sentences: list[str]) -> str:
    """The existing interpretation unchanged, then the reading."""
    return " ".join(part for part in (text.strip(), *sentences) if part)


def distribution_reading(values: np.ndarray, rejected: bool | None) -> dict[str, Any]:
    """Histogram with normal curve and Q-Q plot of one sample: bars shared with the figure, quantiles and reading.
    `rejected` is the decision of the normality test the reading may refer to (None: no reference)."""
    values = np.asarray(values, dtype=float)
    bins = shapes.histogram_bins(values)
    counts = shapes.bin_counts(values, bins["edges"])
    measures = shapes.distribution_measures(values, counts)
    qq = shapes.qq_reading(values)
    table = pd.DataFrame({"bin_from": bins["edges"][:-1], "bin_to": bins["edges"][1:], "count": counts,
                          "percent": np.round(100 * counts / len(values), 1)})
    return {
        "metrics": {"n_peaks": measures["n_peaks"], "n_bins": bins["n_bins"], "bin_width": bins["size"]},
        "tables": {"histogram_bins": frame_records(table), "qq_quantiles": json_safe(qq["rows"]),
                   "shape_measures": _measures({"correlation of the Q-Q points with their straight line": qq["line_r"],
                                                "skewness": measures["skewness"],
                                                "excess kurtosis": measures["kurtosis"]})},
        "sentences": reading.qq_sentences(qq, measures, rejected),
        "bins": {"start": bins["start"], "end": bins["end"], "size": bins["size"]},
        "tails": reading.qq_tails(qq) if qq["rows"] else None,
    }


DISTRIBUTION_NULLS = {"n_peaks": "At least 50 values are needed to count the peaks of the histogram."}


def group_box_reading(values: pd.Series, groups: pd.Series, test: str, equal_var: bool = False,
                      order: list[Any] | None = None) -> dict[str, Any]:
    """Box plot by group of a comparison: boxes as drawn (the 20 most numerous groups), spreads, shapes, reading."""
    rows = shapes.group_boxes(values, groups, order)
    total = len(rows)
    if order is None:
        rows = sorted(rows, key=lambda row: -row["n"])[:MAX_GROUP_ROWS]
    spreads = [row["std"] for row in rows if row["std"]]
    table = [{key: value for key, value in row.items() if key != "skewness"} for row in rows]
    return {
        "metrics": {"spread_ratio": max(spreads) / min(spreads) if len(spreads) >= 2 else None},
        "tables": {"group_shape": json_safe(table),
                   "shape_measures": _measures({f"skewness [{row['group']}]": row["skewness"] for row in rows})},
        "sentences": reading.group_box_sentences(rows, test, equal_var, total),
    }


GROUP_NULLS = {"spread_ratio": "At least two groups with a non-zero standard deviation are needed."}


def paired_figure_reading(before: pd.Series, after: pd.Series, wilcoxon: bool) -> dict[str, Any]:
    """Before/after chart: pairs going up, down or staying, quartiles and shape of the differences, reading."""
    m = shapes.paired_reading(before, after)
    keys = ("n_increased", "n_decreased", "n_unchanged", "diff_median", "diff_q1", "diff_q3")
    return {
        "metrics": {key: m[key] for key in keys},
        "tables": {"shape_measures": _measures({"skewness of the differences": m["diff_skewness"],
                                                "correlation between before and the difference": m["corr_before_difference"]})},
        "sentences": reading.paired_sentences(m, wilcoxon),
    }


LINES_WORDS = {"parallel": "roughly parallel", "crossing": "crossing", "not_parallel": "not parallel, not crossing",
               "too_few": "too few complete lines"}


def interaction_reading(data: pd.DataFrame, y_col: str, factor_a: str, factor_b: str) -> dict[str, Any]:
    """Interaction chart: mean of every cell, the lines of B across the levels of A and whether they are parallel."""
    cells = shapes.cell_means(data, y_col, factor_a, factor_b)
    profile = shapes.interaction_profile(cells)
    label, reversal = reading.interaction_label(profile), reading.effect_reversal(profile)
    return {
        "metrics": {"lines_reading": LINES_WORDS[label], "effect_reversal": reversal},
        "tables": {"cell_means": frame_records(cells), "interaction_lines": json_safe(profile["lines"][:MAX_GROUP_ROWS]),
                   "shape_measures": _measures({"range of the cell means": profile["mean_range"],
                                                "largest difference between the steps of two lines": profile["step_spread"],
                                                "largest crossing between two lines": profile["crossing"]})},
        "sentences": reading.interaction_sentences(profile, label, reversal, factor_a, factor_b),
    }


INTERACTION_NULLS = {"effect_reversal": "At least two levels of the second factor with a mean at the first and the last "
                                        "level of the first factor are needed."}


def fmea_reading(ranked: pd.DataFrame) -> dict[str, Any]:
    """Failure modes with severity 9 or 10, above all those outside the High RPN class."""
    rows = ranked[["failure_mode", "severity", "rpn", "criticality_class"]].to_dict(orient="records")
    return {"metrics": {"high_severity_count": int((ranked["severity"] >= reading.HIGH_SEVERITY).sum())},
            "sentences": reading.fmea_sentences(rows)}


# ---------------------------------------------------------------- phase C: residuals and control charts
RESIDUAL_METRICS = ("residual_sd", "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3",
                    "residual_bend", "residual_fan", "residual_n_peaks")
RESIDUAL_NULLS = {
    "residual_sd": "No residual degrees of freedom, or every residual is zero.",
    "n_distinct_fitted": "Saturated model: no residuals to read.",
    "n_std_residual_above_2": "No residual degrees of freedom, or every residual is zero.",
    "n_std_residual_above_3": "No residual degrees of freedom, or every residual is zero.",
    "residual_bend": "No smooth line of the residuals (fewer than 20 residuals or 5 distinct fitted values, or one "
                     "column per group).",
    "residual_fan": "No smooth line of the residuals (fewer than 20 residuals or 5 distinct fitted values, or one "
                    "column per group).",
    "residual_n_peaks": "At least 50 residuals are needed to look for separate peaks.",
}


def residual_figure_reading(fitted: Any, residuals: Any, residual_df: int, groups: Any = None,
                            plot: str | None = "residual Q-Q plot") -> dict[str, Any]:
    """Residuals against fitted values and their Q-Q plot: smooth line or columns, large residuals, quantiles, reading.
    With no residual degrees of freedom (saturated model) only the sentence that says so."""
    if residual_df <= 0:
        return {"metrics": {key: None for key in RESIDUAL_METRICS},
                "tables": {"residual_curve": [], "qq_quantiles": []}, "measures": [],
                "sentences": reading.residual_sentences(None)}
    r = shapes.residual_reading(fitted, residuals, residual_df, groups)
    curve = r["curve"] or {}
    usable = r["residual_sd"] is not None
    metrics = {"residual_sd": r["residual_sd"], "n_distinct_fitted": r["n_distinct_fitted"],
               "n_std_residual_above_2": r["n_std_residual_above_2"] if usable else None,
               "n_std_residual_above_3": r["n_std_residual_above_3"] if usable else None,
               "residual_bend": reading.residual_bend(r) is not None if curve and usable else None,
               "residual_fan": reading.fan_declared(curve) if curve and usable else None,
               "residual_n_peaks": r["distribution"]["n_peaks"]}
    measures = _measures({
        "largest distance of the smooth line of the residuals from zero, in residual SD": r.get("bend_sd"),
        "fan ratio of the residuals": curve.get("fan_ratio"),
        "correlation of consecutive residuals (row order)": r["lag1"],
        "correlation of the residual Q-Q points with their straight line": r["qq"]["line_r"],
        "skewness of the residuals": r["distribution"]["skewness"],
        "excess kurtosis of the residuals": r["distribution"]["kurtosis"]})
    return {"metrics": metrics, "tables": {"residual_curve": json_safe(r["rows"]), "qq_quantiles": json_safe(r["qq"]["rows"])},
            "measures": measures, "sentences": reading.residual_sentences(r, plot)}


CHART_NOUNS = {"imr_chart": "individual values", "xbar_r_chart": "subgroup means", "p_chart": "proportions",
               "c_chart": "counts"}
CHART_NULLS = {
    "total_change": "The reading states no gradual trend (or fewer than 8 points).",
    "repeat_every_points": "No regular repetition found.",
    "n_spikes": "At least 8 points are needed.",
    "share_within_1_sigma_pct": "At least 25 points and limits of non-zero width are needed.",
    "zone_reading": "At least 25 points and limits of non-zero width are needed.",
}


def control_chart_reading(values: Any, center: float, sigma: Any, capability_id: str) -> dict[str, Any]:
    """Pattern of the plotted points within the limits, in the order of the chart (positions 1…n as on its X axis):
    blocks, gradual trend, segments with different means, repetition, isolated points (plan A5 without calendar) and the
    share of points within 1, 2 and 3 sigma of the centre line. It adds no signal rule (plan D10)."""
    v =np.asarray(values, dtype=float)
    positions = pd.Series(np.arange(1, len(v) + 1))
    series, label, lag = _series(positions, pd.Series(v))
    if len(v) >= 8 and np.ptp(v) == 0:
        label = "flat"
    zones = shapes.zone_shares(v, center, sigma)
    trend = series["metrics"].get("total_change")
    metrics = {"pattern_reading": label, "n_steps": len(series["steps"]), "repeat_every_points": lag,
               "n_spikes": series["metrics"].get("n_spikes"),
               "total_change": trend if label in ("trend", "both") else None,
               "share_within_1_sigma_pct": zones["within_1_pct"], "zone_reading": reading.zone_label(zones)}
    measures = _measures({**series["measures"], "slope per point of the straight line": series["metrics"].get("slope_per_unit"),
                          "total change along the chart": trend})
    return {"metrics": metrics,
            "tables": {"series_blocks": json_safe(series["blocks"]), "series_steps": json_safe(series["steps"]),
                       "series_spikes": json_safe(series["spikes"]), "zone_shares": zones["rows"],
                       "shape_measures": measures},
            "sentences": reading.control_pattern_sentences(series, label, lag, zones, CHART_NOUNS[capability_id])}


def nulls(metrics: dict[str, Any], reasons: dict[str, str]) -> dict[str, str]:
    return {key: reasons[key] for key, value in metrics.items() if value is None and key in reasons}
