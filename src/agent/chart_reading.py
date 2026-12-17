"""Fixed English sentences that read what an exploratory chart shows (chart reading plan, phase A).

The thresholds of the plan (D5, section 2.4) and those tuned on the collaudo datasets are the constants below.
Nothing here computes a statistic: the numbers come from `src/eda/shape_descriptors.py` and are only compared with
the thresholds. Sentences describe the chart in plain visual words (plan 2.5): they never name the technical measures
behind a reading nor quote their values, which go to the `shape_measures` table.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

SKEW_MODERATE, SKEW_MARKED = 0.5, 1.0
KURTOSIS_HEAVY, KURTOSIS_LIGHT = 1.0, -1.0
DISCRETE_MAX_DISTINCT = 10
LIMIT_SHARE_PCT = 10.0
DOMINANT_SHARE_PCT = 50.0
CORR_MODERATE, CORR_STRONG = 0.3, 0.7
XI_MIN = 0.3
CURVE_GAIN_MIN = 0.15
CURVE_TOLERANCE = 0.05
U_ARM = 0.10
LEVEL_EARLY, LEVEL_LATE = 0.5, 0.15
STACKED_X_SHARE = 0.8
MIN_DISTINCT_X = 5
OFF_TREND_MAX_SHARE = 0.05
ONE_POINT_CHANGE = 0.2
FAN_RATIO = 3.0
CLUMPY_MIN = 0.7  # tuned on 22 shapes x 10 draws (LOG 2026-10-22): 0.5 found clouds in parabolas and rings
CLUMPY_MIN_SMALL = 0.8  # below SMALL_CLOUD_N pairs, with the counts of tree and grid equal
SMALL_CLOUD_N = 100
MISFIT_MAX = 2.0  # the curve follows the points: no band of X has a median residual beyond 2 median residuals
BEND = 0.12  # distance of the monotone curve from its chord, as a share of its rise, to call it bent
S_BEND = 0.08
BEND_GAIN = 0.03  # and the curve explains at least this much more than the line
STRIATED_MIN = 0.4
STRIPE_SHARE_MIN = 0.45
RING_CENTRE_MAX_PCT = 2.0
RING_SIDE_MIN_PCT = 3.0
FAR_POINTS_MAX_SHARE = 0.10
TREND_CHANGE_SD = 1.0
TREND_TAU = 0.3
STEP_OR_TREND_MARGIN = 0.05
REPEAT_MIN = 0.3
CALENDAR_SHARE = 0.10
CALENDAR_CHANCE_FACTOR = 3.0  # also 3 times the share expected by chance, (levels - 1) / (points - 1)
SPREAD_RATIO = 2.0
IRREGULAR_GAPS_SHARE = 0.10
NONLINEAR_GAP = 0.2
MAX_NONLINEAR_PAIRS = 10
MAX_STRONG_PAIRS = 5
MIN_SMALL_GROUP = 5
MIN_SHAPE = 8
QQ_TAIL = 0.5  # gap, in standard deviations, between observed and normal quantile at 1%/99% (or 5%/95%)
BEFORE_CHANGE_CORR = 0.3
PARALLEL_SHARE = 0.10  # lines of the interaction chart: tolerance as a share of the range of the cell means
HIGH_SEVERITY = 9
MAX_LISTED = 5

BENT_RISING = ("rises_then_levels", "flat_then_rises", "rises_faster", "rises_slower", "s_rising", "rises_curved")
BENT_FALLING = ("falls_then_levels", "flat_then_falls", "falls_faster", "falls_slower", "s_falling", "falls_curved")
# shapes the curve can declare on its own (with xi and a clear gain); the other bends only qualify a line
CURVED = ("u", "inverted_u", "rises_then_levels", "falls_then_levels", "flat_then_rises", "flat_then_falls")
RISING = ("rising", *BENT_RISING)
FALLING = ("falling", *BENT_FALLING)
CALENDAR_WORDS = {"month": "month", "weekday": "day of the week", "hour": "hour of the day"}


def fmt(value: Any) -> str:
    """Number or position as cited in a sentence (at most 4 significant digits, no exponent)."""
    if value is None:
        return "n/a"
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        stamp = pd.Timestamp(value)
        return stamp.strftime("%Y-%m-%d") if stamp == stamp.normalize() else stamp.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, str):
        return value
    number = float(value)
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    if abs(number) >= 1000:
        return str(int(round(number)))
    text = f"{number:.4g}"
    return text if "e" not in text else f"{number:.6f}".rstrip("0").rstrip(".")


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _there(count: int, singular: str, plural: str | None = None) -> str:
    return f"There {'is' if count == 1 else 'are'} {_plural(count, singular, plural)}"


def _names(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------- histogram and box plot
def distribution_sentences(m: dict[str, Any], groups: list[dict[str, Any]] | None = None) -> list[str]:
    """Symmetry, tails, peaks, outer values, stepped data, values piled at one end; group order by median."""
    n = m["n_values"]
    if n < 8:
        return [f"There are too few values ({n}) to describe the shape of the distribution: at least 8 are needed."]
    sentences = []
    if m["n_distinct"] <= DISCRETE_MAX_DISTINCT and m["n_distinct"] < n / 2:
        sentences.append(f"There are only {m['n_distinct']} distinct values: the bars show steps rather than a smooth shape.")
    skew, centre = m.get("skewness"), f"(mean {fmt(m['mean'])}, median {fmt(m['median'])})"
    if skew is not None:
        side = "high" if skew > 0 else "low"
        if abs(skew) < SKEW_MODERATE:
            sentences.append(f"The bars are roughly symmetric around the centre {centre}.")
        elif abs(skew) <= SKEW_MARKED:
            sentences.append(f"The bars have a moderately longer tail towards {side} values {centre}.")
        else:
            sentences.append(f"The bars have a long tail towards {side} values {centre}.")
    kurtosis = m.get("kurtosis")
    if kurtosis is not None and kurtosis > KURTOSIS_HEAVY:
        sentences.append("The most extreme values lie further out than a normal distribution would place them.")
    elif kurtosis is not None and kurtosis < KURTOSIS_LIGHT:
        sentences.append("The bars are flatter than a bell curve, with short tails.")
    if m.get("n_peaks") is None:
        sentences.append("There are too few values to count the peaks of the bars (at least 50 are needed).")
    elif m["n_peaks"] >= 2:
        sentences.append(f"The bars show {m['n_peaks']} separate peaks: the values may come from a mix of different "
                         "groups or conditions.")
    else:
        sentences.append("The bars show a single peak.")
    low, high = m["n_outliers_low"], m["n_outliers_high"]
    if low or high:
        parts = [f"{low} on the left (low values)" if low else "", f"{high} on the right (high values)" if high else ""]
        sentences.append(f"In the box drawn above the bars, {_plural(low + high, 'value')} "
                         f"{'lies' if low + high == 1 else 'lie'} beyond the whiskers: {_names([part for part in parts if part])}.")
    for key, end in (("share_at_min_pct", "lowest"), ("share_at_max_pct", "highest")):
        if m["n_distinct"] > DISCRETE_MAX_DISTINCT and m[key] >= LIMIT_SHARE_PCT:
            sentences.append(f"The values pile up at the {end} end: {fmt(m[key])}% of them are exactly at the {end} "
                             "value, as if they stopped at a limit.")
    if groups:
        sentences.append(_group_order(groups) + " The bars of the groups are stacked.")
    return sentences


def _group_order(groups: list[dict[str, Any]]) -> str:
    ordered = sorted(groups, key=lambda row: row["median"])
    if len(ordered) <= 5:
        return "By median, from lowest to highest: " + ", ".join(f"{row['group']} ({fmt(row['median'])})" for row in ordered) + "."
    return (f"By median the groups go from {ordered[0]['group']} ({fmt(ordered[0]['median'])}) to "
            f"{ordered[-1]['group']} ({fmt(ordered[-1]['median'])}).")


def box_sentences(rows: list[dict[str, Any]], grouped: bool, n_groups_total: int) -> list[str]:
    """Order by median, boxes that do not overlap, different widths, points beyond the whiskers, small groups."""
    sentences = []
    if grouped and len(rows) > 1:
        sentences.append(_group_order(rows))
        separate = [(a, b) for a in rows for b in rows if a["q3"] < b["q1"]]
        if separate:
            pairs = [f"{a['group']} and {b['group']}" for a, b in sorted(separate, key=lambda p: p[0]["q3"] - p[1]["q1"])[:3]]
            sentences.append(f"The boxes of {'; '.join(pairs)} do not overlap: the middle half of the values of the second "
                             "group lies entirely above that of the first (a description, not a test).")
        widths = [row for row in rows if row["iqr"] > 0]
        if len(widths) >= 2:
            narrow, wide = min(widths, key=lambda r: r["iqr"]), max(widths, key=lambda r: r["iqr"])
            if wide["iqr"] / narrow["iqr"] >= SPREAD_RATIO:
                sentences.append(f"The boxes have very different heights: from {fmt(narrow['iqr'])} in {narrow['group']} "
                                 f"to {fmt(wide['iqr'])} in {wide['group']}.")
    above, below = sum(row["n_above"] for row in rows), sum(row["n_below"] for row in rows)
    if above or below:
        where = [f"{above} above the upper whisker" if above else "", f"{below} below the lower whisker" if below else ""]
        detail = ""
        if grouped:
            hit = [row["group"] for row in rows if row["n_above"] or row["n_below"]]
            detail = f" ({'groups ' if len(hit) > 1 else 'group '}{_names(hit[:5])}{' and others' if len(hit) > 5 else ''})"
        sentences.append(f"{_there(above + below, 'point')} beyond the whiskers: {_names([w for w in where if w])}{detail}.")
    else:
        sentences.append("No point lies beyond the whiskers.")
    small = [row["group"] for row in rows if row["n"] < MIN_SMALL_GROUP]
    if grouped and small:
        sentences.append(f"{_there(len(small), 'group')} with fewer than 5 values ({_names(small[:5])}): "
                         f"{'its box is' if len(small) == 1 else 'their boxes are'} not reliable.")
    if grouped and n_groups_total > len(rows):
        sentences.append(f"The table lists the {len(rows)} most numerous of the {n_groups_total} groups.")
    return sentences


# ---------------------------------------------------------------- bar chart
def bar_sentences(metrics: dict[str, Any], n_categories: int) -> list[str]:
    share, top = metrics["top_share_pct"], metrics["top_category"]
    sentences = [f"The category '{top}' dominates the chart: {fmt(share)}% of the rows." if share > DOMINANT_SHARE_PCT
                 else f"The most frequent category is '{top}' ({fmt(share)}% of the rows)."]
    if n_categories > 1:
        sentences.append(f"Together, {metrics['n_categories_80pct']} of the {n_categories} categories cover 80% of the rows.")
    if metrics["n_rare_categories"]:
        sentences.append(f"{_there(metrics['n_rare_categories'], 'category', 'categories')} with fewer than 5 rows.")
    sentences.append("The Pareto analysis gives the cumulative percentages.")
    return sentences


# ---------------------------------------------------------------- scatter
def curve_shape(values: np.ndarray) -> str:
    """Shape of the smooth curve from its values at 10 equidistant X positions (plan 2.4, «forma della curva»)."""
    c = np.asarray(values, dtype=float)
    amplitude = float(c.max() - c.min())
    if amplitude <= 0:
        return "flat"
    steps, last = np.diff(c), len(c) - 1
    third = last // 3
    for sign, name in ((1, "rising"), (-1, "falling")):
        if (sign * steps >= -CURVE_TOLERANCE * amplitude).all():
            early, late = sign * (c[third] - c[0]), sign * (c[last] - c[last - third])
            if late <= LEVEL_LATE * amplitude and early >= LEVEL_EARLY * amplitude:
                return "rises_then_levels" if sign > 0 else "falls_then_levels"
            if early <= LEVEL_LATE * amplitude and late >= LEVEL_EARLY * amplitude:
                return "flat_then_rises" if sign > 0 else "flat_then_falls"
            return _bend(c, sign, name)
    low, high = int(np.argmin(c)), int(np.argmax(c))
    if 1 <= low <= last - 1 and min(c[0], c[last]) - c[low] >= U_ARM * amplitude:
        return "u"
    if 1 <= high <= last - 1 and c[high] - max(c[0], c[last]) >= U_ARM * amplitude:
        return "inverted_u"
    return "irregular"


def _bend(c: np.ndarray, sign: int, name: str) -> str:
    """A monotone curve: straight, bending away from its chord (faster or slower), or in an S."""
    rise = sign * (c[-1] - c[0])
    if rise <= 0:
        return name
    deviation = sign * (c - c[0]) / rise - np.linspace(0, 1, len(c))
    low, high = float(deviation.min()), float(deviation.max())
    word = "rises" if sign > 0 else "falls"
    if low <= -S_BEND and high >= S_BEND:
        return f"s_{name}" if int(np.argmin(deviation)) < int(np.argmax(deviation)) else f"{word}_curved"
    if low <= -BEND:
        return f"{word}_faster"
    if high >= BEND:
        return f"{word}_slower"
    return name


def turning_x(curve: dict[str, Any], shape: str) -> float | None:
    if shape not in ("u", "inverted_u"):
        return None
    dense = curve["dense"]
    position = int(np.argmin(dense) if shape == "u" else np.argmax(dense))
    return float(f"{curve['dense_x'][position]:.4g}")


def xy_label(reading: dict[str, Any]) -> str:
    """Overall reading of the cloud with the prudence rule: a shape is declared only when curve, xi and line agree."""
    n, r = reading["n_pairs"], reading.get("r")
    if reading["n_at_most_common_x"] / n >= STACKED_X_SHARE:
        return "stacked_x"
    if reading["n_distinct_x"] < MIN_DISTINCT_X:
        return "few_x"
    if r is None:
        return "constant_y"
    curve = reading.get("curve")
    if not curve:
        return "too_few"
    shape = curve_shape(curve["values"])
    explained, xi = curve.get("curve_explained"), reading.get("xi")
    gain = (explained or 0.0) - (r * r)
    if xi is not None and xi >= XI_MIN and gain >= CURVE_GAIN_MIN and shape in CURVED:
        return shape
    if abs(r) >= CORR_MODERATE and gain < CURVE_GAIN_MIN and shape in (RISING if r > 0 else FALLING):
        if shape in ("rising", "falling") or gain < BEND_GAIN:
            return "line_up" if r > 0 else "line_down"
        return shape  # line and curve go the same way; the curve shows how the points bend away from the line
    if abs(r) < CORR_MODERATE and (xi is None or xi < XI_MIN) and gain < CURVE_GAIN_MIN:
        return "no_pattern"
    return "not_clear"


SHAPE_WORDS = {
    "u": "The points form a U: Y falls until X is about {t}, then rises again.",
    "inverted_u": "The points form an upside-down U: Y rises until X is about {t}, then falls again.",
    "rises_then_levels": "Y rises with X and then levels off.",
    "falls_then_levels": "Y falls with X and then levels off.",
    "flat_then_rises": "Y stays roughly flat and then starts to rise with X.",
    "flat_then_falls": "Y stays roughly flat and then starts to fall with X.",
    "rises_faster": "Y rises with X more and more steeply: the points bend upwards away from a straight line.",
    "falls_faster": "Y falls with X more and more steeply: the points bend downwards away from a straight line.",
    "rises_slower": "Y rises with X less and less steeply: the points bend away from a straight line and flatten out.",
    "falls_slower": "Y falls with X less and less steeply: the points bend away from a straight line and flatten out.",
    "s_rising": "Y rises with X in an S shape: slowly at first, then quickly, then slowly again.",
    "s_falling": "Y falls with X in an S shape: slowly at first, then quickly, then slowly again.",
    "rises_curved": "Y rises with X, but not along a straight line: look at the chart for how the points bend.",
    "falls_curved": "Y falls with X, but not along a straight line: look at the chart for how the points bend.",
    "no_pattern": "The points show no clear rising or falling pattern.",
    "constant_y": "Y has the same value for every point: there is no relationship to read.",
    "not_clear": "The shape of the cloud is not clear from the numbers alone: look at the chart.",
}
SHORT_LABELS = {"line_up": "rising along a straight line", "line_down": "falling along a straight line",
                "u": "U-shaped", "inverted_u": "upside-down U", "rises_then_levels": "rises then levels off",
                "falls_then_levels": "falls then levels off", "flat_then_rises": "flat then rises",
                "flat_then_falls": "flat then falls", "no_pattern": "no clear pattern", "not_clear": "not clear",
                "rises_faster": "rises more and more steeply", "falls_faster": "falls more and more steeply",
                "rises_slower": "rises less and less steeply", "falls_slower": "falls less and less steeply",
                "s_rising": "rises in an S shape", "s_falling": "falls in an S shape",
                "rises_curved": "rises, not along a straight line", "falls_curved": "falls, not along a straight line",
                "too_few": "too few points", "stacked_x": "almost all points on one X value",
                "few_x": "few distinct X values", "constant_y": "constant Y"}


def xy_sentences(reading: dict[str, Any], label: str, turning: float | None,
                 groups: list[dict[str, Any]] | None = None) -> list[str]:
    n, r = reading["n_pairs"], reading.get("r")
    sentences = [_trend_sentence(reading, label, turning)]
    curve = reading.get("curve") or {}
    counts = declared_counts(reading, label)
    if counts["n_off_trend"]:
        sentences.append(f"{_there(counts['n_off_trend'], 'point')} far from the trend that the other points follow.")
    change, without = reading.get("r_change_one_point"), reading.get("r_without_point")
    if change is not None and change >= ONE_POINT_CHANGE and r is not None:
        sentences.append("A single point hides much of the pattern: without it the points would follow a straight line "
                         "more closely." if abs(without) > abs(r) else
                         "A single point creates much of the pattern: without it the points would follow a straight line "
                         "much less closely.")
    if fan_declared(curve):
        sentences.append(_fan_sentence(curve["spreads"]))
    sentences += _cloud_sentences(reading, counts)
    if groups:
        sentences += _group_direction(groups)
    for key, end in (("share_y_at_min_pct", "lowest"), ("share_y_at_max_pct", "highest")):
        if reading["n_distinct_y"] > DISCRETE_MAX_DISTINCT and reading[key] >= LIMIT_SHARE_PCT:
            sentences.append(f"Y seems to stop at a limit: {fmt(reading[key])}% of the points have the {end} Y value.")
    return sentences


def fan_declared(curve: dict[str, Any]) -> bool:
    """The spread grows from one end of X to the other by at least FAN_RATIO (robust spreads, bends removed)."""
    fan = curve.get("fan_ratio")
    return fan is not None and fan >= FAN_RATIO and bool(curve.get("fan_monotone"))


def declared_counts(reading: dict[str, Any], label: str) -> dict[str, int | None]:
    """Counts stated by the scatter reading; None when the reading states nothing (the raw counts of the indices are
    technical measures: a readable metric must say what the sentence says)."""
    n, curve = reading["n_pairs"], reading.get("curve") or {}
    cloud, grid = reading.get("cloud") or {}, reading.get("grid") or {}
    off = curve.get("n_off_trend")
    # a point is far from the trend only where the curve follows the others and the spread is not a fan
    off_ok = (label not in ("stacked_x", "few_x", "too_few", "constant_y", "not_clear", "no_pattern") and off is not None
              and (curve.get("misfit") or 0.0) <= MISFIT_MAX and not fan_declared(curve))
    counts = {"n_off_trend": (off if off_ok and (off == 0 or off <= max(1, OFF_TREND_MAX_SHARE * n)) else None),
              "n_far_points": None, "n_clouds": None}
    if cloud and grid and "clumpy" in cloud:
        far = cloud.get("n_far_points", 0)
        counts["n_far_points"] = far if far <= max(1, FAR_POINTS_MAX_SHARE * n) else None
        if _clouds_agree(cloud, grid, n) and cloud["n_clouds"] == grid["n_grid_regions"]:
            counts["n_clouds"] = cloud["n_clouds"]
    return counts


def _clouds_agree(cloud: dict[str, Any], grid: dict[str, Any], n: int) -> bool:
    if n < SMALL_CLOUD_N:
        return (cloud["clumpy"] >= CLUMPY_MIN_SMALL and cloud["n_clouds"] >= 2
                and cloud["n_clouds"] == grid["n_grid_regions"])
    return cloud["clumpy"] >= CLUMPY_MIN and cloud["n_clouds"] >= 2 and grid["n_grid_regions"] >= 2


def _trend_sentence(reading: dict[str, Any], label: str, turning: float | None) -> str:
    n = reading["n_pairs"]
    if label == "stacked_x":
        return (f"Of the {n} points, {reading['n_at_most_common_x']} share the same X value: the straight line is decided "
                "by the few remaining points.")
    if label == "few_x":
        return (f"The points sit on only {reading['n_distinct_x']} distinct X values: the chart shows columns of points "
                "rather than a shape.")
    if label == "too_few":
        return f"There are too few points ({n}) to describe the shape of the cloud: at least 10 are needed."
    if label in ("line_up", "line_down"):
        closeness = ("closely follow a straight line" if abs(reading["r"]) >= CORR_STRONG
                     else "loosely follow a straight line, with a lot of scatter around it")
        return f"The points {'rise' if label == 'line_up' else 'fall'} with X and {closeness}."
    return SHAPE_WORDS[label].format(t=fmt(turning))


def _fan_sentence(spreads: list[float]) -> str:
    grows = spreads[2] >= spreads[0]
    narrow, wide = (spreads[0], spreads[2]) if grows else (spreads[2], spreads[0])
    return (f"The points spread out more and more as X {'increases' if grows else 'decreases'}, like a fan (spread "
            f"about {fmt(narrow)} in the {'left' if grows else 'right'} third, {fmt(wide)} in the "
            f"{'right' if grows else 'left'} third).")


def _cloud_sentences(reading: dict[str, Any], counts: dict[str, int | None]) -> list[str]:
    cloud, grid = reading.get("cloud") or {}, reading.get("grid") or {}
    if not cloud or not grid or "clumpy" not in cloud:
        return []
    sentences = []
    stripes = cloud["stripe_direction_share"] >= STRIPE_SHARE_MIN
    stripes_agree = stripes and cloud["striated"] >= STRIATED_MIN and cloud["n_stripes"] >= 2
    if stripes_agree:
        sentences.append(f"The points line up in parallel {_direction(cloud['stripe_direction'])} lines.")
    if _clouds_agree(cloud, grid, reading["n_pairs"]):
        sentences.append(f"The points form {counts['n_clouds']} separate clouds." if counts["n_clouds"]
                         else "The points form separate groups with empty space between them.")
    if grid["centre_share_pct"] <= RING_CENTRE_MAX_PCT and grid["min_side_share_pct"] >= RING_SIDE_MIN_PCT:
        sentences.append("The points surround an empty centre, like a ring.")
    if counts["n_far_points"]:
        sentences.append(f"{_there(counts['n_far_points'], 'point')} far from the rest of the cloud.")
    return sentences


def _direction(angle: float) -> str:
    if abs(angle - 90) <= 20:
        return "vertical"
    if angle <= 20 or angle >= 160:
        return "horizontal"
    return "slanted rising" if angle < 90 else "slanted falling"


def _group_direction(groups: list[dict[str, Any]]) -> list[str]:
    rising = [row["group"] for row in groups if row.get("r") is not None and row["r"] >= CORR_MODERATE]
    falling = [row["group"] for row in groups if row.get("r") is not None and row["r"] <= -CORR_MODERATE]
    if rising and falling:
        return [f"The groups go in opposite directions: Y rises with X in {_names(rising[:5])} and falls in "
                f"{_names(falling[:5])}."]
    return []


# ---------------------------------------------------------------- line chart
def series_label(reading: dict[str, Any]) -> str:
    """'trend', 'steps', 'both', 'none' or 'too_few' (plan I3/I4)."""
    if reading["n"] >= 2 and reading["metrics"].get("typical_gap") is None:
        return "same_x"
    if reading["n"] < 8 or "trend" not in reading:
        return "too_few"
    trend = reading["trend"]
    trend_ok = trend["change_sd"] is not None and abs(trend["change_sd"]) >= TREND_CHANGE_SD and abs(trend["tau"]) >= TREND_TAU
    steps_ok = bool(reading["steps"])
    if trend_ok and steps_ok:
        difference = reading["step_share"] - trend["share"]
        if abs(difference) < STEP_OR_TREND_MARGIN:
            return "both"
        return "steps" if difference > 0 else "trend"
    return "trend" if trend_ok else "steps" if steps_ok else "none"


def repeat_lag(reading: dict[str, Any]) -> int | None:
    acf = reading.get("acf")
    if acf is None:
        return None
    candidates = [k for k in range(2, len(acf)) if acf[k] >= REPEAT_MIN and acf[k] > acf[k - 1]
                  and (k + 1 >= len(acf) or acf[k] >= acf[k + 1])]
    return min(candidates) if candidates else None


def calendar_visible(component: dict[str, Any]) -> bool:
    """A month, weekday or hour profile explains at least 10% and clearly more than chance would."""
    levels, points = len(component["rows"]), sum(row["n"] for row in component["rows"])
    chance = (levels - 1) / (points - 1) if points > 1 else 1.0
    return component["share"] >= max(CALENDAR_SHARE, CALENDAR_CHANCE_FACTOR * chance)


def series_sentences(reading: dict[str, Any], label: str, lag: int | None, prefix: str = "") -> list[str]:
    n, metrics = reading["n"], reading["metrics"]
    sentences = [prefix + _structure_sentence(reading, label)]
    if label not in ("too_few", "same_x") and n < 2 * 8:
        sentences.append(f"{prefix}There are too few points to look for segments with different means "
                         "(at least 8 per segment are needed).")
    if n // 3 < 2:
        sentences.append(f"{prefix}There are too few points to look for a regular repetition (at least 3 repetitions are needed).")
    elif lag is not None:
        sentences.append(f"{prefix}The pattern seems to repeat about every {lag} points.")
    for component in reading.get("calendar", []):
        if calendar_visible(component):
            rows = sorted(component["rows"], key=lambda row: row["mean"])
            sentences.append(f"{prefix}The values change with the {CALENDAR_WORDS[component['name']]}: highest mean in "
                             f"{rows[-1]['level']} ({fmt(rows[-1]['mean'])}), lowest in {rows[0]['level']} ({fmt(rows[0]['mean'])}).")
    cuts = [step["x_at"] for step in reading["steps"]]
    spreads = [row["std"] for row in reading["blocks"] if row["n"] >= 5 and row["std"] is not None
               and not any(row["x_from"] < cut <= row["x_to"] for cut in cuts)]  # a step inflates its block
    if len(spreads) >= 2 and min(spreads) > 0 and max(spreads) / min(spreads) >= SPREAD_RATIO:
        sentences.append(f"{prefix}The spread of the values is not the same along the series: the standard deviation "
                         f"within blocks goes from about {fmt(min(spreads))} to {fmt(max(spreads))}.")
    spikes = metrics.get("n_spikes") or 0
    if spikes:
        listed = ", ".join(fmt(row["x_at"]) for row in reading["spikes"])
        where = f"at X = {listed}" if spikes == len(reading["spikes"]) else f"the {len(reading['spikes'])} largest at X = {listed}"
        sentences.append(f"{prefix}{_there(spikes, 'isolated point')} standing out from the values around "
                         f"{'it' if spikes == 1 else 'them'} ({where}).")
    gaps = metrics.get("n_irregular_gaps") or 0
    if n > 2 and gaps > IRREGULAR_GAPS_SHARE * (n - 1):
        sentences.append(f"{prefix}The points are not evenly spaced along X: {_plural(gaps, 'gap')} "
                         f"{'is' if gaps == 1 else 'are'} much longer or shorter than the usual one.")
    if metrics.get("n_repeated_x"):
        count = metrics["n_repeated_x"]
        sentences.append(f"{prefix}{_there(count, 'point')} with the same X as the previous point: the line joins them "
                         "vertically.")
    return sentences


def group_series_sentence(group: str, reading: dict[str, Any], label: str) -> str:
    """Compact reading of one group's line, without X positions (they stay within plan D4 for the whole chart)."""
    change = reading["metrics"].get("total_change") or 0
    trend = f"Y {'rises' if change > 0 else 'falls'} gradually, about {fmt(abs(change))} from start to end"
    steps = f"the line looks like {len(reading['steps']) + 1} segments with different means"
    text = {"too_few": f"there are too few points ({reading['n']}) to look for a trend or for segments",
            "same_x": "all points share the same X",
            "trend": trend, "steps": steps, "both": f"{trend}, or {steps}: both fit about equally well",
            "none": "neither a clear gradual trend nor segments with clearly different means"}[label]
    spikes = reading["metrics"].get("n_spikes") or 0
    extra = f"; {_plural(spikes, 'isolated point')} {'stands' if spikes == 1 else 'stand'} out" if spikes else ""
    return f"In group {group}: {text}{extra}."


def _structure_sentence(reading: dict[str, Any], label: str) -> str:
    if label == "too_few":
        return (f"There are too few points ({reading['n']}) to look for a trend or for segments with different means: "
                "at least 8 are needed.")
    if label == "same_x":
        return "All points share the same X: the chart shows no order to read."
    change = reading["metrics"].get("total_change")
    trend = f"Y {'rises' if (change or 0) > 0 else 'falls'} gradually along the series: about {fmt(abs(change or 0))} from start to end."
    steps = _steps_sentence(reading["steps"])
    if label == "trend":
        return trend
    if label == "steps":
        return steps
    if label == "both":
        return f"Two descriptions fit about equally well. {trend} {steps}"
    return "The series shows neither a clear gradual trend nor segments with clearly different means."


def _steps_sentence(steps: list[dict[str, Any]]) -> str:
    if len(steps) == 1:
        step = steps[0]
        return (f"The series looks like two segments with different means: about {fmt(step['mean_before'])} before "
                f"X = {fmt(step['x_at'])} and about {fmt(step['mean_after'])} from there on.")
    changes = "; ".join(f"from about {fmt(step['mean_before'])} to {fmt(step['mean_after'])} at X = {fmt(step['x_at'])}"
                        for step in steps)
    return f"The series looks like {len(steps) + 1} segments with different means: the mean changes {changes}."


# ---------------------------------------------------------------- correlation heatmap
def strong_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    usable = pairs.dropna(subset=["r"])
    order = usable["r"].abs().sort_values(ascending=False, kind="mergesort").index
    return usable.loc[order, ["var_a", "var_b", "r", "n"]].head(MAX_STRONG_PAIRS).reset_index(drop=True)


def nonlinear_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Pairs whose values depend on each other although the straight-line correlation is weak or much lower."""
    usable = pairs.dropna(subset=["r", "xi"])
    keep = (usable["xi"] >= XI_MIN) & ((usable["r"].abs() < CORR_MODERATE) | (usable["xi"] - usable["r"].abs() >= NONLINEAR_GAP))
    chosen = usable[keep].sort_values("xi", ascending=False, kind="mergesort").head(MAX_NONLINEAR_PAIRS)
    return chosen[["var_a", "var_b", "r", "n"]].reset_index(drop=True)


def correlation_metrics(pairs: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    absolute = pairs["r"].abs()
    linked = set(pairs.loc[absolute >= CORR_MODERATE, "var_a"]) | set(pairs.loc[absolute >= CORR_MODERATE, "var_b"])
    return {"n_pairs_above_07": int((absolute >= CORR_STRONG).sum()),
            "n_isolated_variables": len([column for column in columns if column not in linked]),
            "isolated": [column for column in columns if column not in linked]}


def correlation_sentences(pairs: pd.DataFrame, strong: pd.DataFrame, nonlinear: pd.DataFrame, columns: list[str],
                          min_pairs: int) -> list[str]:
    sentences = []
    top = strong[strong["r"].abs() >= CORR_MODERATE].head(3)
    if top.empty:
        sentences.append("No pair has a correlation of at least 0.3 in absolute value.")
    else:
        listed = "; ".join(f"{row.var_a} and {row.var_b} (r = {fmt(row.r)})" for row in top.itertuples())
        sentences.append(f"The strongest {'association is' if len(top) == 1 else 'associations are'} {listed}.")
    summary = correlation_metrics(pairs, columns)
    if summary["n_pairs_above_07"]:
        count = summary["n_pairs_above_07"]
        sentences.append(f"{_there(count, 'pair')} with a correlation of at least 0.7 in absolute value: in a multiple "
                         "regression such variables would carry largely the same information.")
    if summary["isolated"] and len(columns) > 2:
        isolated = summary["isolated"]
        sentences.append(f"No correlation of at least 0.3 in absolute value links {_names(isolated[:8])} to any other "
                         "variable.")
    return sentences + nonlinear_sentences(pairs, nonlinear, min_pairs)


def nonlinear_sentences(pairs: pd.DataFrame, nonlinear: pd.DataFrame, min_pairs: int) -> list[str]:
    sentences = []
    if not nonlinear.empty:
        listed = "; ".join(f"{row.var_a} and {row.var_b}" for row in list(nonlinear.itertuples())[:5])
        sentences.append(f"The correlation understates a link that is not a straight line: {listed} seem to depend on "
                         "each other although their correlation is weak, and a scatter plot would show it.")
    short = int((pairs["n"] < min_pairs).sum())
    if short:
        sentences.append(f"{_there(short, 'pair')} with fewer than {min_pairs} complete rows: "
                         f"{'it was' if short == 1 else 'they were'} not checked for links that do not follow a straight line.")
    return sentences


# ---------------------------------------------------------------- Q-Q plot (phase B)
def qq_tails(qq: dict[str, Any]) -> dict[str, Any] | None:
    """Ends of the Q-Q plot read at 1%/99% (from 100 values) or 5%/95% (from 20): longer or shorter than normal."""
    rows = {row["percentile"]: row["difference"] for row in qq["rows"]}
    low = 1 if 1 in rows else 5 if 5 in rows else None
    if low is None:
        return None
    gap_low, gap_high = rows[low], rows[100 - low]
    return {"level": low, "low_long": gap_low <= -QQ_TAIL, "low_short": gap_low >= QQ_TAIL,
            "high_long": gap_high >= QQ_TAIL, "high_short": gap_high <= -QQ_TAIL}


def _qq_bend(m: dict[str, Any], plot: str | None = "Q-Q plot", noun: str = "values") -> list[str]:
    """Curve of the Q-Q points from the asymmetry or, without a curve, S from the tails (thresholds of the histogram
    reading, plan B1); with a long tail on one side the tails measure mostly that side, so no S is stated. Without a
    drawn Q-Q plot (`plot` None) the same shapes are said of the values themselves."""
    skew, kurtosis = m.get("skewness"), m.get("kurtosis")
    if skew is not None and abs(skew) >= SKEW_MODERATE:
        side = "high" if skew > 0 else "low"
        size = "long" if abs(skew) > SKEW_MARKED else "moderately longer"
        tail = f"a {size} tail towards {side} {noun}"
        return [f"The points of the {plot} form a curve that bends away from the reference line at the {side} end: {tail}."
                if plot else f"The {noun} have {tail}."]
    if kurtosis is not None and kurtosis > KURTOSIS_HEAVY:
        heavy = (f"the most extreme {noun} lie further out than a normal distribution would place them (heavy tails)")
        return [f"The points of the {plot} form an S: at both ends {heavy}." if plot else f"At both ends {heavy}."]
    if kurtosis is not None and kurtosis < KURTOSIS_LIGHT:
        light = f"the {noun} stop closer to the centre than a normal distribution would place them (short tails)"
        return [f"The points of the {plot} form a flattened S: at both ends {light}." if plot else f"At both ends {light}."]
    return []


def _qq_ends(tails: dict[str, Any], noun: str = "values") -> str | None:
    """Where the departure concentrates: the ends whose gap reaches QQ_TAIL standard deviations."""
    words = {True: "further out", False: "closer to the centre"}
    ends = [(word, level, words[long]) for word, level, long, short in
            (("lowest", tails["level"], tails["low_long"], tails["low_short"]),
             ("highest", 100 - tails["level"], tails["high_long"], tails["high_short"])) if long or short]
    if not ends:
        return None
    if len(ends) == 1:
        word, level, where = ends[0]
        return f"At the {level}% level the {word} {noun} lie {where} than a normal distribution would place them."
    levels = f"{tails['level']}% and {100 - tails['level']}% levels"
    if ends[0][2] == ends[1][2]:
        return (f"At the {levels} both the lowest and the highest {noun} lie {ends[0][2]} than a normal distribution "
                "would place them.")
    return (f"At the {levels} the lowest {noun} lie {ends[0][2]} and the highest {noun} {ends[1][2]} than a normal "
            "distribution would place them.")


def qq_sentences(qq: dict[str, Any], m: dict[str, Any], rejected: bool | None, plot: str | None = "Q-Q plot",
                 noun: str = "values", histogram: bool = True) -> list[str]:
    """Shape of the Q-Q points, where they depart from a normal distribution and by how much, in standard deviations.
    `m` holds n_distinct, n_peaks, skewness and kurtosis; `rejected` (the decision of the test, None when the reading
    must not refer to it) adds whether the departure matters in practice. `plot` names the drawn Q-Q plot (None when the
    panel draws none), `noun` what is plotted; without a histogram in the panel the peaks are said of the values."""
    n = qq["n"]
    target = f"read the {plot}" if plot else "compare them with a normal distribution"
    if n < MIN_SHAPE or not qq["rows"]:
        return [f"There are too few {noun} ({n}) to {target}: at least 8 are needed." if n < MIN_SHAPE
                else f"All the {noun} are equal: there is no {plot or 'shape'} to read."]
    sentences = _qq_bend(m, plot, noun)
    tails = qq_tails(qq)
    ends = _qq_ends(tails, noun) if tails else None
    if tails is None:
        sentences.append(f"There are too few {noun} ({n}) to read the ends of the {plot or 'distribution'}: at least 20 "
                         "are needed.")
    elif ends:
        sentences.append(ends)
    elif not sentences:
        sentences.append(f"The points of the {plot} stay close to the reference line, also at the ends: the {noun} lie "
                         "about where a normal distribution would place them." if plot else
                         f"The {noun} lie about where a normal distribution would place them, also at the ends.")
    largest = max(qq["rows"], key=lambda row: abs(row["difference"]))
    gap = abs(largest["difference"])
    sentences.append(f"The largest gap between the observed {noun} and where a normal distribution with the same mean and "
                     f"standard deviation would place them is about {fmt(gap)} standard deviations, at the "
                     f"{fmt(largest['percentile'])}% level.")
    if m["n_distinct"] <= DISCRETE_MAX_DISTINCT and m["n_distinct"] < n / 2:
        sentences.append(f"There are only {m['n_distinct']} distinct {noun}: the points of the {plot} form flat steps "
                         "(rounded or discrete values)." if plot else
                         f"There are only {m['n_distinct']} distinct {noun} (rounded or discrete values).")
    stretches = f"the points of the {plot} may form separate stretches, as" if plot else "as"
    if not histogram:
        if m.get("n_peaks") is None:
            sentences.append(f"There are too few {noun} to look for separate groups among them (at least 50 are needed).")
        elif m["n_peaks"] >= 2:
            sentences.append(f"The {noun} gather around {m['n_peaks']} separate peaks: {stretches} in a mix of different "
                             "groups or conditions.")
    elif m.get("n_peaks") is None:
        sentences.append("There are too few values to count the peaks of the histogram (at least 50 are needed).")
    elif m["n_peaks"] >= 2:
        sentences.append(f"The histogram shows {m['n_peaks']} separate peaks: the points of the Q-Q plot may form separate "
                         "stretches, as in a mix of different groups or conditions.")
    if tails is not None and rejected is True and gap < QQ_TAIL:
        sentences.append("The test rejects normality, but every gap in the quantile table is below 0.5 standard deviations: "
                         "the departure is small in practice, and with many values a test detects even small departures.")
    elif tails is not None and rejected is False and gap >= QQ_TAIL:
        sentences.append("The test does not reject normality, but the gaps reach 0.5 standard deviations or more: with "
                         "few values a test can miss such a departure.")
    return sentences


# ---------------------------------------------------------------- capability (phase B)
SIDE_KEYS = {"lower": "below_lsl", "upper": "above_usl"}


def optimistic_sides(tails: dict[str, Any] | None, lsl: float | None, usl: float | None) -> list[str]:
    """Limits beyond which the values stretch further out than the normal curve: there the normal estimate of the
    values outside is optimistic (or may be)."""
    if tails is None:
        return []
    return [word for word, limit, long in (("lower", lsl, tails["low_long"]), ("upper", usl, tails["high_long"]))
            if limit is not None and long]


def capability_sentences(spec: dict[str, Any], n: int, estimated_dpmo: float, tails: dict[str, Any] | None,
                         lsl: float | None, usl: float | None) -> list[str]:
    """Values outside the limits against the normal estimate, a longer tail towards a limit, side of the mean."""
    outside = spec["observed_outside_limits"]
    estimate = f"about {fmt(estimated_dpmo)} ppm estimated with the normal curve"
    if outside:
        sides = [f"{spec['observed_below_lsl']} below the lower limit" if spec["observed_below_lsl"] else "",
                 f"{spec['observed_above_usl']} above the upper limit" if spec["observed_above_usl"] else ""]
        sentences = [f"{outside} of the {n} values lie outside the specification limits ({_names([s for s in sides if s])}): "
                     f"{fmt(spec['observed_ppm_outside'])} ppm observed, against {estimate}."]
    else:
        sentences = [f"No value lies outside the specification limits; {estimate}."]
    for word in optimistic_sides(tails, lsl, usl):
        key = SIDE_KEYS[word]
        count, observed, expected = spec[f"observed_{key}"], spec[f"observed_ppm_{key}"], spec[f"estimated_ppm_{key}"]
        verdict = "is optimistic" if observed > expected else "may be optimistic"
        seen = (f"there {'is' if count == 1 else 'are'} {count} value{'' if count == 1 else 's'} "
                f"({fmt(observed)} ppm)" if count else "no value was observed")
        sentences.append(f"Beyond the {word} limit {seen}, while the normal curve puts about {fmt(expected)} ppm there; "
                         "on this side the values stretch further out than the normal curve, so the normal estimate "
                         f"beyond the {word} limit {verdict}.")
    offset_sd, offset_pct = spec["mean_offset_from_center_sd"], spec["mean_offset_from_center_pct"]
    if offset_sd is not None:
        if offset_sd == 0:
            sentences.append("The mean lies exactly at the centre of the specification limits.")
        else:
            side = "above" if offset_sd > 0 else "below"
            width = ("" if offset_pct is None else f" (a distance equal to {fmt(abs(offset_pct))}% of the tolerance "
                     "width, the distance between the two limits)")
            sentences.append(f"The mean lies {fmt(abs(offset_sd))} standard deviations {side} the centre of the "
                             f"specification limits{width}, towards the "
                             f"{'upper' if offset_sd > 0 else 'lower'} limit.")
    return sentences


# ---------------------------------------------------------------- box plot by group (phase B)
def _shape_word(skewness: float | None) -> str | None:
    if skewness is None:
        return None
    if abs(skewness) < SKEW_MODERATE:
        return "roughly symmetric"
    size = "long" if abs(skewness) > SKEW_MARKED else "moderately longer"
    return f"with a {size} tail towards {'high' if skewness > 0 else 'low'} values"


def _beyond(row: dict[str, Any]) -> str:
    above, below = row["n_above"], row["n_below"]
    if above and below:
        return f"{_plural(above, 'point')} above and {below} below in {row['group']}"
    return f"{_plural(above or below, 'point')} {'above' if above else 'below'} in {row['group']}"


def group_box_sentences(rows: list[dict[str, Any]], test: str, equal_var: bool = False,
                        n_groups_total: int = 0) -> list[str]:
    """Order by median, points beyond the whiskers, different spreads and shapes of the boxes, small groups.
    `test` is 'ttest', 'mann_whitney' or 'anova' and decides which assumption a different spread or shape touches."""
    filled = [row for row in rows if row["median"] is not None]
    sentences = [_group_order(filled)] if len(filled) > 1 else []
    beyond = [_beyond(row) for row in filled if row["n_above"] or row["n_below"]]
    sentences.append("Beyond the whiskers of the boxes: " + "; ".join(beyond[:MAX_LISTED])
                     + ("; and in other groups" if len(beyond) > MAX_LISTED else "") + "." if beyond
                     else "No point lies beyond the whiskers of the boxes.")
    caution = False
    spread = [row for row in filled if row["std"] is not None and row["std"] > 0]
    if len(spread) >= 2:
        low, high = min(spread, key=lambda r: r["std"]), max(spread, key=lambda r: r["std"])
        if high["std"] / low["std"] >= SPREAD_RATIO:
            text = (f"The spread differs between the groups: the standard deviation goes from {fmt(low['std'])} in "
                    f"{low['group']} to {fmt(high['std'])} in {high['group']}.")
            if test == "anova":
                text += " The ANOVA assumes similar spreads in the groups."
            elif test == "ttest":
                text += (" The test was run assuming equal spreads." if equal_var
                         else " The Welch test used here does not assume equal spreads.")
            sentences.append(text)
            caution = True
    shaped = [(row["group"], _shape_word(row["skewness"])) for row in filled if row["skewness"] is not None]
    if len({word for _, word in shaped}) >= 2:
        sentences.append("The boxes have different shapes: "
                         + "; ".join(f"{group} {word}" for group, word in shaped[:MAX_LISTED]) + ".")
        caution = True
    missing = [row["group"] for row in rows if row["n"] < MIN_SHAPE]
    if missing:
        sentences.append(f"There are too few values in {_names(missing[:MAX_LISTED])}"
                         f"{' and others' if len(missing) > MAX_LISTED else ''} to describe the shape of the box "
                         "(at least 8 are needed).")
    if test == "mann_whitney" and caution:
        sentences.append("With different spreads or shapes the test compares the whole distributions: its result cannot "
                         "be read as a difference of medians alone.")
    small = [row["group"] for row in rows if row["n"] < MIN_SMALL_GROUP]
    if small:
        sentences.append(f"{_there(len(small), 'group')} with fewer than 5 values ({_names(small[:MAX_LISTED])}): "
                         f"{'its box is' if len(small) == 1 else 'their boxes are'} not reliable.")
    if n_groups_total > len(rows):
        sentences.append(f"The table lists the {len(rows)} most numerous of the {n_groups_total} groups.")
    return sentences


# ---------------------------------------------------------------- before / after (phase B)
def paired_sentences(m: dict[str, Any], wilcoxon: bool) -> list[str]:
    """How many pairs go up or down, shape of the differences and whether the change follows the starting value."""
    n = m["n_pairs"]
    down = (f", {m['n_decreased']} go down and {m['n_unchanged']} stay the same" if m["n_unchanged"]
            else f" and {m['n_decreased']} go down")
    sentences = [f"In the before/after chart, of the {n} pairs {m['n_increased']} go up (after higher than before){down}."]
    if m["diff_skewness"] is None:
        sentences.append(f"There are too few pairs ({n}) to describe the shape of the differences or how they change with "
                         "the starting value: at least 8 are needed." if n < MIN_SHAPE else
                         "All the differences are equal: there is no shape to describe.")
        return sentences
    middle = f"median {fmt(m['diff_median'])}, middle 50% from {fmt(m['diff_q1'])} to {fmt(m['diff_q3'])}"
    word = _shape_word(m["diff_skewness"])
    sentences.append(f"The differences (after − before) are roughly symmetric ({middle})." if word == "roughly symmetric"
                     else f"The differences (after − before) have a {word.removeprefix('with a ')} ({middle}).")
    if wilcoxon and word != "roughly symmetric":
        sentences.append("The Wilcoxon test assumes roughly symmetric differences.")
    corr = m["corr_before_difference"]
    if corr is not None and corr <= -BEFORE_CHANGE_CORR:
        sentences.append("Pairs that started higher tended to go down more (or up less): a possible regression to the "
                         "mean, so part of the change may not come from what changed between before and after.")
    elif corr is not None and corr >= BEFORE_CHANGE_CORR:
        sentences.append("Pairs that started higher tended to go up more (or down less) than those that started lower.")
    return sentences


# ---------------------------------------------------------------- interaction chart (phase B)
def interaction_label(profile: dict[str, Any]) -> str:
    """'parallel', 'crossing', 'not_parallel' or 'too_few' (fewer than 2 complete lines or levels of A)."""
    if profile["step_spread"] is None or not profile["mean_range"]:
        return "too_few"
    tolerance = PARALLEL_SHARE * profile["mean_range"]
    if profile["crossing"] >= tolerance:
        return "crossing"
    return "parallel" if profile["step_spread"] <= tolerance else "not_parallel"


def effect_reversal(profile: dict[str, Any]) -> bool | None:
    """The effect of A (first to last level) rises on one line and falls on another, each by the tolerance at least."""
    changes = [line["change_first_to_last"] for line in profile["lines"] if line["change_first_to_last"] is not None]
    if len(changes) < 2 or not profile["mean_range"]:
        return None
    tolerance = PARALLEL_SHARE * profile["mean_range"]
    return max(changes) >= tolerance and min(changes) <= -tolerance


INTERACTION_WORDS = {
    "parallel": "In the interaction chart the lines of '{b}' are roughly parallel: the change across the levels of '{a}' "
                "is about the same for every level of '{b}'.",
    "crossing": "In the interaction chart the lines of '{b}' cross: the level of '{b}' with the highest mean is not the "
                "same at every level of '{a}'.",
    "not_parallel": "In the interaction chart the lines of '{b}' are not parallel but do not cross: the distance between "
                    "them changes across the levels of '{a}'.",
}


def interaction_sentences(profile: dict[str, Any], label: str, reversal: bool | None, factor_a: str,
                          factor_b: str) -> list[str]:
    if label == "too_few":
        sentences = ["The interaction chart has too few complete lines to compare them: at least two levels of "
                     f"'{factor_b}' with a mean at every level of '{factor_a}' are needed."]
    else:
        sentences = [INTERACTION_WORDS[label].format(a=factor_a, b=factor_b)]
        first, last = profile["a_levels"][0], profile["a_levels"][-1]
        lines = [line for line in profile["lines"] if line["change_first_to_last"] is not None]
        if label != "parallel" and len(lines) <= MAX_LISTED:
            listed = "; ".join(f"{line['level_b']} from {fmt(line['mean_at_first_a'])} to {fmt(line['mean_at_last_a'])}"
                               for line in lines)
            sentences.append(f"From {first} to {last} the means go: {listed}.")
        if reversal:
            up = max(lines, key=lambda line: line["change_first_to_last"])
            down = min(lines, key=lambda line: line["change_first_to_last"])
            sentences.append(f"The effect of '{factor_a}' changes direction: from {first} to {last} the mean rises with "
                             f"{up['level_b']} and falls with {down['level_b']}.")
    if profile["cells_single"]:
        single = profile["cells_single"]
        sentences.append(f"{_there(single, 'cell')} with a single value: {'its mean is' if single == 1 else 'their means are'} "
                         "not listed.")
    sentences.append("This describes the means drawn in the chart; the ANOVA table gives the test of each term.")
    return sentences


# ---------------------------------------------------------------- FMEA (phase B)
def fmea_sentences(rows: list[dict[str, Any]]) -> list[str]:
    """Failure modes with severity 9 or 10, above all those whose RPN is not in the High class."""
    high = sorted([row for row in rows if row["severity"] >= HIGH_SEVERITY], key=lambda row: (-row["severity"], -row["rpn"]))
    if not high:
        return ["No failure mode has severity 9 or 10."]
    hidden = [row for row in high if row["criticality_class"] != "High"]
    if not hidden:
        return ["The only failure mode with severity 9 or 10 is also in the High RPN class." if len(high) == 1 else
                f"All {len(high)} failure modes with severity 9 or 10 are also in the High RPN class."]
    listed = "; ".join(f"{row['failure_mode']} (severity {fmt(row['severity'])}, RPN {fmt(row['rpn'])})"
                       for row in hidden[:MAX_LISTED])
    return [f"{_there(len(hidden), 'failure mode')} with severity 9 or 10 although "
            f"{'its' if len(hidden) == 1 else 'their'} RPN is not in the High class: {listed}"
            f"{' and others' if len(hidden) > MAX_LISTED else ''}."]


# ---------------------------------------------------------------- residuals (phase C)
RESIDUAL_BEND_SD = 0.5  # plan 2.4: the smooth line of the residuals departs from zero by 0.5 residual SD somewhere
RESIDUAL_NOISE = 5.0  # and by 5 / sqrt(n) residual SD (or local spreads, with a fan): beyond its own noise (LOG, phase C)
LAG_MIN = 0.3  # consecutive residuals, as the regular repetition of the line chart
ZONE_HUG_PCT, ZONE_FEW_PCT = 90.0, 40.0
RESIDUAL_CHART = "In the chart of the residuals against the fitted values"


def residual_bend(r: dict[str, Any]) -> int | None:
    """Position (0-9) of the smooth line of the residuals where it departs most from zero, when it departs by at least
    RESIDUAL_BEND_SD residual standard deviations and beyond its own noise (RESIDUAL_NOISE / sqrt(n) of the residual
    standard deviation; with a fan also of the spread of that third, where the line is less steady)."""
    curve, sd = r.get("curve"), r.get("residual_sd")
    if not curve or not sd:
        return None
    values = np.abs(np.asarray(curve["values"], dtype=float))
    limit = np.full(len(values), max(RESIDUAL_BEND_SD, RESIDUAL_NOISE / np.sqrt(r["n"])) * sd)
    if fan_declared(curve):
        spread = np.array([row["spread_in_third"] if row["spread_in_third"] is not None else sd for row in r["rows"]])
        limit = np.maximum(limit, RESIDUAL_NOISE * spread / np.sqrt(r["n"]))
    over = np.flatnonzero(values >= limit)
    return int(over[np.argmax(values[over])]) if len(over) else None


def column_spread(r: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Narrowest and widest column of residuals (at least 8 residuals each) when their heights differ FAN_RATIO times."""
    rows = [row for row in r["rows"] if row["n"] >= MIN_SHAPE and row["iqr"]]
    if r["mode"] != "columns" or len(rows) < 2:
        return None
    narrow, wide = min(rows, key=lambda row: row["iqr"]), max(rows, key=lambda row: row["iqr"])
    return (narrow, wide) if wide["iqr"] / narrow["iqr"] >= FAN_RATIO else None


def _residual_shape(r: dict[str, Any]) -> list[str]:
    mode, n = r["mode"], r["n"]
    if mode == "too_few":
        return [f"There are too few residuals ({n}) to draw a smooth line through them against the fitted values: at "
                "least 20 are needed."]
    if mode == "groups":
        return []  # the box plot by group already reads their spread and shape
    if mode == "columns":
        k = r["n_distinct_fitted"]
        sentences = [f"The fitted values take only {k} distinct values: in the chart of the residuals against them the "
                     f"residuals form {k} columns (median and quartiles of each in the table)."]
        spread = column_spread(r)
        if spread:
            narrow, wide = spread
            sentences.append(f"The columns have very different heights: the middle 50% of the residuals spans "
                             f"{fmt(narrow['iqr'])} at the fitted value {fmt(narrow['fitted'])} and {fmt(wide['iqr'])} at "
                             f"{fmt(wide['fitted'])}, so the variance of the residuals does not look constant.")
        return sentences
    curve, k = r["curve"], residual_bend(r)
    if k is None:
        sentences = [f"{RESIDUAL_CHART} the residuals scatter around zero without a bend: the smooth line through them "
                     "stays close to zero."]
    else:
        row, shape = r["rows"][k], curve_shape(curve["values"])
        lead = {"u": "the residuals form a U (above zero at low and high fitted values, below zero in between)",
                "inverted_u": "the residuals form an upside-down U (below zero at low and high fitted values, above zero "
                              "in between)"}.get(shape, "the residuals do not scatter evenly around zero")
        sentences = [f"{RESIDUAL_CHART} {lead}: around a fitted value of {fmt(row['fitted'])} they lie mostly "
                     f"{'above' if row['residual_curve'] > 0 else 'below'} zero, where the smooth line through them is at "
                     f"{fmt(row['residual_curve'])}. The model does not follow a bend in the data."]
    if fan_declared(curve):
        spreads = curve["spreads"]
        grows = spreads[2] >= spreads[0]
        narrow, wide = (spreads[0], spreads[2]) if grows else (spreads[2], spreads[0])
        low, high = ("lowest", "highest") if grows else ("highest", "lowest")
        sentences.append(f"The residuals spread out more and more as the fitted values {'increase' if grows else 'decrease'}, "
                         f"like a fan (spread about {fmt(narrow)} in the {low} third of the fitted values, {fmt(wide)} in "
                         f"the {high} third): the variance of the residuals does not look constant.")
    elif curve.get("fan_ratio") is not None and curve["fan_ratio"] < FAN_RATIO:
        sentences.append("The spread of the residuals is about the same along the fitted values.")
    return sentences


def residual_sentences(r: dict[str, Any] | None, plot: str | None = "residual Q-Q plot") -> list[str]:
    """Bend and fan of the residuals against the fitted values, large residuals, their distribution (Q-Q plot, or the
    quantiles when the panel draws none) and, with a caution, how consecutive residuals follow each other in the order
    of the rows (plan C1). `r` is None for a saturated model."""
    if r is None:
        return ["The model is saturated: with no residual degrees of freedom every fitted value equals the observed one, "
                "so there are no residuals to read."]
    if not r["residual_sd"]:
        return ["Every residual is zero: the model reproduces the observed values exactly, so there are no residuals to "
                "read."]
    n, above_2, above_3 = r["n"], r["n_std_residual_above_2"], r["n_std_residual_above_3"]
    sentences = _residual_shape(r)
    if above_3:
        sentences.append(f"{_there(above_3, 'residual')} more than 3 residual standard deviations from zero ({above_2} "
                         f"beyond 2): there the model is far from the observed {'value' if above_3 == 1 else 'values'}.")
    elif above_2:
        sentences.append(f"{above_2} of the {n} residuals {'lies' if above_2 == 1 else 'lie'} more than 2 residual "
                         "standard deviations from zero, none more than 3.")
    else:
        sentences.append("No residual lies more than 2 residual standard deviations from zero.")
    sentences += qq_sentences(r["qq"], r["distribution"], None, plot, "residuals", histogram=False)
    lag = r.get("lag1")
    if lag is not None and abs(lag) >= LAG_MIN:
        follow = ("tend to be similar (a high one is often followed by a high one)" if lag > 0
                  else "tend to alternate (a high one is often followed by a low one)")
        sentences.append(f"In the order of the rows, consecutive residuals {follow}; this is meaningful only if the rows "
                         "are in time order.")
    return sentences


def regression_xy_sentences(xy: dict[str, Any], label: str, turning: float | None, y_col: str, x_col: str) -> list[str]:
    """Reading of the chart with the fitted line (plan A4 reused): the shape of the cloud and whether a straight line
    follows it, points far from the trend, a single point that makes or hides the pattern."""
    sentences = [f"In the chart with the fitted line, Y is '{y_col}' and X is '{x_col}'.", _trend_sentence(xy, label, turning)]
    counts = declared_counts(xy, label)
    if counts["n_off_trend"]:
        sentences.append(f"{_there(counts['n_off_trend'], 'point')} far from the trend that the other points follow.")
    change, without, r = xy.get("r_change_one_point"), xy.get("r_without_point"), xy.get("r")
    if change is not None and change >= ONE_POINT_CHANGE and r is not None:
        sentences.append("A single point hides much of the pattern: without it the points would follow a straight line "
                         "more closely." if abs(without) > abs(r) else
                         "A single point creates much of the pattern: without it the points would follow a straight line "
                         "much less closely.")
    if label in CURVED or label in BENT_RISING or label in BENT_FALLING:
        sentences.append("The straight line of the model does not follow this shape.")
    elif label in ("line_up", "line_down"):
        sentences.append("The straight line of the model follows the shape of the cloud.")
    return sentences


# ---------------------------------------------------------------- control charts (phase C)
def zone_label(zones: dict[str, Any]) -> str | None:
    pct = zones.get("within_1_pct")
    if pct is None:
        return None
    return "hug the centre line" if pct > ZONE_HUG_PCT else "few near the centre line" if pct < ZONE_FEW_PCT else "as expected"


def _zone_sentence(zones: dict[str, Any]) -> str:
    if zones["zero_sigma"]:
        return "The limits have no width: how close the points lie to the centre line cannot be described."
    if zones["within_1_pct"] is None:
        return (f"There are too few points ({zones['n']}) to compare how close they lie to the centre line with a normal "
                "distribution: at least 25 are needed.")
    pct, expected = zones["rows"][0]["percent"], zones["rows"][0]["expected_percent"]
    share = f"{fmt(pct)}% of the points lie within 1 sigma of the centre line, where about {fmt(expected)}% would be expected"
    label = zone_label(zones)
    if label == "hug the centre line":
        return f"{share}: the points hug the centre line, as if the limits were wide for the variation of these points."
    if label == "few near the centre line":
        return (f"Only {share}: few points lie near the centre line and most stay towards the limits, as in a mix of "
                "different groups or conditions.")
    return f"{share}."


def _chart_structure(series: dict[str, Any], label: str, noun: str) -> str:
    n = series["n"]
    if label == "flat":
        return f"All the {noun} are equal: there is no pattern to read."
    if label == "too_few":
        return (f"There are too few points ({n}) to look for a gradual trend or for segments with different means: at "
                "least 8 are needed.")
    change = series["metrics"].get("total_change") or 0
    trend = (f"The {noun} {'rise' if change > 0 else 'fall'} gradually along the chart: about {fmt(abs(change))} from the "
             "first to the last point.")
    steps = series["steps"]
    if len(steps) == 1:
        step = steps[0]
        segments = (f"The {noun} look like two segments with different means: about {fmt(step['mean_before'])} before "
                    f"point {fmt(step['x_at'])} and about {fmt(step['mean_after'])} from point {fmt(step['x_at'])} on.")
    else:
        changes = "; ".join(f"from about {fmt(step['mean_before'])} to {fmt(step['mean_after'])} at point "
                            f"{fmt(step['x_at'])}" for step in steps)
        segments = f"The {noun} look like {len(steps) + 1} segments with different means: the mean changes {changes}."
    return {"trend": trend, "steps": segments, "both": f"Two descriptions fit about equally well. {trend} {segments}",
            "none": f"The {noun} show neither a gradual trend nor segments with clearly different means."}[label]


def control_pattern_sentences(series: dict[str, Any], label: str, lag: int | None, zones: dict[str, Any],
                              noun: str) -> list[str]:
    """Pattern of the plotted points within the limits (plan C2, the line-chart reading of A5 without calendar):
    gradual trend or segments with different means, regular repetition, spread along the chart, isolated points, and
    how close the points lie to the centre line. A description, never a signal: the closing sentence says so (D10)."""
    n = series["n"]
    sentences = [_chart_structure(series, label, noun)]
    if label not in ("too_few", "flat") and n < 2 * 8:
        sentences.append("There are too few points to look for segments with different means (at least 8 per segment "
                         "are needed).")
    if n // 3 < 2:
        sentences.append("There are too few points to look for a regular repetition (at least 3 repetitions are needed).")
    elif lag is not None:
        sentences.append(f"The pattern seems to repeat about every {lag} points.")
    cuts = [step["x_at"] for step in series["steps"]]
    spreads = [row["std"] for row in series["blocks"] if row["n"] >= 5 and row["std"] is not None
               and not any(row["x_from"] < cut <= row["x_to"] for cut in cuts)]  # a segment change inflates its block
    if len(spreads) >= 2 and min(spreads) > 0 and max(spreads) / min(spreads) >= SPREAD_RATIO:
        sentences.append(f"The spread of the {noun} is not the same along the chart: the standard deviation within "
                         f"blocks goes from about {fmt(min(spreads))} to {fmt(max(spreads))}.")
    spikes = series["metrics"].get("n_spikes") or 0
    if spikes:
        listed = ", ".join(fmt(row["x_at"]) for row in series["spikes"])
        where = (f"at point{'s' if spikes > 1 else ''} {listed}" if spikes == len(series["spikes"])
                 else f"the {len(series['spikes'])} largest at points {listed}")
        sentences.append(f"{_there(spikes, 'isolated point')} standing out from the {noun} around "
                         f"{'it' if spikes == 1 else 'them'} ({where}).")
    sentences.append(_zone_sentence(zones))
    sentences.append("These sentences describe the pattern and are not signals: the signals of this chart come only from "
                     "the implemented rules listed above, which are unchanged.")
    return sentences
