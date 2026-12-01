from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.agent import chart_reading as reading
from src.agent.schemas import AgentToolResult
from src.agent.tools.common import frame_records, json_safe
from src.agent.validation import numeric_values
from src.eda import shape_descriptors as shapes
from src.visualization.eda_plots import (
    plot_bar_chart,
    plot_boxplot,
    plot_correlation_heatmap,
    plot_histogram,
    plot_line_chart,
    plot_scatter,
)


EXPLORATORY = "Exploratory chart: it runs no test or inference."
MAX_DETAILED_GROUPS = 5
MAX_GROUP_ROWS = 20


def _groups(data: pd.DataFrame, group_col: str | None) -> int:
    return int(data[group_col].nunique(dropna=True)) if group_col else 0


def _text(first: str, sentences: list[str], rest: str) -> str:
    """First sentence unchanged, then the reading, then the rest of the existing interpretation."""
    return " ".join(part for part in (first, *sentences, rest) if part)


def _measures(items: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"measure": name, "value": json_safe(value)} for name, value in items.items()
            if value is not None and json_safe(value) is not None]


def _nulls(metrics: dict[str, Any], reasons: dict[str, str]) -> dict[str, str]:
    return {key: reasons.get(key, "Not computable for these data.") for key, value in metrics.items() if value is None}


def _levels(series: pd.Series) -> list[Any]:
    return list(series.dropna().drop_duplicates())


def histogram_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a histogram (with marginal box) of one numeric column, optionally split by a group column.

    Use this tool when the user asks for the distribution of a numeric variable as a chart. Required
    input is the numeric `column`; optional `group_col` is a different column chosen by the user
    (at most 30 levels). Missing or non-numeric values do not appear and are counted. It is an
    exploratory picture: it runs no test and does not show normality or stability.

    It calls the existing `plot_histogram` and imposes on it bar edges chosen from the data
    (Freedman-Diaconis width rounded to a convenient value, 5 to 60 bars, the same for every group).
    The figure stays in the local artifact and is never sent to a model. The result reports the
    plotted values, location and spread, outer values, values piled at one end and the number of
    peaks, the table `histogram_bins` with every bar of the figure (with up to 5 groups, one count
    column per group), `group_shape` per group and `shape_measures` (skewness, kurtosis). The
    interpretation adds a reading in plain visual words; it describes the picture, it is not a test.
    """
    column, group_col = arguments["column"], arguments.get("group_col")
    figure = plot_histogram(data, column, group_col)
    values = numeric_values(data, column)
    used = int(len(values))
    bins = shapes.histogram_bins(values.to_numpy())
    figure.update_traces(xbins={"start": bins["start"], "end": bins["end"], "size": bins["size"]},
                         selector={"type": "histogram"})
    counts = shapes.bin_counts(values.to_numpy(), bins["edges"])
    measures = shapes.distribution_measures(values.to_numpy(), counts)
    table = pd.DataFrame({"bin_from": bins["edges"][:-1], "bin_to": bins["edges"][1:], "count": counts,
                          "percent": np.round(100 * counts / used, 1)})
    n_groups = _groups(data, group_col)
    shape_items = {"skewness": measures["skewness"], "excess kurtosis": measures["kurtosis"]}
    tables: dict[str, list] = {}
    group_rows = None
    if group_col:
        groups = data.loc[values.index, group_col]
        summary = shapes.group_summary(values, groups, MAX_GROUP_ROWS)
        group_rows = summary.to_dict(orient="records")
        tables["group_shape"] = frame_records(summary)
        if n_groups <= MAX_DETAILED_GROUPS:
            for level in _levels(groups):
                part = values[groups == level].to_numpy()
                table[f"count {level}"] = shapes.bin_counts(part, bins["edges"])
                shape_items[f"skewness [{level}]"] = shapes.distribution_measures(part)["skewness"]
    metrics = {"n_values": used, "n_excluded": int(len(data) - used), "n_groups": n_groups,
               **{key: value for key, value in measures.items() if key not in ("skewness", "kurtosis")},
               "n_bins": bins["n_bins"], "bin_width": bins["size"]}
    tables = {"histogram_bins": frame_records(table), **tables, "shape_measures": _measures(shape_items)}
    sentences = reading.distribution_sentences({**measures, "n_values": used}, group_rows)
    return AgentToolResult(
        capability_id="histogram_chart",
        key_metrics=json_safe(metrics),
        tables_as_records=tables,
        null_reasons=_nulls(metrics, {"std": "At least 2 values are needed.",
                                      "n_peaks": "At least 50 values are needed to count the peaks."}),
        deterministic_interpretation=_text(f"Histogram of '{column}' on {used} values"
                                           + (f" by '{group_col}'" if group_col else "") + ".", sentences, EXPLORATORY),
        artifacts={"figure": figure},
    )


def boxplot_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a box plot of one numeric column, optionally by group.

    Use this tool when the user asks for a box plot. Required input is the numeric `column`; optional
    `group_col` is a different column chosen by the user (at most 30 levels). Missing or non-numeric
    values do not appear and are counted. It is exploratory: it runs no test and does not decide
    whether points are errors.

    It calls the existing `plot_boxplot`; the figure stays in the local artifact only. The table
    `box_stats` gives, per group (the 20 most numerous), the quartiles computed as in the figure, the
    box height, the 1.5 x IQR fences, the points beyond the whiskers on each side and the position of
    the median in the box; metrics give the ratio between the tallest and the shortest box and the
    groups with fewer than 5 values. The interpretation adds a descriptive reading (not a test).
    """
    column, group_col = arguments["column"], arguments.get("group_col")
    figure = plot_boxplot(data, column, group_col)
    values = numeric_values(data, column)
    used = int(len(values))
    if group_col:
        groups = data.loc[values.index, group_col]
        rows = [{"group": str(level), **shapes.box_stats(values[groups == level].to_numpy())} for level in _levels(groups)]
    else:
        rows = [{"group": "(all values)", **shapes.box_stats(values.to_numpy())}]
    total_groups = len(rows)
    rows = sorted(rows, key=lambda row: -row["n"])[:MAX_GROUP_ROWS]
    heights = [row["iqr"] for row in rows if row["iqr"] > 0]
    metrics = {"n_values": used, "n_excluded": int(len(data) - used), "n_groups": _groups(data, group_col),
               "spread_ratio": max(heights) / min(heights) if group_col and len(heights) >= 2 else None,
               "n_small_groups": sum(row["n"] < reading.MIN_SMALL_GROUP for row in rows) if group_col else 0}
    sentences = reading.box_sentences(rows, bool(group_col), total_groups)
    return AgentToolResult(
        capability_id="boxplot_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"box_stats": json_safe(rows)},
        null_reasons=_nulls(metrics, {"spread_ratio": "At least two groups with a box of non-zero height are needed."}),
        deterministic_interpretation=_text(f"Box plot of '{column}' on {used} values"
                                           + (f" by '{group_col}'" if group_col else "") + ".", sentences, EXPLORATORY),
        artifacts={"figure": figure},
    )


def bar_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a frequency bar chart of the values of one column.

    Use this tool when the user asks for the frequencies of a categorical column. Required input is
    `column` (at most 100 distinct values); missing values appear as a separate category. It is
    exploratory and does not rank causes (use the Pareto capability for cumulative percentages).

    It calls the existing `plot_bar_chart`; the figure stays in the local artifact only. The table
    `frequencies` lists the 20 most frequent categories with count and percent (the rest summed in one
    row, missing values as '(missing)'); metrics give the share of the top category, how many categories
    cover 80% of the rows and how many have fewer than 5 rows.
    """
    column = arguments["column"]
    figure = plot_bar_chart(data, column)
    table, frequency = shapes.frequency_table(data[column])
    metrics = {"n_rows": int(len(data)), "n_categories": int(data[column].nunique(dropna=False)),
               "n_missing": int(data[column].isna().sum()), **frequency}
    first = f"Frequency bar chart of '{column}' ({metrics['n_categories']} categories)."
    return AgentToolResult(
        capability_id="bar_chart",
        key_metrics=json_safe(metrics),
        tables_as_records={"frequencies": frame_records(table)},
        deterministic_interpretation=_text(first, reading.bar_sentences(frequency, metrics["n_categories"]), EXPLORATORY),
        artifacts={"figure": figure},
    )


def _xy_label(x: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], str, float | None]:
    xy = shapes.xy_reading(x, y)
    label = reading.xy_label(xy)
    turning = reading.turning_x(xy["curve"], label) if xy.get("curve") else None
    return xy, label, turning


def scatter_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a scatter plot of two numeric columns with an OLS trend line, optionally by group.

    Use this tool when the user asks to see the relationship between two numeric variables. Required
    inputs are the different numeric columns `x_col` and `y_col`; optional `group_col` is chosen by the
    user. At least three complete pairs with a non-constant X are required (per group when grouped).
    The trend line is a drawing aid: it is not a validated regression and does not prove causality.

    It calls the existing `plot_scatter`; the figure stays in the local artifact only. The result adds
    the drawn line (slope, intercept, r), a smooth curve through the cloud in 10 equidistant X positions
    with the spread of the points around it in thirds of X (`xy_curve`, from 10 pairs), a 6 x 6 grid of
    counts (`xy_grid`, from 30 pairs; rows are Y bands from the top, columns equal-width X bands from
    the minimum to the maximum), counts of far points and separate clouds, the line per group
    (`group_fit`) and the technical measures behind the reading (`shape_measures`). A shape is declared
    only when the curve, the dependence measure and the line agree; otherwise the reading says it is not clear.
    """
    x_col, y_col, group_col = arguments["x_col"], arguments["y_col"], arguments.get("group_col")
    figure = plot_scatter(data, x_col, y_col, group_col)
    pairs = int(data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna().shape[0])
    finite = data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    xy, label, turning = _xy_label(finite[x_col].to_numpy(dtype=float), finite[y_col].to_numpy(dtype=float))
    curve, cloud, grid = xy.get("curve") or {}, xy.get("cloud") or {}, xy.get("grid") or {}
    metrics = {"n_pairs": pairs, "n_excluded": int(len(data) - pairs), "n_groups": _groups(data, group_col),
               **{key: xy[key] for key in ("slope", "intercept", "r", "r_squared", "n_distinct_x", "n_at_most_common_x",
                                           "share_y_at_min_pct", "share_y_at_max_pct")},
               "reading": reading.SHORT_LABELS[label], "turning_x": turning,
               **reading.declared_counts(xy, label), "centre_share_pct": grid.get("centre_share_pct")}
    items = {"xi of Y on X": xy.get("xi"), "share explained by the LOWESS curve": curve.get("curve_explained"),
             "fan ratio": curve.get("fan_ratio"),
             "max change of r leaving out one point": xy.get("r_change_one_point"),
             "r without that point": xy.get("r_without_point"),
             **{f"scagnostic {name}": cloud.get(name) for name in ("outlying", "clumpy", "striated", "sparse", "skewed",
                                                                   "monotonic")},
             "stripe direction share": cloud.get("stripe_direction_share"),
             "stripe direction (degrees)": cloud.get("stripe_direction")}
    tables = {"xy_curve": frame_records(curve["table"]) if curve else [],
              "xy_grid": frame_records(grid["table"]) if grid else [], "shape_measures": _measures(items)}
    group_rows = None
    if group_col:
        group_rows = _group_fit(finite, data.loc[finite.index, group_col], x_col, y_col)
        tables["group_fit"] = json_safe(group_rows)
    first = f"Scatter of '{y_col}' versus '{x_col}' on {pairs} pairs with an OLS trend line."
    rest = f"The line is not a validated regression nor does it prove causality. {EXPLORATORY}"
    return AgentToolResult(
        capability_id="scatter_chart",
        key_metrics=json_safe(metrics),
        tables_as_records=tables,
        null_reasons=_nulls(metrics, {
            "r": "Y is constant.", "r_squared": "Y is constant.",
            "turning_x": "The curve has no turning point.",
            "n_off_trend": "Not stated by the reading (too few pairs for the smooth curve, or too many points far "
                           "from it to be called isolated).",
            "n_far_points": "Not stated by the reading (fewer than 30 pairs, or too many to be called isolated).",
            "n_clouds": "No separate clouds with a reliable count are stated by the reading.",
            "centre_share_pct": "At least 30 pairs are needed."}),
        deterministic_interpretation=_text(first, reading.xy_sentences(xy, label, turning, group_rows), rest),
        artifacts={"figure": figure},
    )


def _group_fit(finite: pd.DataFrame, groups: pd.Series, x_col: str, y_col: str) -> list[dict[str, Any]]:
    levels = _levels(groups)
    rows = []
    for level in levels:
        part = finite[groups == level]
        x, y = part[x_col].to_numpy(dtype=float), part[y_col].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0]) if len(np.unique(x)) >= 2 else None
        r = float(np.corrcoef(x, y)[0, 1]) if slope is not None and y.std() > 0 else None
        shape = None
        if len(levels) <= MAX_DETAILED_GROUPS and len(np.unique(x)) >= 2:
            shape = reading.SHORT_LABELS[_xy_label(x, y)[1]]
        rows.append({"group": str(level), "n": int(len(part)), "slope": slope, "r": r, "shape": shape})
    return sorted(rows, key=lambda row: -row["n"])[:MAX_GROUP_ROWS]


def line_chart_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a line chart of a numeric column against an ordering column, optionally by group.

    Use this tool when the user asks for the trend of a variable and names the ordering column
    explicitly: `x_col` must be numeric or date/time (a textual order would be misleading) and
    `y_col` numeric; optional `group_col` is chosen by the user. Points are drawn sorted by X.
    The picture does not prove stability or a trend and is not a control chart.

    With `label_col` and `counted_label` it runs, through `src/agent/counted_label.py`, on the rows of that
    column whose value is the label the user named (the number or the share for each value of X, `label_measure`); the result also
    gives the label, its rows and the table `label_counts`.

    It calls the existing `plot_line_chart`; the figure stays in the local artifact only. The reading
    (per group up to 5 groups) adds up to 10 equal-width blocks along X (`series_blocks`), the gradual
    trend and up to 3 points where the mean changes into a segment with a different mean
    (`series_steps`; descriptive, it does not replace a CUSUM chart), means by month, weekday or hour
    when X is a date (`calendar_profile`), isolated points (`series_spikes`, at most 5 X positions),
    spacing of X, the X of the minimum, maximum and largest jump, and the technical measures behind
    the reading (`shape_measures`).
    """
    x_col, y_col, group_col = arguments["x_col"], arguments["y_col"], arguments.get("group_col")
    figure = plot_line_chart(data, x_col, y_col, group_col)
    complete = int((data[x_col].notna() & pd.to_numeric(data[y_col], errors="coerce").notna()).sum())
    rows = data[data[x_col].notna() & pd.to_numeric(data[y_col], errors="coerce").notna()]
    n_groups = _groups(data, group_col)
    metrics: dict[str, Any] = {"n_points": complete, "n_excluded": int(len(data) - complete), "n_groups": n_groups}
    tables: dict[str, list] = {name: [] for name in ("series_blocks", "series_steps", "series_spikes", "calendar_profile")}
    items: dict[str, Any] = {}
    if not group_col:
        series, label, lag = _series(rows[x_col], rows[y_col])
        metrics.update(_series_metrics(series, label, lag))
        _add_series_tables(tables, series)
        items.update(series["measures"])
        items.update({"slope per unit of the straight line": series["metrics"].get("slope_per_unit"),
                      "total change along the series": series["metrics"].get("total_change")})
        sentences = reading.series_sentences(series, label, lag)
    elif n_groups > MAX_DETAILED_GROUPS:
        sentences = [f"With more than {MAX_DETAILED_GROUPS} groups the lines are not described one by one."]
    else:
        sentences, summary, readings = [], [], []
        for level in _levels(rows[group_col]):
            part = rows[rows[group_col] == level]
            series, label, lag = _series(part[x_col], part[y_col], max_blocks=max(2, 10 // n_groups))
            readings.append((str(level), series))
            items.update({f"{name} [{level}]": series["measures"].get(name) for name in GROUP_MEASURES})
            summary.append({"group": str(level), "n": series["n"], "reading": label,
                            "total_change": series["metrics"].get("total_change") if label in ("trend", "both") else None,
                            "n_steps": len(series["steps"]),
                            "n_spikes": series["metrics"].get("n_spikes"), "repeat_every_points": lag})
            sentences.append(reading.group_series_sentence(str(level), series, label))
        _add_group_tables(tables, readings)
        tables["series_groups"] = summary
    tables["shape_measures"] = _measures(items)
    first = f"Line chart of '{y_col}' ordered by '{x_col}' on {complete} points."
    rest = f"It proves neither stability nor trend and does not replace a control chart. {EXPLORATORY}"
    return AgentToolResult(
        capability_id="line_chart",
        key_metrics=json_safe(metrics),
        tables_as_records=json_safe(tables),
        null_reasons=_nulls(metrics, {
            "slope_per_unit": "The reading states no gradual trend (or fewer than 8 points).",
            "total_change": "The reading states no gradual trend (or fewer than 8 points).",
            "n_spikes": "At least 8 points are needed.", "repeat_every_points": "No regular repetition found.",
            "typical_gap": "All points have the same X.", "largest_gap": "All points have the same X.",
            "largest_jump": "At least 2 points are needed.", "x_of_largest_jump": "At least 2 points are needed."}),
        deterministic_interpretation=_text(first, sentences, rest),
        artifacts={"figure": figure},
    )


def _series(x: pd.Series, y: pd.Series, max_blocks: int = 10) -> tuple[dict[str, Any], str, int | None]:
    """Reading of one series; isolated points are looked for again at the same phase of a regular repetition."""
    series = shapes.series_reading(x, y, max_blocks=max_blocks)
    lag = reading.repeat_lag(series)
    if lag:
        shapes.isolated_points(series, lag)
    return series, reading.series_label(series), lag


SERIES_METRICS = ("typical_gap", "largest_gap", "n_irregular_gaps", "n_repeated_x", "x_of_min", "x_of_max",
                  "largest_jump", "x_of_largest_jump", "slope_per_unit", "total_change", "n_spikes")


GROUP_MEASURES = ("Kendall tau (order, Y)", "share explained by the trend", "share explained by the segments")


def _x(value: Any) -> Any:
    """X positions as cited in the sentences (dates as YYYY-MM-DD)."""
    return reading.fmt(value) if isinstance(value, pd.Timestamp) else value


def _series_metrics(series: dict[str, Any], label: str, lag: int | None) -> dict[str, Any]:
    values = {key: _x(series["metrics"].get(key)) for key in SERIES_METRICS}
    if label not in ("trend", "both"):  # the reading states no gradual trend: the slope stays a technical measure
        values.update(slope_per_unit=None, total_change=None)
    return {**values, "gap_unit": "days" if series["is_date"] else "X units", "reading": label,
            "n_steps": len(series["steps"]), "repeat_every_points": lag}


def _positions(rows: list[dict[str, Any]], **tag: Any) -> list[dict[str, Any]]:
    return [{**tag, **{key: _x(value) for key, value in row.items()}} for row in rows]


def _add_series_tables(tables: dict[str, list], series: dict[str, Any]) -> None:
    tables["series_blocks"] += _positions(series["blocks"])
    tables["series_steps"] += _positions(series["steps"])
    tables["series_spikes"] += _positions(series["spikes"])
    for component in series.get("calendar", []):
        tables["calendar_profile"] += component["rows"]


def _add_group_tables(tables: dict[str, list], readings: list[tuple[str, dict[str, Any]]]) -> None:
    """Per-group tables; X positions stay within plan D4 for the whole chart (3 steps, 5 isolated points)."""
    steps = [(group, row) for group, series in readings for row in series["steps"]]
    steps = sorted(steps, key=lambda item: -abs(item[1]["difference_sd"]))[:shapes.MAX_STEPS]
    spikes = [(group, series["spikes"][rank]) for rank in range(shapes.MAX_SPIKES_LISTED) for group, series in readings
              if rank < len(series["spikes"])][:shapes.MAX_SPIKES_LISTED]
    for group, series in readings:
        tables["series_blocks"] += _positions(series["blocks"], group=group)
        for component in series.get("calendar", []):
            if reading.calendar_visible(component):
                tables["calendar_profile"] += [{"group": group, **row} for row in component["rows"]]
    tables["series_steps"] = [row for group, item in steps for row in _positions([item], group=group)]
    tables["series_spikes"] = [row for group, item in spikes for row in _positions([item], group=group)]


def _pair_tables(numeric: pd.DataFrame, columns: list[str], correlation: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    pairs = shapes.pair_table(numeric, columns, correlation)
    strong, nonlinear = reading.strong_pairs(pairs), reading.nonlinear_pairs(pairs)
    return pairs, strong, nonlinear


def _xi_measures(pairs: pd.DataFrame, chosen: list[pd.DataFrame]) -> list[dict[str, Any]]:
    keys = {(row.var_a, row.var_b) for frame in chosen for row in frame.itertuples()}
    return _measures({f"xi [{row.var_a}, {row.var_b}] (higher direction)": row.xi for row in pairs.itertuples()
                      if (row.var_a, row.var_b) in keys})


def correlation_heatmap_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Draw a Pearson correlation heatmap for numeric columns chosen by the user.

    Use this tool when the user asks for a correlation heatmap. Required input is `columns`, a list of
    two to twenty numeric non-constant columns (non-numeric columns are refused, not ignored). The
    correlation is Pearson and is computed pairwise on the available rows. The picture has no p-values
    and does not prove causality; use the correlation matrix capability for the table and p-values.

    It calls the existing `plot_correlation_heatmap`; the figure stays in the local artifact only. The
    result adds the matrix drawn (`correlation`), the rows per pair when they differ (`pair_n`), the 5
    strongest pairs (`strong_pairs`), up to 10 pairs whose values seem to depend on each other although
    the straight-line correlation is weak (`nonlinear_pairs`, from 20 complete rows; a scatter plot
    shows them), the pairs of at least 0.7, the variables linked to no other, and `shape_measures`.
    """
    columns = arguments["columns"]
    figure = plot_correlation_heatmap(data, columns)
    complete = int(data[columns].dropna().shape[0])
    correlation = data[columns].select_dtypes(include=np.number).corr()
    numeric = data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pairs, strong, nonlinear = _pair_tables(numeric, columns, correlation)
    summary = reading.correlation_metrics(pairs, columns)
    constant_n = pairs["n"].nunique() == 1
    metrics = {"n_columns": len(columns), "n_rows": int(len(data)), "n_complete_rows": complete,
               "n_per_pair": int(pairs["n"].iloc[0]) if constant_n else None,
               "n_pairs_above_07": summary["n_pairs_above_07"], "n_isolated_variables": summary["n_isolated_variables"]}
    tables = {"correlation": frame_records(correlation.rename_axis("variable").reset_index()),
              "strong_pairs": frame_records(strong), "nonlinear_pairs": frame_records(nonlinear),
              "shape_measures": _xi_measures(pairs, [strong, nonlinear])}
    if not constant_n:
        tables["pair_n"] = frame_records(pairs.sort_values("n", kind="mergesort")[["var_a", "var_b", "n"]].head(MAX_GROUP_ROWS))
    first = (f"Pearson correlation heatmap between {len(columns)} variables "
             "(pairwise calculation on the available rows).")
    rest = f"Descriptive: no p-value and no inference; it does not prove causality. {EXPLORATORY}"
    sentences = reading.correlation_sentences(pairs, strong, nonlinear, columns, shapes.MIN_XI_PAIRS_HEATMAP)
    return AgentToolResult(
        capability_id="correlation_heatmap",
        key_metrics=json_safe(metrics),
        tables_as_records=tables,
        null_reasons=_nulls(metrics, {"n_per_pair": "The number of rows differs between pairs: see pair_n."}),
        deterministic_interpretation=_text(first, sentences, rest),
        artifacts={"figure": figure},
    )


def nonlinear_reading(data: pd.DataFrame, columns: list[str], correlation: pd.DataFrame) -> dict[str, Any]:
    """Pairs with a possible link that is not a straight line, on the complete rows of a correlation matrix."""
    complete = data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    pairs, strong, nonlinear = _pair_tables(complete, columns, correlation)
    return {"tables": {"nonlinear_pairs": frame_records(nonlinear), "shape_measures": _xi_measures(pairs, [nonlinear])},
            "sentences": reading.nonlinear_sentences(pairs, nonlinear, shapes.MIN_XI_PAIRS_HEATMAP)}
