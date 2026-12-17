"""Numbers that describe what an exploratory chart draws (chart reading plan, phase A).

Pure functions on pandas/numpy/scipy/statsmodels returning dictionaries, arrays or DataFrames: no text and no
dependency on `src.agent`. Thresholds that turn these numbers into sentences live in `src/agent/chart_reading.py`;
the minimum data sizes (plan section 2.3) live here because they decide whether a number can be computed at all.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage, stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from statsmodels.nonparametric.smoothers_lowess import lowess

MAX_BINS = 60
MIN_BINS = 5
NICE_STEPS = (1.0, 2.0, 2.5, 5.0)
MIN_SHAPE_VALUES = 8
MIN_PEAK_VALUES = 50
SMOOTH_MIN_BINS = 15
MIN_CURVE_PAIRS = 10  # plan 2.3 proposes 20; lowered so that Anscombe's quartet (11 pairs) can be read (LOG 2026-10-21)
MIN_XI_PAIRS_HEATMAP = 20
MIN_CLOUD_PAIRS = 30
MAX_CLOUD_POINTS = 1000
CLOUD_CELLS = 32
GRID_BANDS = 6
CURVE_POINTS = 10
LOWESS_FRACTION = 2 / 3
OFF_TREND_FACTOR = 6.0  # Cleveland's robustness weight is zero beyond 6 median absolute residuals
MIN_SPREAD_POINTS = 8
MISFIT_BIN_POINTS = 10
MIN_TREND_POINTS = 8
MIN_STEP_SEGMENT = 8
MAX_STEPS = 3
MAX_SPIKES_LISTED = 5
SPIKE_FACTOR = 3.5
MAX_THEIL_SEN_POINTS = 2000
MIN_CALENDAR_LEVEL = 3
STRIATED_COS = -0.75
DIRECTION_TOLERANCE = 15.0
STRIPE_BREAK_ANGLE = 30.0
GAP_RATIO = 0.5
FAR_GAP = 0.25  # a far point is also a quarter of the scaled chart away from any other (tuned, LOG 2026-10-21)
MIN_CLOUD_SHARE = 0.05


# ---------------------------------------------------------------- histogram
def _clean(value: float) -> float:
    return float(f"{value:.12g}")


def _nice_ladder(width: float) -> list[float]:
    exponent = math.floor(math.log10(width))
    return sorted(step * 10.0 ** power for power in range(exponent - 8, exponent + 9) for step in NICE_STEPS)


def _layout(low: float, high: float, size: float) -> tuple[float, int]:
    first = math.floor(low / size)
    count = int(math.floor((high - first * size) / size)) + 1
    if _clean((first + count) * size) <= high:
        count += 1
    return _clean(first * size), count


def histogram_bins(values: np.ndarray) -> dict[str, Any]:
    """Bar edges shared by the figure and the table: Freedman-Diaconis width rounded to 1, 2, 2.5 or 5 x 10^k."""
    values = np.sort(np.asarray(values, dtype=float))
    low, high, n = float(values[0]), float(values[-1]), len(values)
    if high == low:
        size = 1.0 if low == 0 else _nice_ladder(abs(low) / 10)[8 * len(NICE_STEPS)]
        return _bins(low - size / 2, size, 1, "single value")
    distinct = np.unique(values)
    q1, q3 = np.quantile(values, [0.25, 0.75])
    if q3 - q1 == 0 and len(distinct) <= MAX_BINS:
        gap = float(np.diff(distinct).min())
        count = int(round((high - low) / gap)) + 1
        if count <= MAX_BINS:
            return _bins(low - gap / 2, gap, count, "one bar per distinct value")
    raw = 2 * (q3 - q1) / n ** (1 / 3) if q3 > q1 else (high - low) / math.ceil(math.log2(n) + 1)
    ladder = _nice_ladder(raw)
    index = min(range(len(ladder)), key=lambda i: abs(math.log(ladder[i] / raw)))
    while _layout(low, high, ladder[index])[1] > MAX_BINS:
        index += 1
    while index > 0 and _layout(low, high, ladder[index])[1] < MIN_BINS:
        index -= 1
    start, count = _layout(low, high, ladder[index])
    return _bins(start, ladder[index], count, "Freedman-Diaconis")


def _bins(start: float, size: float, count: int, rule: str) -> dict[str, Any]:
    edges = [_clean(start + k * size) for k in range(count + 1)]
    return {"start": edges[0], "size": size, "end": edges[-1], "n_bins": count, "edges": edges, "rule": rule}


def bin_counts(values: np.ndarray, edges: list[float]) -> np.ndarray:
    index = np.clip(np.searchsorted(np.asarray(edges), np.asarray(values, dtype=float), side="right") - 1,
                    0, len(edges) - 2)
    return np.bincount(index, minlength=len(edges) - 1)


def count_peaks(counts: np.ndarray) -> int:
    """Separate peaks of the bar counts (valley <= 50% of the lower peak, >= 10% of the values each).

    Counts are smoothed over 3 bars only from 15 bars: with fewer bars each bar already pools many values and the
    smoothing would fill the valley between two peaks.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0 or len(counts) < 3:
        return 1
    smooth = counts
    if len(counts) >= SMOOTH_MIN_BINS:
        smooth = np.convolve(counts, np.ones(3), mode="same") / np.convolve(np.ones_like(counts), np.ones(3), mode="same")
    runs = [(start, start + len(list(group)) - 1) for start, group in _runs(smooth)]
    levels = [smooth[start] for start, _ in runs]
    peaks = [(start + end) // 2 for k, (start, end) in enumerate(runs)
             if levels[k] > 0 and (k == 0 or levels[k] > levels[k - 1]) and (k == len(runs) - 1 or levels[k] > levels[k + 1])]
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for a, b in zip(peaks, peaks[1:]):
            if smooth[a:b + 1].min() > 0.5 * min(smooth[a], smooth[b]):
                peaks.remove(a if smooth[a] < smooth[b] else b)
                changed = True
                break
    while len(peaks) > 1:
        cuts = [a + int(np.argmin(smooth[a:b + 1])) for a, b in zip(peaks, peaks[1:])]
        bounds = [0, *cuts, len(counts)]
        masses = [counts[bounds[k]:bounds[k + 1]].sum() for k in range(len(peaks))]
        smallest = int(np.argmin(masses))
        if masses[smallest] >= 0.10 * total:
            break
        peaks.pop(smallest)
    return max(len(peaks), 1)


def _runs(array: np.ndarray):
    start = 0
    for k in range(1, len(array) + 1):
        if k == len(array) or array[k] != array[start]:
            yield start, range(start, k)
            start = k


def distribution_measures(values: np.ndarray, counts: np.ndarray | None = None) -> dict[str, Any]:
    """Location, spread, shape and outer values of one numeric sample (quartiles as `detect_iqr_outliers`)."""
    series = pd.Series(np.asarray(values, dtype=float))
    n = len(series)
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    minimum, maximum = float(series.min()), float(series.max())
    return {
        "mean": float(series.mean()), "median": float(series.median()),
        "std": float(series.std()) if n >= 2 else None, "q1": q1, "q3": q3, "min": minimum, "max": maximum,
        "skewness": float(series.skew()) if n >= MIN_SHAPE_VALUES and series.std() > 0 else None,
        "kurtosis": float(series.kurt()) if n >= MIN_SHAPE_VALUES and series.std() > 0 else None,
        "n_distinct": int(series.nunique()),
        "share_at_min_pct": round(100 * float((series == minimum).mean()), 1),
        "share_at_max_pct": round(100 * float((series == maximum).mean()), 1),
        "n_outliers_low": int((series < low).sum()), "n_outliers_high": int((series > high).sum()),
        "n_peaks": count_peaks(counts) if counts is not None and n >= MIN_PEAK_VALUES else None,
    }


def group_summary(values: pd.Series, groups: pd.Series, max_groups: int = 20) -> pd.DataFrame:
    """Per-group location and spread, the `max_groups` most numerous groups first."""
    frame = pd.DataFrame({"value": values.astype(float), "group": groups}).dropna()
    rows = []
    for level, part in frame.groupby("group", sort=False):
        v = part["value"]
        rows.append({"group": str(level), "n": int(len(v)), "mean": float(v.mean()), "median": float(v.median()),
                     "q1": float(v.quantile(0.25)), "q3": float(v.quantile(0.75)),
                     "std": float(v.std()) if len(v) >= 2 else None})
    table = pd.DataFrame(rows, columns=["group", "n", "mean", "median", "q1", "q3", "std"])
    return table.sort_values(["n", "group"], ascending=[False, True], kind="mergesort").head(max_groups).reset_index(drop=True)


# ---------------------------------------------------------------- box plot
def box_stats(values: np.ndarray) -> dict[str, Any]:
    """Box of one sample with plotly's default quartiles ('linear', the Hazen rule) and the 1.5 x IQR fences."""
    v = np.sort(np.asarray(values, dtype=float))
    q1, median, q3 = (float(item) for item in np.quantile(v, [0.25, 0.5, 0.75], method="hazen"))
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"n": int(len(v)), "q1": q1, "median": median, "q3": q3, "iqr": iqr, "fence_low": low, "fence_high": high,
            "n_below": int((v < low).sum()), "n_above": int((v > high).sum()),
            "median_position": (median - q1) / iqr if iqr > 0 else None}


# ---------------------------------------------------------------- bar chart
def frequency_table(series: pd.Series, top: int = 20) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Frequencies in the order of the bar chart (missing values as a category), the rest summed in one row."""
    counts = series.value_counts(dropna=False)
    total = int(len(series))
    labels = ["(missing)" if pd.isna(key) else str(key) for key in counts.index]
    rows = [{"category": label, "count": int(count), "percent": round(100 * count / total, 1)}
            for label, count in list(zip(labels, counts.to_numpy()))[:top]]
    if len(counts) > top:
        rest = counts.iloc[top:]
        rows.append({"category": f"(other {len(rest)} categories)", "count": int(rest.sum()),
                     "percent": round(100 * rest.sum() / total, 1)})
    cumulative = counts.cumsum().to_numpy() / total
    metrics = {"top_category": labels[0], "top_share_pct": round(100 * counts.iloc[0] / total, 1),
               "n_categories_80pct": int((cumulative < 0.8 - 1e-12).sum()) + 1,
               "n_rare_categories": int((counts < 5).sum())}
    return pd.DataFrame(rows, columns=["category", "count", "percent"]), metrics


# ---------------------------------------------------------------- scatter
def xi_coefficient(x: np.ndarray, y: np.ndarray) -> float:
    """Chatterjee's xi of Y on X (scipy), without its p-value."""
    return float(stats.chatterjeexi(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).statistic)


def r_change_one_point(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Largest change of Pearson's r when one point is left out, and r without that point."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    if n < 4:
        return {"r_change_one_point": None, "r_without_point": None}
    x, y = x - x.mean(), y - y.mean()
    sx, sy, sxx, syy, sxy = x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()
    if sxx <= 0 or syy <= 0:
        return {"r_change_one_point": None, "r_without_point": None}
    r = sxy / math.sqrt(sxx * syy)
    m = n - 1
    cov = (sxy - x * y) - (sx - x) * (sy - y) / m
    vx = (sxx - x * x) - (sx - x) ** 2 / m
    vy = (syy - y * y) - (sy - y) ** 2 / m
    valid = (vx > 1e-12 * sxx) & (vy > 1e-12 * syy)
    if not valid.any():
        return {"r_change_one_point": None, "r_without_point": None}
    without = np.full(n, np.nan)
    without[valid] = cov[valid] / np.sqrt(vx[valid] * vy[valid])
    k = int(np.nanargmax(np.abs(without - r)))
    return {"r_change_one_point": float(abs(without[k] - r)), "r_without_point": float(without[k])}


def smooth_curve(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """LOWESS curve (Cleveland 1979, frac 2/3, 3 robust iterations) and what it says about the cloud."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    low, high = float(x.min()), float(x.max())
    span = high - low
    fitted = lowess(y, x, frac=LOWESS_FRACTION, it=3, delta=0.01 * span, return_sorted=False)
    if not np.isfinite(fitted).all():
        return {}
    unique = pd.Series(fitted).groupby(x).mean()
    positions = np.linspace(low, high, CURVE_POINTS)
    values = np.interp(positions, unique.index.to_numpy(), unique.to_numpy())
    dense_x = np.linspace(low, high, 101)
    dense = np.interp(dense_x, unique.index.to_numpy(), unique.to_numpy())
    residuals = y - fitted
    total = float(((y - y.mean()) ** 2).sum())
    third = np.minimum(((x - low) / span * 3).astype(int), 2)
    spreads = [_local_spread(x[third == k], residuals[third == k]) for k in range(3)]
    present = [item for item in spreads if item is not None]
    fan = max(present) / min(present) if len(present) == 3 and min(present) > 0 else None
    scale = max(float(np.median(np.abs(residuals))), 1e-9 * float(y.std()))
    order = np.argsort(x, kind="mergesort")
    bins = np.array_split(residuals[order], int(np.clip(len(x) // MISFIT_BIN_POINTS, 3, 10)))
    misfit = max(abs(float(np.median(part))) for part in bins) / scale
    position_third = np.minimum(((positions - low) / span * 3).astype(int), 2)
    table = pd.DataFrame({"x": positions, "y_curve": values, "spread_in_third": [spreads[k] for k in position_third]})
    return {"table": table, "values": values, "dense_x": dense_x, "dense": dense, "fan_ratio": fan,
            "fan_monotone": fan is not None and (spreads[0] <= spreads[1] <= spreads[2] or spreads[0] >= spreads[1] >= spreads[2]),
            "misfit": misfit,
            "curve_explained": 1 - float((residuals ** 2).sum()) / total if total > 0 else None,
            "n_off_trend": int((np.abs(residuals) >= OFF_TREND_FACTOR * scale).sum()),
            "spreads": spreads}


def _local_spread(x: np.ndarray, residuals: np.ndarray) -> float | None:
    """Robust spread (1.4826 x MAD) of the residuals of one third of X after removing their own bend (a parabola):
    where the curve cannot follow a sharp bend, its residuals drift and would look like a wider spread."""
    if len(x) < MIN_SPREAD_POINTS or np.ptp(x) == 0:
        return None
    detrended = residuals - np.polyval(np.polyfit(x, residuals, 2), x)
    return 1.4826 * float(np.median(np.abs(detrended - np.median(detrended))))


def xy_grid(x: np.ndarray, y: np.ndarray, bands: int = GRID_BANDS) -> dict[str, Any]:
    """Counts in a bands x bands grid (rows = Y bands from the top, columns = X bands), centre and side shares."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    (xl, xh), (yl, yh) = (x.min(), x.max()), (y.min(), y.max())
    if xh == xl or yh == yl:
        return {}
    column = np.minimum(((x - xl) / (xh - xl) * bands).astype(int), bands - 1)
    row = bands - 1 - np.minimum(((y - yl) / (yh - yl) * bands).astype(int), bands - 1)
    counts = np.zeros((bands, bands), dtype=int)
    np.add.at(counts, (row, column), 1)
    width = (yh - yl) / bands
    rows = [{"y_from": float(yl + (bands - 1 - k) * width), "y_to": float(yl + (bands - k) * width),
             **{f"x{j + 1}": int(counts[k, j]) for j in range(bands)}} for k in range(bands)]
    n, mid = len(x), slice(bands // 3, bands - bands // 3)
    near, far = slice(0, bands // 3), slice(bands - bands // 3, bands)
    sides = [counts[near, mid].sum(), counts[far, mid].sum(), counts[mid, near].sum(), counts[mid, far].sum()]
    return {"table": pd.DataFrame(rows), "centre_share_pct": round(100 * counts[mid, mid].sum() / n, 1),
            "min_side_share_pct": round(100 * min(sides) / n, 1),
            "n_grid_regions": int(ndimage.label(counts > 0)[1])}


def _tree(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tree = minimum_spanning_tree(squareform(pdist(points))).tocoo()
    return tree.row.astype(int), tree.col.astype(int), tree.data.astype(float)


def _components(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _clumpy(n: int, rows: np.ndarray, cols: np.ndarray, lengths: np.ndarray, min_runt: int) -> float:
    """Wilkinson's clumpy: max over MST edges of 1 - (longest edge of the smaller side) / edge."""
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for a, b, length in zip(rows, cols, lengths):
        neighbours[a].append((b, length))
        neighbours[b].append((a, length))
    parent, up, order = np.full(n, -1), np.zeros(n), []
    seen, stack = np.zeros(n, dtype=bool), [0]
    seen[0] = True
    while stack:
        v = stack.pop()
        order.append(v)
        for w, length in neighbours[v]:
            if not seen[w]:
                seen[w], parent[w], up[w] = True, v, length
                stack.append(w)
    size, inner = np.ones(n, dtype=int), np.full(n, -np.inf)
    for v in reversed(order):
        if parent[v] >= 0:
            size[parent[v]] += size[v]
            inner[parent[v]] = max(inner[parent[v]], inner[v], up[v])
    tin = np.empty(n, dtype=int)
    tin[np.array(order)] = np.arange(n)
    children = np.array(order[1:], dtype=int)
    by_time = np.full(n, -np.inf)
    by_time[tin[children]] = up[children]
    prefix, suffix = np.maximum.accumulate(by_time), np.maximum.accumulate(by_time[::-1])[::-1]
    best = 0.0
    for v in order[1:]:
        start, end = tin[v], tin[v] + size[v] - 1
        outside = max(prefix[start - 1] if start > 0 else -np.inf, suffix[end + 1] if end + 1 < n else -np.inf)
        side, longest = (size[v], inner[v]) if size[v] <= n - size[v] else (n - size[v], outside)
        if side >= min_runt and np.isfinite(longest):
            best = max(best, 1 - longest / up[v])
    return best


def cloud_indices(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Subset of scagnostics (Wilkinson, Anand, Grossman 2005) on the minimum spanning tree of the scaled cloud."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.max() == x.min() or y.max() == y.min():
        return {}
    scaled = np.column_stack([(x - x.min()) / (x.max() - x.min()), (y - y.min()) / (y.max() - y.min())])
    points, weights = np.unique(scaled, axis=0, return_counts=True)
    if len(points) > MAX_CLOUD_POINTS:
        cells = np.minimum((scaled * CLOUD_CELLS).astype(int), CLOUD_CELLS - 1)
        cells, weights = np.unique(cells, axis=0, return_counts=True)
        points = (cells + 0.5) / CLOUD_CELLS
    if len(points) < 4:
        return {}
    rows, cols, lengths = _tree(points)
    q25, q75 = np.quantile(lengths, [0.25, 0.75])
    long = lengths > q75 + 1.5 * (q75 - q25)
    degree, long_degree = np.zeros(len(points), dtype=int), np.zeros(len(points), dtype=int)
    np.add.at(degree, rows, 1)
    np.add.at(degree, cols, 1)
    np.add.at(long_degree, rows[long], 1)
    np.add.at(long_degree, cols[long], 1)
    outlier = (degree > 0) & (long_degree == degree)
    touching = outlier[rows] | outlier[cols]
    gap_degree = np.zeros(len(points), dtype=int)
    np.add.at(gap_degree, rows[long & (lengths >= FAR_GAP)], 1)
    np.add.at(gap_degree, cols[long & (lengths >= FAR_GAP)], 1)
    far = outlier & (gap_degree == degree)
    result = {"outlying": float(lengths[touching].sum() / lengths.sum()), "n_far_points": int(weights[far].sum()),
              "monotonic": float(stats.spearmanr(x, y).statistic ** 2)}
    kept = points[~outlier]
    if len(kept) < 4:
        return result
    rows, cols, lengths = _tree(kept)
    n = len(kept)
    q10, q50, q90 = np.quantile(lengths, [0.1, 0.5, 0.9])
    min_runt = max(3, math.ceil(MIN_CLOUD_SHARE * n))
    result.update({"skewed": float((q90 - q50) / (q90 - q10)) if q90 > q10 else 0.0, "sparse": float(q90),
                   "clumpy": _clumpy(n, rows, cols, lengths, min_runt)})
    result.update(_strings(kept, rows, cols, lengths, min_runt))
    return result


def _strings(points: np.ndarray, rows: np.ndarray, cols: np.ndarray, lengths: np.ndarray, min_runt: int) -> dict[str, Any]:
    """Striated (straight chains of the tree), dominant edge direction, parallel stripes and separate clouds."""
    n = len(points)
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(rows, cols):
        neighbours[a].append(b)
        neighbours[b].append(a)
    straight = 0
    for v, near in enumerate(neighbours):
        if len(near) == 2:
            first, second = points[near[0]] - points[v], points[near[1]] - points[v]
            if first @ second / (np.linalg.norm(first) * np.linalg.norm(second)) < STRIATED_COS:
                straight += 1
    delta = points[cols] - points[rows]
    angles = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180
    candidates = np.arange(180.0)
    gaps = np.abs(angles[None, :] - candidates[:, None])
    gaps = np.minimum(gaps, 180 - gaps)
    shares = (gaps <= DIRECTION_TOLERANCE).mean(axis=1)
    direction = float(candidates[int(np.argmax(shares))])
    aligned = gaps[int(np.argmax(shares))] <= STRIPE_BREAK_ANGLE
    stripes = np.bincount(_components(n, rows[aligned], cols[aligned]))
    adjacent = _longest_adjacent(n, rows, cols, lengths)
    q25, q75 = np.quantile(lengths, [0.25, 0.75])
    gap = (lengths > q75 + 1.5 * (q75 - q25)) & (adjacent <= GAP_RATIO * lengths)
    clouds = np.bincount(_components(n, rows[~gap], cols[~gap]))
    return {"striated": straight / n, "stripe_direction": direction, "stripe_direction_share": float(shares.max()),
            "n_stripes": int((stripes >= min_runt).sum()), "n_clouds": max(1, int((clouds >= min_runt).sum()))}


def _longest_adjacent(n: int, rows: np.ndarray, cols: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """For every tree edge, the longest other edge touching one of its two ends (0 when none)."""
    top = np.zeros((n, 2))
    owner = np.full(n, -1)
    for k, length in enumerate(lengths):
        for v in (rows[k], cols[k]):
            if length > top[v, 0]:
                top[v, 1], top[v, 0], owner[v] = top[v, 0], length, k
            elif length > top[v, 1]:
                top[v, 1] = length
    result = np.zeros(len(lengths))
    for k in range(len(lengths)):
        result[k] = max(top[v, 1] if owner[v] == k else top[v, 0] for v in (rows[k], cols[k]))
    return result


def xy_reading(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Every number the scatter reading uses: straight line, smooth curve, xi, cloud indices and grid."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    values, counts = np.unique(x, return_counts=True)
    reading: dict[str, Any] = {"n_pairs": n, "n_distinct_x": int(len(values)), "n_at_most_common_x": int(counts.max()),
                               "n_distinct_y": int(len(np.unique(y))),
                               "share_y_at_min_pct": round(100 * float((y == y.min()).mean()), 1),
                               "share_y_at_max_pct": round(100 * float((y == y.max()).mean()), 1)}
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else None
    reading.update({"slope": float(slope), "intercept": float(intercept), "r": r,
                    "r_squared": r * r if r is not None else None, **r_change_one_point(x, y)})
    if n >= MIN_CURVE_PAIRS and len(values) >= 5 and y.std() > 0:
        reading["curve"] = smooth_curve(x, y)
        reading["xi"] = xi_coefficient(x, y)
    if n >= MIN_CLOUD_PAIRS:
        reading["cloud"] = cloud_indices(x, y)
        reading["grid"] = xy_grid(x, y)
    return reading


# ---------------------------------------------------------------- line chart
def _order_values(x: pd.Series) -> tuple[np.ndarray, bool]:
    if pd.api.types.is_datetime64_any_dtype(x):
        stamps = pd.to_datetime(x)
        return ((stamps - stamps.min()) / pd.Timedelta(days=1)).to_numpy(dtype=float), True
    return x.to_numpy(dtype=float), False


def _best_split(values: np.ndarray, start: int, end: int) -> tuple[int, float] | None:
    segment = values[start:end]
    m = len(segment)
    if m < 2 * MIN_STEP_SEGMENT:
        return None
    sums = np.cumsum(segment)
    k = np.arange(MIN_STEP_SEGMENT, m - MIN_STEP_SEGMENT + 1)
    left, right = sums[k - 1] / k, (sums[-1] - sums[k - 1]) / (m - k)
    gain = k * (m - k) / m * (left - right) ** 2
    best = int(np.argmax(gain))
    return start + int(k[best]), float(gain[best])


def _pooled_sd(a: np.ndarray, b: np.ndarray) -> float:
    return math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))


def find_steps(values: np.ndarray) -> list[int]:
    """Binary segmentation: up to 3 split points, each segment >= 8 points, mean difference >= 1 within-segment SD."""
    cuts: list[int] = []
    while len(cuts) < MAX_STEPS:
        bounds = [0, *sorted(cuts), len(values)]
        candidates = []
        for start, end in zip(bounds, bounds[1:]):
            split = _best_split(values, start, end)
            if split is None:
                continue
            left, right = values[start:split[0]], values[split[0]:end]
            if abs(left.mean() - right.mean()) >= _pooled_sd(left, right):
                candidates.append(split)
        if not candidates:
            break
        cuts.append(max(candidates, key=lambda item: item[1])[0])
    return sorted(cuts)


def _autocorrelations(residuals: np.ndarray, max_lag: int) -> np.ndarray:
    centred = residuals - residuals.mean()
    denominator = float((centred ** 2).sum())
    if denominator <= 0:
        return np.zeros(max_lag + 1)
    return np.array([1.0] + [float((centred[:-k] * centred[k:]).sum() / denominator) for k in range(1, max_lag + 1)])


def _x_value(x: pd.Series, position: float, is_date: bool) -> Any:
    if is_date:
        return pd.to_datetime(x).min() + pd.Timedelta(days=float(position))
    return float(position)


def series_reading(x: pd.Series, y: pd.Series, max_blocks: int = 10) -> dict[str, Any]:
    """Blocks, trend, steps, repetition, calendar profile, spacing, isolated spikes and extremes of one series."""
    frame = pd.DataFrame({"x": x, "y": pd.to_numeric(y, errors="coerce")}).dropna()
    frame = frame.sort_values("x", kind="mergesort").reset_index(drop=True)
    t, is_date = _order_values(frame["x"])
    values = frame["y"].to_numpy(dtype=float)
    n = len(values)
    out: dict[str, Any] = {"n": n, "is_date": is_date, "measures": {}, "steps": [], "spikes": [], "calendar": []}
    gaps = np.diff(t)
    positive = gaps[gaps > 0]
    typical = float(np.median(positive)) if len(positive) else None
    out["metrics"] = {
        "typical_gap": typical, "largest_gap": float(positive.max()) if len(positive) else None,
        "n_irregular_gaps": int(((positive > 1.5 * typical) | (positive < 0.5 * typical)).sum()) if typical else 0,
        "n_repeated_x": int((gaps == 0).sum()),
        "x_of_min": frame["x"].iloc[int(np.argmin(values))], "x_of_max": frame["x"].iloc[int(np.argmax(values))],
    }
    if n >= 2:
        jumps = np.abs(np.diff(values))
        out["metrics"].update({"largest_jump": float(jumps.max()), "x_of_largest_jump": frame["x"].iloc[int(np.argmax(jumps)) + 1]})
    out["blocks"] = _blocks(frame["x"], t, values, is_date, min(max_blocks, max(1, n // 5)))
    residuals = values - values.mean()
    if n >= MIN_TREND_POINTS:
        residuals = _trend_and_steps(frame["x"], t, values, out)
    max_lag = n // 3
    if max_lag >= 2:
        acf = _autocorrelations(residuals, max_lag)
        out["measures"]["autocorrelation lag 1"] = float(acf[1])
        top = sorted(range(2, max_lag + 1), key=lambda k: -acf[k])[:3]
        out["measures"].update({f"autocorrelation lag {k}": float(acf[k]) for k in sorted(top)})
        out["acf"] = acf
    if is_date and n >= MIN_TREND_POINTS:
        out["calendar"] = _calendar(pd.to_datetime(frame["x"]), t, values, residuals, out["measures"])
    out["_x"], out["_values"] = frame["x"], values
    isolated_points(out)
    return out


def _blocks(x: pd.Series, t: np.ndarray, values: np.ndarray, is_date: bool, count: int) -> list[dict[str, Any]]:
    low, high = float(t.min()), float(t.max())
    width = (high - low) / count if high > low else 1.0
    if is_date and width >= 2:
        width = float(math.ceil(width))  # whole days, so that the block edges read as dates
    index = np.minimum(((t - low) / width).astype(int), count - 1) if high > low else np.zeros(len(t), dtype=int)
    rows = []
    for k in range(count):
        part = values[index == k]
        rows.append({"x_from": _x_value(x, low + k * width, is_date) if high > low else x.iloc[0],
                     "x_to": _x_value(x, low + (k + 1) * width, is_date) if high > low else x.iloc[-1],
                     "n": int(len(part)), "mean": float(part.mean()) if len(part) else None,
                     "std": float(part.std(ddof=1)) if len(part) >= 2 else None})
    return rows


def _trend_and_steps(x: pd.Series, t: np.ndarray, values: np.ndarray, out: dict[str, Any]) -> np.ndarray:
    """Straight trend and segments; returns the residuals of the better of the two (the base of the repetition)."""
    total = float(((values - values.mean()) ** 2).sum())
    if t.max() == t.min() or total == 0:
        return values - values.mean()
    slope, intercept = np.polyfit(t, values, 1)
    line_residuals = values - (slope * t + intercept)
    sample = np.linspace(0, len(t) - 1, min(len(t), MAX_THEIL_SEN_POINTS)).astype(int)
    theil = float(stats.theilslopes(values[sample], t[sample]).slope)
    tau = float(stats.kendalltau(t, values).statistic)
    change = theil * float(t.max() - t.min())
    residual_sd = float(line_residuals.std(ddof=1))
    trend_share = 1 - float((line_residuals ** 2).sum()) / total
    out["metrics"].update({"slope_per_unit": float(slope), "total_change": change})
    out["measures"].update({"Theil-Sen slope": theil, "Kendall tau (order, Y)": tau,
                            "total change / residual SD": change / residual_sd if residual_sd > 0 else None,
                            "share explained by the trend": trend_share})
    out["trend"] = {"change_sd": change / residual_sd if residual_sd > 0 else None, "tau": tau, "share": trend_share}
    cuts = find_steps(values)
    bounds = [0, *cuts, len(values)]
    means = np.concatenate([np.full(end - start, values[start:end].mean()) for start, end in zip(bounds, bounds[1:])])
    step_share = 1 - float(((values - means) ** 2).sum()) / total
    if cuts:
        out["measures"]["share explained by the segments"] = step_share
    for k, cut in enumerate(cuts):
        before, after = values[bounds[k]:cut], values[cut:bounds[k + 2]]
        difference = float(after.mean() - before.mean())
        out["steps"].append({"x_at": x.iloc[cut], "mean_before": float(before.mean()), "mean_after": float(after.mean()),
                             "difference": difference, "difference_sd": difference / _pooled_sd(before, after),
                             "sd_before": float(before.std(ddof=1)), "sd_after": float(after.std(ddof=1)),
                             "n_before": int(len(before)), "n_after": int(len(after))})
    out["step_share"] = step_share if cuts else None
    return line_residuals if not cuts or trend_share >= step_share else values - means


CALENDAR = (("month", 730.0, lambda s: s.dt.strftime("%b"), lambda s: s.dt.month),
            ("weekday", 14.0, lambda s: s.dt.strftime("%a"), lambda s: s.dt.weekday),
            ("hour", 2.0, lambda s: s.dt.strftime("%H"), lambda s: s.dt.hour))


def _calendar(stamps: pd.Series, t: np.ndarray, values: np.ndarray, residuals: np.ndarray,
              measures: dict[str, Any]) -> list[dict[str, Any]]:
    """Means by month, weekday or hour when the series covers at least two full cycles (3 points per level)."""
    span = float(t.max() - t.min())
    found = []
    for name, cycle, label, key in CALENDAR:
        if span < cycle or (name == "hour" and stamps.dt.hour.nunique() < 2):
            continue
        frame = pd.DataFrame({"label": label(stamps), "key": key(stamps), "y": values, "r": residuals})
        sizes = frame.groupby("key")["y"].transform("size")
        frame = frame[sizes >= MIN_CALENDAR_LEVEL]
        if frame["key"].nunique() < 2:
            continue
        centred = frame["r"] - frame["r"].mean()
        between = frame.groupby("key")["r"].transform("mean") - frame["r"].mean()
        share = float((between ** 2).sum() / (centred ** 2).sum()) if (centred ** 2).sum() > 0 else 0.0
        measures[f"share explained by {name}"] = share
        levels = frame.groupby(["key", "label"])["y"].agg(["size", "mean"]).reset_index()
        found.append((share, [{"component": name, "level": row.label, "n": int(row.size), "mean": float(row.mean)}
                              for row in levels.itertuples()], name))
    found.sort(key=lambda item: -item[0])
    return [{"share": share, "name": name, "rows": rows} for share, rows, name in found]


def isolated_points(reading: dict[str, Any], period: int = 1) -> None:
    """Points far from the median of their neighbourhood (I8): the 4 neighbours at -2, -1, +1, +2 positions, or at the
    same phase of a regular repetition of `period` points. The point itself is left out of its median, otherwise the
    deviations shrink and the robust scale (MAD x 1.4826) is underestimated."""
    x, values = reading["_x"], reading["_values"]
    n = len(values)
    if n < MIN_TREND_POINTS:
        return
    offsets = [-2 * period, -period, period, 2 * period]
    neighbours = np.full((n, len(offsets)), np.nan)
    for column, offset in enumerate(offsets):
        index = np.arange(n) + offset
        inside = (index >= 0) & (index < n)
        neighbours[inside, column] = values[index[inside]]
    enough = (~np.isnan(neighbours)).sum(axis=1) >= 2
    baseline = np.full(n, np.nan)
    baseline[enough] = np.nanmedian(neighbours[enough], axis=1)
    deviation = values - baseline
    usable = deviation[enough]
    scale = 1.4826 * float(np.median(np.abs(usable - np.median(usable)))) if len(usable) else 0.0
    reading["spikes"] = []
    if scale <= 0:
        reading["metrics"]["n_spikes"] = 0
        return
    flagged = np.flatnonzero(enough & (np.abs(np.nan_to_num(deviation)) > SPIKE_FACTOR * scale))
    reading["metrics"]["n_spikes"] = int(len(flagged))
    listed = sorted(sorted(flagged, key=lambda k: -abs(deviation[k]))[:MAX_SPIKES_LISTED])
    reading["spikes"] = [{"x_at": x.iloc[k], "direction": "above" if deviation[k] > 0 else "below"} for k in listed]


# ---------------------------------------------------------------- Q-Q plot (phase B)
QQ_LEVELS = ((1, 100), (5, 20), (25, MIN_SHAPE_VALUES), (50, MIN_SHAPE_VALUES), (75, MIN_SHAPE_VALUES), (95, 20), (99, 100))


def qq_reading(values: np.ndarray) -> dict[str, Any]:
    """Line of the Q-Q plot (`probplot`, as the figure) and observed against normal quantiles at the percentiles whose
    minimum size is met (1 and 99% from 100 values, 5 and 95% from 20, quartiles from 8), standardized with the mean and
    standard deviation like the normal curve of the histogram and of the capability.

    A scale from the quartiles (as R's qqline) reads very long tails better but, tried on simulated normal samples, it
    flagged a tail gap of 0.5 in 39% of the samples of 100 values (17% with the standard deviation): not used."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    out: dict[str, Any] = {"n": n, "line_r": None, "rows": []}
    if n < 3 or v.std() == 0:
        return out
    out["line_r"] = float(stats.probplot(v, dist="norm", fit=True)[1][2])
    if n < MIN_SHAPE_VALUES:
        return out
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    for percentile, minimum in QQ_LEVELS:
        if n >= minimum:
            observed = (float(np.quantile(v, percentile / 100)) - mean) / sd
            theoretical = float(stats.norm.ppf(percentile / 100))
            out["rows"].append({"percentile": percentile, "observed_z": observed, "theoretical_z": theoretical,
                                "difference": observed - theoretical})
    return out


# ---------------------------------------------------------------- capability (phase B)
def spec_reading(values: np.ndarray, lsl: float | None, usl: float | None) -> dict[str, Any]:
    """Values observed outside the specification limits (count and ppm), the normal estimate beyond each limit (the two
    tails whose sum is the existing `estimated_dpmo`: same mean, standard deviation and formula) and position of the
    mean between the limits."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    below = int((v < lsl).sum()) if lsl is not None else None
    above = int((v > usl).sum()) if usl is not None else None
    outside = (below or 0) + (above or 0)
    out = {"observed_below_lsl": below, "observed_above_usl": above, "observed_outside_limits": outside,
           "observed_ppm_below_lsl": 1e6 * below / n if below is not None else None,
           "observed_ppm_above_usl": 1e6 * above / n if above is not None else None,
           "observed_ppm_outside": 1e6 * outside / n,
           "estimated_ppm_below_lsl": 1e6 * float(stats.norm.cdf(lsl, loc=mean, scale=sd)) if lsl is not None else None,
           "estimated_ppm_above_usl": 1e6 * (1 - float(stats.norm.cdf(usl, loc=mean, scale=sd))) if usl is not None else None,
           "mean_offset_from_center_sd": None, "mean_offset_from_center_pct": None}
    if lsl is not None and usl is not None:
        centre = (lsl + usl) / 2
        out["mean_offset_from_center_sd"] = (mean - centre) / sd
        if usl > lsl:  # a share of the tolerance width (usl - lsl), not of the centre or of the mean
            out["mean_offset_from_center_pct"] = 100 * (float(v.mean()) - centre) / (usl - lsl)
    return out


# ---------------------------------------------------------------- box plot by group (phase B)
def group_boxes(values: pd.Series, groups: pd.Series, order: list[Any] | None = None) -> list[dict[str, Any]]:
    """Box of every group as drawn by plotly (`box_stats`), with standard deviation and skewness; a group of one value
    gets no statistic, which would be the observation itself."""
    frame = pd.DataFrame({"value": pd.Series(values, dtype=float).to_numpy(), "group": pd.Series(groups).to_numpy()})
    levels = order if order is not None else list(frame["group"].drop_duplicates())
    rows = []
    for level in levels:
        v = frame.loc[frame["group"] == level, "value"].to_numpy(dtype=float)
        if len(v) == 0:
            continue
        if len(v) == 1:
            rows.append({"group": str(level), "n": 1, **{key: None for key in BOX_KEYS}, "std": None, "skewness": None})
            continue
        sd = float(v.std(ddof=1))
        rows.append({"group": str(level), **box_stats(v), "std": sd,
                     "skewness": float(pd.Series(v).skew()) if len(v) >= MIN_SHAPE_VALUES and sd > 0 else None})
    return rows


BOX_KEYS = ("q1", "median", "q3", "iqr", "fence_low", "fence_high", "n_below", "n_above", "median_position")


# ---------------------------------------------------------------- before / after (phase B)
def paired_reading(before: pd.Series, after: pd.Series) -> dict[str, Any]:
    """Complete finite pairs of the same rows: how many go up, down or stay, quartiles and shape of the differences
    (after - before) and the correlation between the starting value and the change."""
    pairs = pd.concat([pd.to_numeric(before, errors="coerce"), pd.to_numeric(after, errors="coerce")], axis=1)
    pairs = pairs.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    start, diff = pairs[:, 0], pairs[:, 1] - pairs[:, 0]
    n = len(diff)
    q1, median, q3 = (float(item) for item in np.quantile(diff, [0.25, 0.5, 0.75]))
    usable = n >= MIN_SHAPE_VALUES and diff.std() > 0
    return {"n_pairs": n, "n_increased": int((diff > 0).sum()), "n_decreased": int((diff < 0).sum()),
            "n_unchanged": int((diff == 0).sum()), "diff_median": median, "diff_q1": q1, "diff_q3": q3,
            "diff_skewness": float(pd.Series(diff).skew()) if usable else None,
            "corr_before_difference": float(np.corrcoef(start, diff)[0, 1]) if usable and start.std() > 0 else None}


# ---------------------------------------------------------------- interaction chart (phase B)
def cell_means(data: pd.DataFrame, y_col: str, factor_a: str, factor_b: str) -> pd.DataFrame:
    """Mean of every cell in the order of the interaction chart (levels sorted as its group-by); a cell of one value
    gets no mean, which would be the observation itself."""
    frame = data[[y_col, factor_a, factor_b]].dropna().copy()
    frame[y_col] = pd.to_numeric(frame[y_col], errors="coerce")
    cells = frame.dropna().groupby([factor_a, factor_b])[y_col].agg(["size", "mean"]).reset_index()
    return pd.DataFrame({"level_a": cells[factor_a].astype(str), "level_b": cells[factor_b].astype(str),
                         "n": cells["size"].astype(int),
                         "mean": [float(m) if k >= 2 else None for k, m in zip(cells["size"], cells["mean"])]})


def interaction_profile(cells: pd.DataFrame) -> dict[str, Any]:
    """Lines of the interaction chart (one per level of B across the levels of A): change from the first to the last
    level of A, range of each line, largest difference between the steps of the lines and between two lines."""
    a_levels, b_levels = list(dict.fromkeys(cells["level_a"])), list(dict.fromkeys(cells["level_b"]))
    grid = cells.pivot(index="level_b", columns="level_a", values="mean").reindex(index=b_levels, columns=a_levels)
    grid = grid.astype(float)
    complete = grid.dropna()
    lines = []
    for level, row in grid.iterrows():
        known = row.dropna()
        ends = not np.isnan(row.iloc[0]) and not np.isnan(row.iloc[-1])
        lines.append({"level_b": level, "n_means": int(len(known)),
                      "mean_at_first_a": float(row.iloc[0]) if ends else None,
                      "mean_at_last_a": float(row.iloc[-1]) if ends else None,
                      "change_first_to_last": float(row.iloc[-1] - row.iloc[0]) if ends else None,
                      "effect_range": float(known.max() - known.min()) if len(known) >= 2 else None})
    values = complete.to_numpy()
    out = {"a_levels": a_levels, "b_levels": b_levels, "lines": lines, "n_complete_lines": int(len(complete)),
           "cells_single": int((cells["n"] == 1).sum()), "cells_missing": int(grid.isna().to_numpy().sum()),
           "mean_range": float(values.max() - values.min()) if values.size else None,
           "step_spread": None, "crossing": None}
    if len(complete) >= 2 and len(a_levels) >= 2:
        steps = np.diff(values, axis=1)
        out["step_spread"] = float((steps.max(axis=0) - steps.min(axis=0)).max())
        gaps = [values[i] - values[j] for i in range(len(values)) for j in range(i + 1, len(values))]
        out["crossing"] = float(max(min(gap.max(), -gap.min()) for gap in gaps))
    return out


# ---------------------------------------------------------------- residuals (phase C)
MIN_RESIDUAL_CURVE = 20  # plan 2.3: smooth curve from 20 pairs (the scatter's 10 serve Anscombe's quartet only)
MIN_DISTINCT_FITTED = 5  # as the scatter: with fewer distinct fitted values the residuals form columns, not a cloud
MIN_LAG_RESIDUALS = 30


def _column_rows(fitted: np.ndarray, residuals: np.ndarray, labels: np.ndarray | None) -> list[dict[str, Any]]:
    """Median and quartiles of the residuals of every column of the residual chart (one per group, or per distinct
    fitted value); a column of one residual gets no statistic, which would give back the observation itself."""
    keys = labels if labels is not None else fitted
    levels = list(dict.fromkeys(keys)) if labels is not None else sorted(set(fitted))
    rows = []
    for level in levels:
        mask = keys == level
        part = residuals[mask]
        row = {"group": str(level)} if labels is not None else {}
        quartiles = np.quantile(part, [0.25, 0.5, 0.75]) if len(part) >= 2 else [None] * 3
        q1, median, q3 = (float(item) if item is not None else None for item in quartiles)
        rows.append({**row, "fitted": float(fitted[mask].mean()), "n": int(len(part)), "q1": q1, "median": median,
                     "q3": q3, "iqr": q3 - q1 if q1 is not None else None})
    return rows


def residual_reading(fitted: Any, residuals: Any, residual_df: int, groups: Any = None) -> dict[str, Any]:
    """What the residual charts draw (plan C1): residuals against fitted values as a smooth line with the spread in
    thirds of the fitted values (from 20 residuals and 5 distinct fitted values), or median and quartiles of each column
    (one per group, or per distinct fitted value); residuals beyond 2 and 3 residual standard deviations (square root of
    the residual sum of squares over the residual degrees of freedom); Q-Q quantiles of the residuals; correlation of
    consecutive residuals in the order of the rows (from 30 residuals)."""
    f = np.array([float(f"{value:.10g}") for value in np.asarray(fitted, dtype=float)])  # equal fitted values of one cell
    r = np.asarray(residuals, dtype=float)
    n = len(r)
    sd = math.sqrt(float((r ** 2).sum()) / residual_df) if residual_df > 0 else 0.0
    out: dict[str, Any] = {"n": n, "residual_sd": sd if sd > 0 else None, "n_distinct_fitted": int(len(np.unique(f))),
                           "rows": [], "curve": None, "lag1": None, "mode": "too_few"}
    z = r / sd if sd > 0 else np.zeros(n)
    out["n_std_residual_above_2"] = int((np.abs(z) > 2).sum())
    out["n_std_residual_above_3"] = int((np.abs(z) > 3).sum())
    if groups is not None:
        out["mode"], out["rows"] = "groups", _column_rows(f, r, np.asarray(groups).astype(str))
    elif out["n_distinct_fitted"] < MIN_DISTINCT_FITTED:
        out["mode"], out["rows"] = "columns", _column_rows(f, r, None)
    elif n >= MIN_RESIDUAL_CURVE and sd > 0:
        curve = smooth_curve(f, r)
        if curve:
            table = curve["table"].rename(columns={"x": "fitted", "y_curve": "residual_curve"})
            out["mode"], out["curve"], out["rows"] = "curve", curve, table.to_dict(orient="records")
            out["bend_sd"] = float(np.abs(curve["values"]).max() / sd)
    if n >= MIN_LAG_RESIDUALS and sd > 0:
        out["lag1"] = float(_autocorrelations(r, 1)[1])
    bins = histogram_bins(r) if n and np.ptp(r) > 0 else None
    out["qq"] = qq_reading(r)
    out["distribution"] = distribution_measures(r, bin_counts(r, bins["edges"]) if bins else None)
    return out


# ---------------------------------------------------------------- control charts (phase C)
MIN_ZONE_POINTS = 25
ZONES = (("within 1 sigma", 0.0, 1.0), ("between 1 and 2 sigma", 1.0, 2.0), ("between 2 and 3 sigma", 2.0, 3.0),
         ("beyond 3 sigma", 3.0, math.inf))


def zone_shares(values: Any, center: float, sigma: Any) -> dict[str, Any]:
    """Share of the points of a control chart in the bands of 1, 2 and 3 sigma around the centre line, next to the
    share a normal distribution would give; `sigma` is one value or one per point (P chart). From 25 points."""
    v = np.asarray(values, dtype=float)
    s = np.broadcast_to(np.asarray(sigma, dtype=float), v.shape)
    n = len(v)
    out: dict[str, Any] = {"n": n, "rows": [], "within_1_pct": None, "zero_sigma": bool((s <= 0).any())}
    if n < MIN_ZONE_POINTS or out["zero_sigma"]:
        return out
    distance = np.abs(v - center) / s
    for name, low, high in ZONES:
        inside = (distance > low) & (distance <= high) if low > 0 else distance <= high
        expected = 2 * (stats.norm.cdf(min(high, 50.0)) - stats.norm.cdf(low))
        out["rows"].append({"zone": name, "n": int(inside.sum()), "percent": round(100 * float(inside.mean()), 1),
                            "expected_percent": round(100 * float(expected), 1)})
    out["within_1_pct"] = out["rows"][0]["percent"]
    return out


# ---------------------------------------------------------------- correlation heatmap
def pair_table(frame: pd.DataFrame, columns: list[str], correlation: pd.DataFrame,
               min_xi_pairs: int = MIN_XI_PAIRS_HEATMAP) -> pd.DataFrame:
    """One row per pair: r from the given matrix, complete pairs, xi in its higher direction (None below the minimum)."""
    rows = []
    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            pair = frame[[first, second]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            a, b = pair[first].to_numpy(dtype=float), pair[second].to_numpy(dtype=float)
            usable = len(pair) >= min_xi_pairs and a.std() > 0 and b.std() > 0
            xi = max(xi_coefficient(a, b), xi_coefficient(b, a)) if usable else None
            r = correlation.loc[first, second]
            rows.append({"var_a": first, "var_b": second, "r": float(r) if pd.notna(r) else None,
                         "n": int(len(pair)), "xi": xi})
    return pd.DataFrame(rows, columns=["var_a", "var_b", "r", "n", "xi"])
