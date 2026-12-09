from __future__ import annotations

from math import exp, lgamma, sqrt

import numpy as np
import pandas as pd

# Constants for Xbar-R charts. Values cover subgroup sizes commonly used in training examples.
CONTROL_CHART_CONSTANTS = {
    2: {"A2": 1.880, "D3": 0.000, "D4": 3.267, "d2": 1.128},
    3: {"A2": 1.023, "D3": 0.000, "D4": 2.574, "d2": 1.693},
    4: {"A2": 0.729, "D3": 0.000, "D4": 2.282, "d2": 2.059},
    5: {"A2": 0.577, "D3": 0.000, "D4": 2.114, "d2": 2.326},
    6: {"A2": 0.483, "D3": 0.000, "D4": 2.004, "d2": 2.534},
    7: {"A2": 0.419, "D3": 0.076, "D4": 1.924, "d2": 2.704},
    8: {"A2": 0.373, "D3": 0.136, "D4": 1.864, "d2": 2.847},
    9: {"A2": 0.337, "D3": 0.184, "D4": 1.816, "d2": 2.970},
    10: {"A2": 0.308, "D3": 0.223, "D4": 1.777, "d2": 3.078},
}


def c4(n: int) -> float:
    """The unbiasing constant of the sample standard deviation for n values (n >= 2): E[s] = c4(n) * sigma."""
    return sqrt(2.0 / (n - 1)) * exp(lgamma(n / 2) - lgamma((n - 1) / 2))


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


def detect_points_beyond_limits(values: pd.Series, lcl: float, ucl: float) -> pd.DataFrame:
    rows = []
    for idx, value in values.items():
        if pd.isna(value):
            continue
        if value > ucl or value < lcl:
            rows.append({"index": idx, "value": float(value), "rule": "Point beyond control limits", "lcl": lcl, "ucl": ucl})
    return pd.DataFrame(rows)


def detect_runs_same_side(values: pd.Series, center: float, run_length: int = 8) -> pd.DataFrame:
    rows = []
    signs = values.apply(lambda x: 1 if x > center else (-1 if x < center else 0))
    current_sign = 0
    current_start = None
    current_len = 0
    for pos, (idx, sign) in enumerate(signs.items()):
        if sign == 0:
            current_sign = 0
            current_start = None
            current_len = 0
            continue
        if sign == current_sign:
            current_len += 1
        else:
            current_sign = sign
            current_start = idx
            current_len = 1
        if current_len >= run_length:
            rows.append({"index": idx, "value": float(values.loc[idx]), "rule": f"{run_length} points on same side of center line", "run_start": current_start})
    return pd.DataFrame(rows)


def calculate_imr_chart(data: pd.DataFrame, value_col: str, order_col: str | None = None) -> dict:
    df = data[[value_col] + ([order_col] if order_col else [])].copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[value_col])
    if order_col:
        df = df.sort_values(order_col)
    df = df.reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("At least 3 observations are required for a minimal I-MR chart.")

    values = df[value_col].astype(float)
    moving_ranges = values.diff().abs().dropna()
    mr_bar = moving_ranges.mean()
    center = values.mean()
    sigma = mr_bar / 1.128 if mr_bar > 0 else 0.0
    i_ucl = center + 3 * sigma
    i_lcl = center - 3 * sigma
    mr_center = mr_bar
    mr_ucl = 3.267 * mr_bar
    mr_lcl = 0.0

    i_viol = pd.concat([
        detect_points_beyond_limits(values, i_lcl, i_ucl),
        detect_runs_same_side(values, center, 8),
    ], ignore_index=True)
    mr_viol = detect_points_beyond_limits(moving_ranges, mr_lcl, mr_ucl)

    return {
        "chart_type": "I-MR",
        "data": df,
        "values": values,
        "moving_ranges": moving_ranges,
        "individual_limits": {"center": float(center), "ucl": float(i_ucl), "lcl": float(i_lcl), "sigma": float(sigma)},
        "mr_limits": {"center": float(mr_center), "ucl": float(mr_ucl), "lcl": float(mr_lcl)},
        "violations_individual": i_viol,
        "violations_mr": mr_viol,
    }


def calculate_xbar_r_chart(data: pd.DataFrame, value_col: str, subgroup_col: str, order_col: str | None = None) -> dict:
    cols = [value_col, subgroup_col] + ([order_col] if order_col else [])
    df = data[cols].copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col, subgroup_col])
    if order_col:
        df = df.sort_values(order_col)

    grouped = df.groupby(subgroup_col, sort=False)[value_col]
    summary = grouped.agg(["mean", "count", lambda x: x.max() - x.min()]).reset_index()
    summary.columns = [subgroup_col, "xbar", "n", "range"]
    if summary.empty or len(summary) < 2:
        raise ValueError("At least 2 subgroups are required.")
    subgroup_sizes = summary["n"].unique()
    if len(subgroup_sizes) != 1 or int(subgroup_sizes[0]) > 10:
        return _xbar_s(summary.assign(s=grouped.std(ddof=1).to_numpy()), subgroup_col)
    n = int(subgroup_sizes[0])
    if n not in CONTROL_CHART_CONSTANTS:
        raise ValueError("Subgroup size not supported. Use subgroups of 2 to 10 observations.")

    constants = CONTROL_CHART_CONSTANTS[n]
    xbarbar = summary["xbar"].mean()
    rbar = summary["range"].mean()
    x_ucl = xbarbar + constants["A2"] * rbar
    x_lcl = xbarbar - constants["A2"] * rbar
    r_ucl = constants["D4"] * rbar
    r_lcl = constants["D3"] * rbar

    x_viol = pd.concat([
        detect_points_beyond_limits(summary["xbar"], x_lcl, x_ucl),
        detect_runs_same_side(summary["xbar"], xbarbar, 8),
    ], ignore_index=True)
    r_viol = detect_points_beyond_limits(summary["range"], r_lcl, r_ucl)

    return {
        "chart_type": "Xbar-R",
        "summary": summary,
        "subgroup_col": subgroup_col,
        "n": n,
        "xbar_limits": {"center": float(xbarbar), "ucl": float(x_ucl), "lcl": float(x_lcl)},
        "r_limits": {"center": float(rbar), "ucl": float(r_ucl), "lcl": float(r_lcl)},
        "violations_xbar": x_viol,
        "violations_r": r_viol,
    }


def _xbar_s(summary: pd.DataFrame, subgroup_col: str) -> dict:
    """The chart of the subgroup means for subgroups of different sizes, or larger than 10: X-bar and S charts with
    the limits of each subgroup computed with its own size (Montgomery, Introduction to Statistical Quality Control,
    6.3.2). Sigma is the pooled standard deviation within the subgroups, made unbiased with c4 of its degrees of
    freedom plus one; the X-bar limits are the grand mean (weighted by size) +- 3 sigma / sqrt(n_i), the S chart has
    centre c4(n_i) sigma and limits sigma (c4(n_i) +- 3 sqrt(1 - c4(n_i)^2)), the lower one not below 0."""
    if int(summary["n"].min()) < 2:
        raise ValueError("Every subgroup needs at least 2 values for the chart of the subgroup means.")
    n = summary["n"].to_numpy(dtype=float)
    freedom = float((n - 1).sum())
    pooled = sqrt(float(((n - 1) * summary["s"].to_numpy(dtype=float) ** 2).sum()) / freedom)
    sigma = pooled / c4(int(round(freedom)) + 1)
    grand = float((summary["xbar"] * n).sum() / n.sum())
    factor = np.array([c4(int(size)) for size in n])
    half = 3 * sigma / np.sqrt(n)
    summary = summary.assign(x_lcl=grand - half, x_ucl=grand + half, s_center=factor * sigma,
                             s_lcl=np.maximum(0.0, sigma * (factor - 3 * np.sqrt(1 - factor ** 2))),
                             s_ucl=sigma * (factor + 3 * np.sqrt(1 - factor ** 2)))

    def beyond(column: str, low: str, high: str) -> pd.DataFrame:
        out = summary[(summary[column] > summary[high]) | (summary[column] < summary[low])]
        return pd.DataFrame([{"index": index, "value": float(row[column]), "rule": "Point beyond control limits",
                              "lcl": float(row[low]), "ucl": float(row[high])} for index, row in out.iterrows()])

    x_viol = pd.concat([beyond("xbar", "x_lcl", "x_ucl"), detect_runs_same_side(summary["xbar"], grand, 8)],
                       ignore_index=True)
    typical = int(summary["n"].mode().iloc[0])
    at_typical = summary[summary["n"] == typical].iloc[0]
    return {
        "chart_type": "Xbar-S",
        "summary": summary,
        "subgroup_col": subgroup_col,
        "n": None,
        "sizes": {int(size): int(count) for size, count in summary["n"].value_counts().sort_index().items()},
        "typical_size": typical,
        "sigma": float(sigma),
        "xbar_limits": {"center": grand, "ucl": float(at_typical["x_ucl"]), "lcl": float(at_typical["x_lcl"])},
        "s_limits": {"center": float(at_typical["s_center"]), "ucl": float(at_typical["s_ucl"]),
                     "lcl": float(at_typical["s_lcl"])},
        "violations_xbar": x_viol,
        "violations_s": beyond("s", "s_lcl", "s_ucl"),
    }


def calculate_p_chart(data: pd.DataFrame, defective_col: str, sample_size_col: str | None = None, order_col: str | None = None) -> dict:
    cols = [defective_col] + ([sample_size_col] if sample_size_col else []) + ([order_col] if order_col else [])
    df = data[cols].copy()
    df[defective_col] = pd.to_numeric(df[defective_col], errors="coerce")
    if sample_size_col:
        df[sample_size_col] = pd.to_numeric(df[sample_size_col], errors="coerce")
        df = df.dropna(subset=[defective_col, sample_size_col])
        df = df[df[sample_size_col] > 0]
        df["p"] = df[defective_col] / df[sample_size_col]
        n = df[sample_size_col]
    else:
        df = df.dropna(subset=[defective_col])
        # Treat each row as a Bernoulli observation and aggregate by order if provided, otherwise one global sequence.
        if order_col:
            grouped = df.groupby(order_col, sort=True)[defective_col].agg(["sum", "count"]).reset_index()
        else:
            grouped = df.reset_index().rename(columns={"index": "sample"})
            grouped = grouped.assign(sum=grouped[defective_col], count=1)[["sample", "sum", "count"]]
            order_col = "sample"
        df = grouped.rename(columns={"sum": defective_col, "count": "sample_size"})
        sample_size_col = "sample_size"
        df["p"] = df[defective_col] / df[sample_size_col]
        n = df[sample_size_col]

    if order_col and order_col in df.columns:
        df = df.sort_values(order_col).reset_index(drop=True)
        n = df[sample_size_col]
    if len(df) < 2:
        raise ValueError("At least 2 samples/subgroups are required for a P chart.")

    pbar = df[defective_col].sum() / df[sample_size_col].sum()
    sigma = np.sqrt(pbar * (1 - pbar) / n)
    df["center"] = pbar
    df["ucl"] = np.minimum(1.0, pbar + 3 * sigma)
    df["lcl"] = np.maximum(0.0, pbar - 3 * sigma)
    viol = df[(df["p"] > df["ucl"]) | (df["p"] < df["lcl"])].copy()
    viol["rule"] = "Point beyond control limits"
    return {"chart_type": "P", "data": df, "center": float(pbar), "violations": viol}


def calculate_c_chart(data: pd.DataFrame, count_col: str, order_col: str | None = None) -> dict:
    df = data[[count_col] + ([order_col] if order_col else [])].copy()
    df[count_col] = pd.to_numeric(df[count_col], errors="coerce")
    df = df.dropna(subset=[count_col])
    if order_col:
        df = df.sort_values(order_col)
    df = df.reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("At least 2 observations are required for a C chart.")
    cbar = df[count_col].mean()
    sigma = np.sqrt(cbar)
    ucl = cbar + 3 * sigma
    lcl = max(0.0, cbar - 3 * sigma)
    values = df[count_col].astype(float)
    viol = pd.concat([
        detect_points_beyond_limits(values, lcl, ucl),
        detect_runs_same_side(values, cbar, 8),
    ], ignore_index=True)
    return {"chart_type": "C", "data": df, "limits": {"center": float(cbar), "ucl": float(ucl), "lcl": float(lcl)}, "violations": viol}


def interpret_control_chart(result: dict) -> str:
    chart = result.get("chart_type", "control")
    if chart == "I-MR":
        n_viol = len(result["violations_individual"]) + len(result["violations_mr"])
    elif chart == "Xbar-R":
        n_viol = len(result["violations_xbar"]) + len(result["violations_r"])
    elif chart == "Xbar-S":
        n_viol = len(result["violations_xbar"]) + len(result["violations_s"])
    else:
        n_viol = len(result.get("violations", []))
    if n_viol == 0:
        return f"The {chart} chart shows no violations of the implemented rules. The process appears stable with respect to these criteria, pending further checks on the context."
    return f"The {chart} chart shows {n_viol} potential special-cause signals. Before interpreting capability or performance, these points/sequences should be investigated."
