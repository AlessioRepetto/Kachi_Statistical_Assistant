from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.compared_numbers import apart


def _clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


def calculate_capability(data: pd.DataFrame, value_col: str, lsl: float | None = None, usl: float | None = None, target: float | None = None) -> dict:
    if lsl is None and usl is None:
        raise ValueError("Enter at least one specification limit: LSL or USL.")
    x = _clean_numeric(data[value_col])
    if len(x) < 5:
        raise ValueError("At least 5 numeric observations are required for a minimal capability.")
    mean = x.mean()
    std = x.std(ddof=1)
    if std <= 0 or pd.isna(std):
        raise ValueError("The standard deviation must be positive.")

    cp = np.nan
    if lsl is not None and usl is not None:
        cp = (usl - lsl) / (6 * std)
        cpk = min((usl - mean) / (3 * std), (mean - lsl) / (3 * std))
    elif usl is not None:
        cpk = (usl - mean) / (3 * std)
    else:
        cpk = (mean - lsl) / (3 * std)
    pp = cp
    ppk = cpk

    lower_tail = stats.norm.cdf(lsl, loc=mean, scale=std) if lsl is not None else 0.0
    upper_tail = 1 - stats.norm.cdf(usl, loc=mean, scale=std) if usl is not None else 0.0
    dpmo = (lower_tail + upper_tail) * 1_000_000
    sigma_level = stats.norm.ppf(1 - dpmo / 1_000_000) + 1.5 if 0 < dpmo < 1_000_000 else np.nan

    normality_p = np.nan
    normality_stat = np.nan
    if 3 <= len(x) <= 5000:
        normality_stat, normality_p = stats.shapiro(x)

    summary = pd.DataFrame([{
        "n": int(len(x)),
        "mean": float(mean),
        "std_overall": float(std),
        "lsl": lsl,
        "usl": usl,
        "target": target,
        "cp": float(cp) if pd.notna(cp) else np.nan,
        "cpk": float(cpk),
        "pp": float(pp) if pd.notna(pp) else np.nan,
        "ppk": float(ppk),
        "estimated_dpmo": float(dpmo),
        "estimated_sigma_level": float(sigma_level) if pd.notna(sigma_level) else np.nan,
        "normality_statistic": float(normality_stat) if pd.notna(normality_stat) else np.nan,
        "normality_p_value": float(normality_p) if pd.notna(normality_p) else np.nan,
    }])
    return {"values": x, "summary": summary, "lsl": lsl, "usl": usl, "target": target}


def interpret_capability(result: dict, cpk_threshold: float = 1.33, alpha: float = 0.05) -> str:
    row = result["summary"].iloc[0]
    cpk = row["cpk"]
    shown, level = f"{cpk:.3f}", f"{cpk_threshold:.2f}"
    if (float(shown) < float(level)) != (cpk < cpk_threshold) or (float(shown) == float(level)) != (cpk == cpk_threshold):
        # never two values that read the same, or in the reverse order, with the reading of the true values (block 1,
        # check of 15 December 2026): both with the digits that tell them apart
        shown, level = apart(float(cpk), float(cpk_threshold), 3)
    msg = f"The estimated Cpk is {shown}. "
    if cpk >= cpk_threshold:
        msg += f"It is at or above the reference threshold {level}; the process appears capable with respect to the limits entered, if stable and consistent with the assumptions. "
    else:
        msg += f"It is below the reference threshold {level}; the process may not be sufficiently capable with respect to the limits entered. "
    p = row.get("normality_p_value", np.nan)
    if pd.notna(p) and p < alpha:
        msg += "The normality test suggests caution: capability indices based on the normal distribution may be misleading. "
    msg += "The capability should preferably be interpreted after verifying process stability with a control chart."
    return msg
