from __future__ import annotations

import pandas as pd

FMEA_COLUMNS = [
    "process_step",
    "failure_mode",
    "failure_effect",
    "failure_cause",
    "current_controls",
    "severity",
    "occurrence",
    "detection",
    "recommended_action",
    "owner",
    "due_date",
]


def create_empty_fmea(n_rows: int = 5) -> pd.DataFrame:
    """Create an editable FMEA template."""
    n_rows = max(int(n_rows), 1)
    df = pd.DataFrame("", index=range(n_rows), columns=FMEA_COLUMNS)
    for col in ["severity", "occurrence", "detection"]:
        df[col] = 1
    df["due_date"] = pd.NaT
    return df


def calculate_rpn(fmea_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate RPN and return a sorted FMEA table."""
    if fmea_df.empty:
        raise ValueError("The FMEA table is empty.")
    df = fmea_df.copy()
    for col in ["severity", "occurrence", "detection"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"Column {col} contains non-numeric or missing values.")
        if not df[col].between(1, 10).all():
            raise ValueError(f"Column {col} must contain values from 1 to 10.")

    df["rpn"] = df["severity"] * df["occurrence"] * df["detection"]
    df["criticality_class"] = pd.cut(
        df["rpn"],
        bins=[-1, 99, 249, 1000],
        labels=["Low", "Medium", "High"],
    ).astype(str)
    df = df.sort_values(["rpn", "severity"], ascending=[False, False]).reset_index(drop=True)
    df["rank"] = df["rpn"].rank(method="dense", ascending=False).astype(int)
    return df


def interpret_fmea(ranked_fmea: pd.DataFrame, top_n: int = 5) -> str:
    """Generate a concise interpretation for FMEA results."""
    if ranked_fmea.empty:
        return "The FMEA contains no rows to interpret."
    high_count = int((ranked_fmea["criticality_class"] == "High").sum())
    top = ranked_fmea.head(top_n)
    top_modes = ", ".join(top["failure_mode"].fillna("").astype(str).replace("", "(no description)").tolist())
    return (
        f"The FMEA identifies {high_count} failure modes in the High class according to the RPN thresholds set. "
        f"The initial priorities are: {top_modes}. Remember, however, that a very high severity may require "
        "action even when the overall RPN is not the highest."
    )
