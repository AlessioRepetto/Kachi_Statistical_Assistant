from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from src.utils.compared_numbers import against, apart


def _clean_anova_data(data: pd.DataFrame, y_col: str, factor_cols: list[str]) -> pd.DataFrame:
    cols = [y_col] + factor_cols
    df = data[cols].copy().dropna()
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna(subset=[y_col])
    for col in factor_cols:
        df[col] = df[col].astype(str)
    if len(df) < 3:
        raise ValueError("At least 3 valid observations are required.")
    return df


def _to_records_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.reset_index().rename(columns={"index": "term"})
    return out


def group_summary(data: pd.DataFrame, y_col: str, group_col: str) -> pd.DataFrame:
    df = _clean_anova_data(data, y_col, [group_col])
    return (
        df.groupby(group_col, dropna=False)[y_col]
        .agg(n="count", mean="mean", std="std", median="median", min="min", max="max")
        .reset_index()
    )


def tukey_frame(tukey) -> pd.DataFrame:
    """The pairs of a Tukey HSD result with the values as computed. The summary table of statsmodels rounds them to four
    decimals, which can turn a significant difference into 0 with an interval from 0 to 0: it is used only for display.
    meandiff is the mean of group2 minus the mean of group1, as in that table."""
    first, second = tukey._multicomp.pairindices
    groups = tukey.groupsunique
    return pd.DataFrame({
        "group1": groups[first], "group2": groups[second],
        "meandiff": np.asarray(tukey.meandiffs, dtype=float), "p-adj": np.asarray(tukey.pvalues, dtype=float),
        "lower": np.asarray(tukey.confint, dtype=float)[:, 0], "upper": np.asarray(tukey.confint, dtype=float)[:, 1],
        "reject": np.asarray(tukey.reject, dtype=bool)})


def run_one_way_anova(data: pd.DataFrame, y_col: str, group_col: str, alpha: float = 0.05) -> dict:
    df = _clean_anova_data(data, y_col, [group_col]).rename(columns={y_col: "y", group_col: "group"})
    if df["group"].nunique() < 2:
        raise ValueError("The factor must have at least two levels.")
    if (df.groupby("group")["y"].count() < 2).any():
        raise ValueError("Each group should have at least 2 observations for a reliable ANOVA.")

    model = ols("y ~ C(group)", data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    anova_df = _to_records_frame(anova_table)
    p_value = float(anova_table.loc["C(group)", "PR(>F)"])

    tukey = pairwise_tukeyhsd(endog=df["y"], groups=df["group"], alpha=alpha)
    tukey_df = tukey_frame(tukey)

    residuals = pd.Series(model.resid, name="residuals")
    fitted = pd.Series(model.fittedvalues, name="fitted")

    return {
        "test_name": "One-way ANOVA",
        "alpha": alpha,
        "n": int(len(df)),
        "groups": int(df["group"].nunique()),
        "anova_table": anova_df,
        "group_summary": group_summary(data, y_col, group_col),
        "tukey_table": tukey_df,
        "p_value": p_value,
        "decision": "Reject H0" if p_value < alpha else "Do not reject H0",
        "model": model,
        "residuals": residuals,
        "fitted": fitted,
        "prepared_data": df,
    }


def run_two_way_anova(
    data: pd.DataFrame,
    y_col: str,
    factor_a: str,
    factor_b: str,
    alpha: float = 0.05,
    include_interaction: bool = True,
) -> dict:
    if factor_a == factor_b:
        raise ValueError("The two factors must be different.")
    df = _clean_anova_data(data, y_col, [factor_a, factor_b]).rename(
        columns={y_col: "y", factor_a: "factor_a", factor_b: "factor_b"}
    )
    if df["factor_a"].nunique() < 2 or df["factor_b"].nunique() < 2:
        raise ValueError("Both factors must have at least two levels.")

    formula = "y ~ C(factor_a) * C(factor_b)" if include_interaction else "y ~ C(factor_a) + C(factor_b)"
    model = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    anova_df = _to_records_frame(anova_table)

    residuals = pd.Series(model.resid, name="residuals")
    fitted = pd.Series(model.fittedvalues, name="fitted")

    decisions = []
    for _, row in anova_df.iterrows():
        p = row.get("PR(>F)", np.nan)
        if pd.notna(p):
            decisions.append({"term": row["term"], "p_value": float(p), "decision": "Reject H0" if p < alpha else "Do not reject H0"})
    decisions_df = pd.DataFrame(decisions)

    return {
        "test_name": "Two-way ANOVA",
        "alpha": alpha,
        "n": int(len(df)),
        "factor_a_levels": int(df["factor_a"].nunique()),
        "factor_b_levels": int(df["factor_b"].nunique()),
        "include_interaction": include_interaction,
        "factor_names": {"factor_a": factor_a, "factor_b": factor_b},
        "anova_table": anova_df,
        "decisions": decisions_df,
        "model": model,
        "residuals": residuals,
        "fitted": fitted,
        "prepared_data": df,
    }


def interpret_one_way_anova(result: dict) -> str:
    p = result["p_value"]
    alpha = result["alpha"]
    shown, level = apart(p, alpha, 4)  # never two values that read the same with opposite decisions
    if p < alpha:
        return (
            f"The ANOVA p-value is {shown}, below alpha={level}. "
            "There is statistical evidence that at least one group has a mean different from the others. "
            "See the Tukey post-hoc test to identify which pairs of groups differ."
        )
    return (
        f"The ANOVA p-value is {shown}, not below alpha={level}. "
        "There is not enough statistical evidence to conclude that the group means differ."
    )


INTERACTION_TERM = "C(factor_a):C(factor_b)"


def _p_text(p: float, alpha: float) -> str:
    """The p-value of a term whose decision was taken at `alpha`: never written so that it reads the same as alpha."""
    return "p < 0.001" if p < 0.001 < alpha else f"p = {against(p, alpha, 3)}"


def interpret_two_way_anova(result: dict) -> str:
    """The test of every term with its outcome and p-value, named with the columns of the data, and the outcome of the
    interaction in words: the lines of the interaction chart are a description, the interaction term is the test."""
    alpha = result["alpha"]
    names = result.get("factor_names") or {}
    a, b = names.get("factor_a", "factor_a"), names.get("factor_b", "factor_b")
    labels = {"C(factor_a)": f"'{a}'", "C(factor_b)": f"'{b}'", INTERACTION_TERM: f"interaction '{a}' × '{b}'"}
    outcomes, interaction = [], None
    for _, row in result["anova_table"].iterrows():
        term, p = str(row.get("term", "")), row.get("PR(>F)", np.nan)
        if term.lower() == "residual":
            continue
        if term == INTERACTION_TERM:
            interaction = bool(p < alpha) if pd.notna(p) else None
        outcomes.append(f"{labels.get(term, term)} "
                        + (f"{'significant' if p < alpha else 'not significant'} ({_p_text(float(p), alpha)})"
                           if pd.notna(p) else "not tested (no p-value)"))
    text = "Test of each term at the chosen level: " + "; ".join(outcomes)
    if INTERACTION_TERM not in set(result["anova_table"]["term"].astype(str)):
        return (text + f". The model has no interaction term: this result does not say whether the effect of '{b}' "
                f"depends on '{a}'; the lines of the interaction chart are not tested.")
    if interaction:
        return (text + ". Interpret the main effects alone with caution: the effect of one factor may depend on the "
                "level of the other.")
    if interaction is False:
        return (text + f". These data do not show that the effect of '{b}' depends on '{a}': a crossing or a changing "
                "distance between the lines of the interaction chart is within chance variation.")
    return text + "."
