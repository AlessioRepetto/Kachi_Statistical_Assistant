from __future__ import annotations

import pandas as pd


def create_pareto_table(data: pd.DataFrame, category_col: str, count_col: str | None = None) -> pd.DataFrame:
    """Create a Pareto table from raw records or already aggregated counts."""
    if category_col not in data.columns:
        raise ValueError("The category column is not present in the dataset.")

    if count_col and count_col in data.columns:
        table = data[[category_col, count_col]].copy()
        table[count_col] = pd.to_numeric(table[count_col], errors="coerce")
        table = table.dropna(subset=[category_col, count_col])
        grouped = table.groupby(category_col, dropna=False)[count_col].sum().reset_index()
        grouped.columns = ["category", "count"]
    else:
        grouped = data[category_col].fillna("<missing>").value_counts(dropna=False).reset_index()
        grouped.columns = ["category", "count"]

    grouped["count"] = pd.to_numeric(grouped["count"], errors="coerce").fillna(0)
    grouped = grouped[grouped["count"] > 0].sort_values("count", ascending=False).reset_index(drop=True)
    total = grouped["count"].sum()
    if total <= 0:
        raise ValueError("There are no positive counts to build the Pareto.")

    grouped["percentage"] = grouped["count"] / total * 100
    grouped["cumulative_count"] = grouped["count"].cumsum()
    grouped["cumulative_percentage"] = grouped["percentage"].cumsum()
    grouped["is_vital_few"] = grouped["cumulative_percentage"] <= 80
    if not grouped.empty:
        # Include the first category that makes cumulative exceed 80%.
        first_over = grouped.index[grouped["cumulative_percentage"] > 80]
        if len(first_over) > 0:
            grouped.loc[first_over[0], "is_vital_few"] = True
    grouped["rank"] = grouped.index + 1
    return grouped[["rank", "category", "count", "percentage", "cumulative_count", "cumulative_percentage", "is_vital_few"]]


def interpret_pareto(table: pd.DataFrame) -> str:
    if table.empty:
        return "The Pareto contains no valid categories."
    vital = table[table["is_vital_few"]]
    n_vital = len(vital)
    pct = vital["cumulative_percentage"].iloc[-1]
    cats = ", ".join(map(str, vital["category"].head(5).tolist()))
    return (
        f"The first {n_vital} categories explain about {pct:.1f}% of the total. "
        f"The priority categories are: {cats}. "
        "These items are the main candidates for cause analysis in the Analyze phase."
    )
