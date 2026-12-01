from __future__ import annotations

import pandas as pd

VALID_RELATIONSHIP_SCORES = {0, 1, 3, 9}


def calculate_weighted_scores(matrix: pd.DataFrame, ctq_weights: dict[str, float]) -> pd.DataFrame:
    """Calculate weighted Cause & Effect Matrix scores for each process input.

    The input dataframe must contain one row per process input and one column per CTQ/output.
    The index or the column ``input_variable`` identifies the process input.
    """
    if matrix.empty:
        raise ValueError("The Cause & Effect matrix is empty.")

    data = matrix.copy()
    if "input_variable" in data.columns:
        inputs = data["input_variable"].astype(str)
        score_data = data.drop(columns=["input_variable"])
    else:
        inputs = data.index.astype(str)
        score_data = data.copy()

    missing_weights = [col for col in score_data.columns if col not in ctq_weights]
    if missing_weights:
        raise ValueError(f"Weights are missing for these CTQs: {missing_weights}")

    score_data = score_data.apply(pd.to_numeric, errors="coerce").fillna(0)
    invalid_values = set(score_data.to_numpy().ravel()) - VALID_RELATIONSHIP_SCORES
    if invalid_values:
        raise ValueError("The matrix should use only the scores 0, 1, 3, 9.")

    weighted = score_data.copy()
    for col in weighted.columns:
        weighted[col] = weighted[col] * float(ctq_weights[col])

    total_weight = sum(float(v) for v in ctq_weights.values()) or 1.0
    result = pd.DataFrame({
        "input_variable": inputs,
        "weighted_score": weighted.sum(axis=1),
        "max_possible_score": 9 * total_weight,
    })
    result["score_percentage"] = result["weighted_score"] / result["max_possible_score"] * 100
    result = result.sort_values("weighted_score", ascending=False).reset_index(drop=True)
    result["rank"] = result["weighted_score"].rank(method="dense", ascending=False).astype(int)
    return result


def build_relationship_matrix(input_variables: list[str], ctq_names: list[str], default_score: int = 0) -> pd.DataFrame:
    """Create a default editable matrix for the Streamlit UI."""
    if not input_variables:
        raise ValueError("Enter at least one input variable.")
    if not ctq_names:
        raise ValueError("Enter at least one CTQ/output.")
    if default_score not in VALID_RELATIONSHIP_SCORES:
        raise ValueError("The default score must be 0, 1, 3 or 9.")
    return pd.DataFrame({"input_variable": input_variables, **{ctq: default_score for ctq in ctq_names}})


def interpret_cause_effect_scores(scores: pd.DataFrame, top_n: int = 3) -> str:
    """Generate a concise interpretation for C&E Matrix scores."""
    if scores.empty:
        return "The matrix contains no results to interpret."
    top = scores.head(top_n)
    names = ", ".join(top["input_variable"].astype(str).tolist())
    max_score = scores["weighted_score"].max()
    return (
        f"The priority variables according to the Cause & Effect matrix are: {names}. "
        f"The maximum observed score is {max_score:.2f}. These Xs should be priority candidates "
        "for data collection, statistical verification, DOE or improvement actions."
    )
