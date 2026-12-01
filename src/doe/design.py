from __future__ import annotations

from itertools import product
import pandas as pd


def generate_full_factorial_2level(
    factors: list[dict[str, object]],
    replicates: int = 1,
    randomize: bool = True,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a 2-level full factorial DOE plan.

    ``factors`` is a list of dictionaries with keys: name, low, high.
    The output includes coded levels (-1/+1) and real levels.
    """
    if len(factors) < 2:
        raise ValueError("Enter at least two factors for a factorial DOE.")
    if replicates < 1:
        raise ValueError("The number of replicates must be at least 1.")

    names = [str(f["name"]).strip() for f in factors]
    if any(not n for n in names):
        raise ValueError("All factors must have a name.")
    if len(set(names)) != len(names):
        raise ValueError("Factor names must be unique.")

    rows = []
    standard_order = 1
    for levels in product([-1, 1], repeat=len(factors)):
        coded = {f"{name}_coded": level for name, level in zip(names, levels)}
        real = {}
        for f, level in zip(factors, levels):
            name = str(f["name"]).strip()
            low = f.get("low", "Low")
            high = f.get("high", "High")
            real[name] = low if level == -1 else high
        for replicate in range(1, replicates + 1):
            rows.append({"standard_order": standard_order, "replicate": replicate, **coded, **real})
        standard_order += 1

    plan = pd.DataFrame(rows)
    if randomize:
        plan = plan.sample(frac=1, random_state=seed).reset_index(drop=True)
    else:
        plan = plan.reset_index(drop=True)
    plan.insert(0, "run_order", range(1, len(plan) + 1))
    return plan


def build_factor_table(n_factors: int) -> pd.DataFrame:
    """Create an editable factor table for Streamlit."""
    if n_factors < 2:
        raise ValueError("At least two factors are required.")
    labels = [chr(ord("A") + i) for i in range(n_factors)]
    return pd.DataFrame({
        "name": [f"Factor_{label}" for label in labels],
        "low": ["Low" for _ in labels],
        "high": ["High" for _ in labels],
    })


def summarize_doe_plan(plan: pd.DataFrame) -> dict[str, int]:
    """Return basic DOE plan summary."""
    coded_cols = [c for c in plan.columns if c.endswith("_coded")]
    return {
        "n_factors": len(coded_cols),
        "n_runs": len(plan),
        "n_unique_treatment_combinations": int(plan[coded_cols].drop_duplicates().shape[0]) if coded_cols else 0,
        "n_replicates": int(plan["replicate"].max()) if "replicate" in plan.columns else 1,
    }
