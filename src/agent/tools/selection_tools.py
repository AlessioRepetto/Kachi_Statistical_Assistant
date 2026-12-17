"""Multiple linear regression with the selection of the columns (plan «registro e metodo», phase 2).

The method written for the Statistical Assessment in `dmaic_auto.run.select` (file 17 §4), moved here so that the
chat, page 07 and the assessment use one implementation. Every model of the selection is the registered multiple
regression with its own gates (`gated_fit`: dataset contract, suitability of the roles, parameters and checks,
executor, result contract), without the evidence store: only the result of the selection becomes evidence.

CRITERION (user decision of 10 December 2026, PROMPT_GIUDICE_E_DOMANDE.md third version; it replaces the full-model
criterion of 2 and 8 December 2026): always forward selection. At each step a candidate column can enter only if the
p-value of the partial F test of all its terms is below 5% divided by the number of candidate columns AND every VIF of
the model with it (the VIF table of the registered regression) stays below 5; among those, the one with the lowest
p-value enters; it stops when none can. A column significant at the last step but blocked by the VIF is read as not
separable from the columns of the model whose VIF, or its own, reaches 5 with it, with the reason. Only this is read as
not separable: a column that passes alone and not with the others of the model adds no demonstrated evidence (piano A,
B, D, G of 14 December 2026, §1.3). Method of the application, not of the course material (03b §8.1 declares no
protocol for nominal columns).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from scipy import stats

from src.agent.schemas import AgentToolResult
from src.agent.tools.common import json_safe
from src.utils.compared_numbers import apart

ALPHA = 0.05
VIF_LIMIT = 5  # user decision of 10 December 2026: every VIF of the model below 5
TOOL = "multiple_linear_regression"  # the registered regression every model of the selection goes through
OPERATION = "fit_multiple_regression"  # its operation, for the suitability of the roles
EXECUTION_FAILED = "The calculation was not completed because of a controlled internal error; no result was produced."
CONTRACT_FAILED = ("The result of the calculation does not meet the expected contract: the analysis was stopped and no "
                   "unvalidated data was used.")


@dataclass
class Fit:
    """One model of the selection: the validated payload of the registered regression, or why it was refused."""
    columns: tuple
    done: bool
    payload: dict | None = None
    native: AgentToolResult | None = None  # the executor's own result, for the artifacts of the final model
    reason: str = ""

    @property
    def metrics(self) -> dict:
        return (self.payload or {}).get("key_metrics") or {}

    def table(self, name: str) -> list[dict]:
        return ((self.payload or {}).get("tables_as_records") or {}).get(name) or []


def column_limit() -> int:
    """The most columns the registered multiple regression fits (its `x_cols`)."""
    from src.agent.capability_registry import get_capability

    return next(s.max_items for s in get_capability(TOOL).parameters if s.name == "x_cols")


def group_label(value: Any) -> str:
    """A value of a numeric column written as a group, as the column writes it: `1`, not `1.0`, for a whole number."""
    value = value.item() if hasattr(value, "item") else value
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def as_groups(data: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """The table with the numeric columns named in `columns` written as text, so the regression reads them by groups
    (one term per group against the reference group) under their own name; empty cells stay empty. Also the columns
    written so (a column already read by groups is left as it is)."""
    numeric = [c for c in columns if c in data.columns and pd.api.types.is_numeric_dtype(data[c])
               and not pd.api.types.is_bool_dtype(data[c])]
    if not numeric:
        return data, []
    work = data.copy()
    for c in numeric:
        work[c] = data[c].map(group_label, na_action="ignore").astype(object)
    return work, numeric


def refused_text(names: list[str], alone: dict, full: Fit) -> str:
    return ("No model can be estimated with these columns: the multiple regression refused every column alone ("
            + "; ".join(f"{c}: {alone[c].reason}" for c in names) + f") and the model with all of them ({full.reason}).")


def _messages(issues) -> str:
    return "; ".join(dict.fromkeys(str(getattr(i, "message", i)) for i in issues)) or "refused"


def gated_fit(data: pd.DataFrame, y: str, columns: list[str], alpha: float = ALPHA,
              profiles: dict | None = None) -> Fit:
    """The registered multiple regression of `y` on `columns`, through the same gates as a step of the chat
    (`conversation_tools.execute_batch`): dataset contract, suitability of the response and of the predictors,
    parameters and their checks, the executor, the result contract. Nothing is recorded. `profiles` caches the
    profile of a column on these rows."""
    from src.agent.capability_registry import get_capability
    from src.agent.nodes.assess_suitability import assess_variable
    from src.agent.validation import check_dataset_contract, resolve_parameters, validate_tool_result
    from src.agent.variable_profile import MAX_PROFILED_COLUMNS, Suitability, profile_variable

    capability, key = get_capability(TOOL), tuple(columns)
    contract = check_dataset_contract(capability, data)
    if contract.errors:
        return Fit(key, False, reason=_messages(contract.errors))
    profiled = [str(c) for c in list(data.columns)[:MAX_PROFILED_COLUMNS]]
    unsuitable = []
    for column, role in ((y, "response"), *((c, "predictor") for c in columns)):
        if column not in profiled or data.columns.duplicated().any():
            continue
        cache = profiles if profiles is not None else {}
        if column not in cache:
            cache[column] = profile_variable(data[column], column)
        verdict, why = assess_variable(OPERATION, role, cache[column])
        if verdict in (Suitability.UNSUITABLE, Suitability.NEEDS_SEMANTIC_CONFIRMATION):
            unsuitable.append(f"Multiple linear regression is not suitable with “{column}”: {why}.")
    if unsuitable:
        return Fit(key, False, reason=_messages(unsuitable))
    resolution = resolve_parameters(capability, {"y_col": y, "x_cols": list(columns), "alpha": alpha}, data)
    if not resolution.valid:
        return Fit(key, False, reason=_messages(resolution.issues))
    try:
        native = capability.executor(data, resolution.approved)
        payload = validate_tool_result(capability, native)
    except ValueError:
        return Fit(key, False, reason=CONTRACT_FAILED)
    except Exception:  # the gate of the executor: a failed calculation is a refusal, never a result
        return Fit(key, False, reason=EXECUTION_FAILED)
    return Fit(key, True, payload, native)


def partial_f(big: Fit, small: Fit | None) -> tuple[float | None, float | None]:
    """The partial F test of the terms a bigger model adds to a smaller one fitted on the same rows, from the
    registered regression's own outputs: q = p_big − p_small, df = n − p_big − 1, F = ((R²_big − R²_small) / q) /
    ((1 − R²_big) / df). Without a smaller model the intercept alone (R² 0, no term). Returns the p-value and the R²
    the terms add (the size of the effect next to the test); a model refused, other rows, or nothing to test: None."""
    if not big.done or (small is not None and not small.done):
        return None, None
    m = big.metrics
    s = small.metrics if small is not None else {"n": m.get("n"), "n_predictors_after_encoding": 0, "r_squared": 0.0}
    n, p_big, r2 = m.get("n"), m.get("n_predictors_after_encoding"), m.get("r_squared")
    if None in (n, p_big, r2, s.get("r_squared")) or s.get("n") != n:
        return None, None
    q, df = p_big - s["n_predictors_after_encoding"], n - p_big - 1
    if q < 1 or df < 1 or r2 >= 1:
        return None, None
    added = r2 - s["r_squared"]
    return float(stats.f.sf(max((added / q) / ((1 - r2) / df), 0.0), q, df)), float(added)


def owners(fit: Fit) -> dict[str, str]:
    """The column each term of a model belongs to: the terms of a column read by groups from the encoding table of
    the registered regression; a numeric column is its own term."""
    return {term: row["variable"] for row in fit.table("encoding") for term in row.get("encoded_columns") or []}


def high_vif(fit: Fit) -> dict[str, float | None]:
    """The columns of a model with a term whose VIF (the table of the registered regression) reaches `VIF_LIMIT`,
    with the highest such VIF; None when it could not be computed or is infinite. A model with one term has no VIF."""
    if not fit.done or (fit.metrics.get("n_predictors_after_encoding") or 0) < 2:
        return {}
    owner, out = owners(fit), {}
    for row in fit.table("vif"):
        value = row.get("vif")
        finite = value is not None and math.isfinite(value)
        if finite and value < VIF_LIMIT:
            continue
        column = owner.get(row["variable"], row["variable"])
        before = out.get(column, 0.0)
        out[column] = None if not finite or before is None else max(before, float(value))
    return out


def max_vif(fit: Fit | None) -> float | None:
    """The highest finite VIF of a model, or None (one term, or none computed)."""
    values = [r["vif"] for r in (fit.table("vif") if fit is not None else []) if r.get("vif") is not None
              and math.isfinite(r["vif"])]
    return max(values) if values else None


def residuals(fit: Fit) -> dict:
    m = fit.metrics
    return {"residual_bend": m.get("residual_bend"), "residual_fan": m.get("residual_fan"),
            "beyond_2_sd": m.get("n_std_residual_above_2"), "beyond_3_sd": m.get("n_std_residual_above_3")}


@dataclass
class Selection:
    """The outcome of the method: the selection, or `refused` when no model can be estimated."""
    y: str
    candidates: list[str]
    threshold: float
    refused: str | None = None
    method: str = "forward"
    columns: list[str] = field(default_factory=list)  # in their order of entry
    full: Fit | None = None  # fitted only when every column alone is refused, for the reason of the refusal
    alone: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    blocked: dict = field(default_factory=dict)  # significant at the last step, kept out by the VIF
    not_tested: list[dict] = field(default_factory=list)
    reading: dict = field(default_factory=dict)
    final: Fit | None = None
    limit: int = 0
    limit_reached: bool = False


def select(data: pd.DataFrame, y: str, names: list[str], alpha: float = ALPHA) -> Selection:
    """The method (user decision of 10 December 2026): forward selection. At each step a candidate can enter only if
    its p-value in the model with the columns already in is below `alpha` divided by the number of candidate columns
    and every VIF of the model with it is below `VIF_LIMIT`; among those the one with the lowest p-value enters; every
    coefficient is estimated again and the residuals are read again; it stops when no column can enter. Reading of
    each column at the same threshold, from the last test actually made on it: holds (in the final model); not separable
    (significant at the last step but kept out by the VIF, from the columns whose VIF reaches the limit with it); no
    additional evidence (it passes alone on the same rows, not with the other columns of the test); does not hold; not
    estimable (the column or its test with the others could not be computed, with the reason); or not tested (the limit
    of columns was reached first).

    The p-value of a column is that of the partial F test of all its terms (`partial_f`): the model with the column
    against the same model without it, both fitted on the rows complete for the measure and the columns of the bigger
    model. Refused, with the reasons, when no model can be estimated: every column alone and the full model refused.
    The registered regression fits at most `column_limit()` columns: when that limit stops the method, it says so."""
    threshold, profiles, fits = alpha / len(names), {}, {}

    def model(columns: list[str], on: pd.Series | None = None) -> Fit:
        used = data if on is None or bool(on.all()) else data.loc[on]
        key = (tuple(columns), None if used is data else on.to_numpy().tobytes())
        if key not in fits:
            fits[key] = gated_fit(used, y, list(columns), alpha, profiles.setdefault(key[1], {}))
        return fits[key]

    def complete(columns: list[str]) -> pd.Series:
        return data[[y, *columns]].notna().all(axis=1)

    def compare(c: str, others: list[str], big: Fit | None = None) -> tuple[float | None, float | None]:
        """Column c given the others: the model with c against the others alone, on the rows of the bigger model."""
        big = model(others + [c]) if big is None else big
        return partial_f(big, model(others, complete(others + [c])) if others else None)

    out = Selection(y, list(names), threshold, limit=column_limit())
    out.alone = {c: model([c]) for c in names}
    if not any(f.done for f in out.alone.values()):
        out.full = full = model(names)
        if not full.done:
            out.refused = refused_text(names, out.alone, full)
            return out
    alone = {c: compare(c, [], out.alone[c]) for c in names}
    while True:
        trials = {c: out.alone[c] if not out.columns else model(out.columns + [c])
                  for c in names if c not in out.columns}
        tested = {c: compare(c, out.columns, t) for c, t in trials.items()}
        p = {c: v[0] for c, v in tested.items() if v[0] is not None}
        step = len(out.steps) + 1
        out.not_tested += [{"step": step, "column": c, "reason": trials[c].reason or
                            "the model without it could not be compared on the same rows"}
                           for c in trials if c not in p and out.alone[c].done]
        significant = [c for c in p if p[c] < threshold]
        high = {c: found for c in significant if (found := high_vif(trials[c]))}
        best = min((c for c in significant if c not in high), key=lambda c: (p[c], names.index(c)), default=None)
        if best is None:
            out.blocked = {c: {"step": step, "p_value": p[c], "r_squared_added": tested[c][1], "high": high[c],
                               "vif": max((v for v in high[c].values() if v is not None), default=None)
                               if None not in high[c].values() else None} for c in high}
            out.limit_reached = len(out.columns) >= out.limit and len(out.columns) < len(names)
            break
        out.columns = out.columns + [best]
        m = trials[best].metrics
        out.steps.append({"step": step, "column": best, "p_value": p[best], "columns": list(out.columns),
                          "n": m.get("n"), "r_squared": m.get("r_squared"), "r_squared_added": tested[best][1],
                          "max_vif": max_vif(trials[best]), **residuals(trials[best])})
    out.limit_reached = out.limit_reached or len(names) > out.limit
    out.final = model(out.columns) if out.columns else None
    in_model = {c: compare(c, [z for z in out.columns if z != c], out.final) for c in out.columns}
    holds = [c for c in out.columns if (v := in_model[c][0]) is not None and v < threshold]

    def alone_on(c: str, others: list[str]) -> float | None:
        """The p-value of c alone on the rows of its test with `others`: the individual one when the rows are the same,
        otherwise the model of c alone fitted again on the rows complete for the response, `others` and c."""
        rows = complete(others + [c])
        if int(rows.sum()) == int(complete([c]).sum()):
            return alone[c][0]
        return partial_f(model([c], rows), None)[0]

    def overlap(c: str, high: dict) -> list[str]:
        """The columns of the model a VIF-blocked column overlaps with: those whose VIF reaches the limit with it;
        when only its own does, those with which, two at a time, a VIF reaches it; else every column of the model."""
        named = [z for z in out.columns if z in high]
        return named or [z for z in out.columns if high_vif(model([z, c]))] or list(out.columns)

    for c in names:
        inside = c in out.columns
        others = [z for z in out.columns if z != c]
        # the last test actually made on this column: in the final model, or of adding it at the last step
        big = out.final if inside else trials.get(c)
        test_p = (in_model if inside else tested).get(c, (None, None))[0]
        same = None
        if test_p is not None and others and (inside or len(out.columns) < out.limit):
            same = alone_on(c, others)
        if c in holds:
            r = {"reading": "holds"}
        elif c in out.blocked:
            b = out.blocked[c]
            vif = "not computable" if b["vif"] is None else f"{b['vif']:.3g}"
            r = {"reading": "not_separable", "from": overlap(c, b["high"]), "blocked_by_vif": True,
                 "reason": (f"VIF: it is significant given the columns in the model (p-value "
                            f"{_against(b['p_value'], threshold)} at step {b['step']}), but with it the VIF of {_names(b['high'])} reaches {vif}, at or "
                            f"above {VIF_LIMIT}: its effect cannot be separated from theirs in these data")}
        elif not out.alone[c].done:
            r = {"reading": "not_estimable", "reason": out.alone[c].reason}
        elif not inside and len(out.columns) >= out.limit:
            r = {"reading": "not_tested",
                 "reason": f"the limit of {out.limit} columns of the model was reached before this column could be "
                           "tested with them"}
        elif test_p is None:
            why = (big.reason if big is not None and not big.done else
                   "the model with it could not be compared with the model without it on the same rows")
            r = {"reading": "not_estimable", "reason": why}
        elif others and same is not None and same < threshold:
            where = "in the final model with" if inside else "added to"
            r = {"reading": "no_additional_evidence",
                 "reason": f"it passes alone on the same rows; {where} {_names(others)} it does not pass the entry "
                           "threshold"}
        else:
            r = {"reading": "does_not_hold"}
        made = test_p is not None and r["reading"] not in ("not_tested", "not_estimable")
        out.reading[c] = r | {"p_value_alone": alone[c][0], "p_value_in_model": in_model.get(c, (None, None))[0],
                              "p_value_if_added": test_p if made and not inside and others else None,
                              "tested_with": others if made else [],
                              "n_tested": big.metrics.get("n") if made else None,
                              "p_value_alone_same_rows": same if made else None,
                              "r_squared_alone": alone[c][1], "r_squared_added": in_model.get(c, (None, None))[1]}
    return out


# --- the registered tool ----------------------------------------------------------------------------------------------

CANDIDATE_COLUMNS = ("column", "read_as", "terms", "reading", "not_separable_from", "blocked_by_vif", "p_value_alone",
                     "p_value_in_model", "p_value_if_added", "tested_with", "n_tested", "p_value_alone_same_rows",
                     "n_alone", "r_squared_alone", "r_squared_added", "reason")
STEP_COLUMNS = ("step", "column", "p_value", "columns_in_model", "n", "r_squared", "r_squared_added", "max_vif",
                "residual_bend", "residual_fan")
NOT_TESTED_COLUMNS = ("step", "column", "reason")
FINAL_METRICS = ("n", "n_predictors_after_encoding", "r_squared", "adj_r_squared", "rmse", "mae", "residual_sd",
                 "n_distinct_fitted", "n_std_residual_above_2", "n_std_residual_above_3", "residual_bend",
                 "residual_fan", "residual_n_peaks")
FINAL_TABLES = ("coefficients", "vif", "encoding", "residual_curve", "qq_quantiles", "shape_measures")
NO_FINAL = "No column passes the threshold of the selection: there is no final model."
READINGS = {"holds": "holds", "does_not_hold": "does not hold", "not_separable": "not separable from {}",
            "no_additional_evidence": "no additional evidence demonstrated with these columns",
            "not_estimable": "not estimable ({})", "not_tested": "not tested ({})"}


def _names(columns) -> str:
    return ", ".join(f"'{c}'" for c in columns)


def _figure(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3g}"


def _against(value: float | None, threshold: float) -> str:
    """A p-value compared with the entry threshold: never written so that it reads the same as the threshold."""
    return "n/a" if value is None else apart(value, threshold, 3)[0]


def _candidate_numbers(sel: Selection, c: str) -> tuple[str, str]:
    """The p-values of candidate `c`, each named with the rows it was computed on, and the threshold written with the
    digits they needed. The test alone on all its rows is never set next to a test on fewer rows as if comparable: the
    test alone on the same rows as the test with the other columns is given when the rows differ."""
    r, threshold = sel.reading[c], sel.threshold
    shown, limit = {}, _figure(threshold)
    for key in ("p_value_alone", "p_value_alone_same_rows", "p_value_if_added", "p_value_in_model"):
        if r.get(key) is not None:
            shown[key], its_limit = apart(r[key], threshold, 3)
            limit = max(limit, its_limit, key=len)
    n_alone, n_tested, names = sel.alone[c].metrics.get("n"), r.get("n_tested"), _names(r.get("tested_with") or [])
    parts = [f"p-value alone {shown.get('p_value_alone', 'n/a')}" + (f" on its {n_alone} rows" if n_alone else "")]
    if names and n_tested and n_tested != n_alone:
        parts.append(f"alone on the {n_tested} rows of the test with {names} "
                     + (shown["p_value_alone_same_rows"] if "p_value_alone_same_rows" in shown else
                        "not available, so the test alone and the test with the other columns are on different rows"))
    if r.get("p_value_if_added") is not None:
        parts.append(f"p-value when added to {names} {shown['p_value_if_added']}"
                     + (f" on {n_tested} rows" if n_tested else ""))
    if r.get("p_value_in_model") is not None:
        parts.append(f"in the model {shown['p_value_in_model']}" + (f" on {n_tested} rows" if n_tested else "")
                     + f", R² added {_figure(r['r_squared_added'])}")
    return ", ".join(parts), limit


def interpretation(sel: Selection, rows: int, groups: list[str], two_values: bool) -> list[str]:
    """The reading of the selection in fixed English sentences, from its numbers only."""
    k, out = len(sel.candidates), []
    numbers = {c: _candidate_numbers(sel, c) for c in sel.candidates}
    limit = max([_figure(sel.threshold), *(value[1] for value in numbers.values())], key=len)
    out.append(f"Selection of the columns that explain '{sel.y}' among {k} candidate columns, by forward selection: "
               "each column is tested with the partial F test of all its terms against the same model without it, on "
               f"the same rows, at the threshold {limit} (the significance level divided by the {k} "
               "candidate columns); at each step the column with the lowest p-value enters, if it is below the "
               f"threshold and every VIF of the model stays below {VIF_LIMIT} with it; the selection stops when no "
               "column can enter. The criterion comes from the application, not from the course material.")
    if sel.columns:
        out.append(f"Columns kept in the model, in their order of entry: {_names(sel.columns)}.")
    else:
        out.append("No candidate column passes the threshold: no column holds. This does not show that they have no "
                   "effect.")
    for c in sel.candidates:
        r = sel.reading[c]
        what = READINGS[r["reading"]].format(_names(r.get("from", [])) if r["reading"] == "not_separable" else
                                             r.get("reason", ""))
        if r.get("blocked_by_vif"):
            what += f" ({r['reason']})"
        if r["reading"] == "no_additional_evidence":
            what += f" ({r['reason']})"
        out.append(f"'{c}': {what} ({numbers[c][0]}).")
    if sel.limit_reached:
        left = [c for c in sel.candidates if c not in sel.columns and sel.alone[c].done]
        parts = [f"the selection stopped at {sel.limit} columns without testing {_names(left)} further"] if (
            len(sel.columns) >= sel.limit and left) else [f"no model can have more than {sel.limit} of the {k} "
                                                          "candidate columns"]
        out.append(f"Column limit: the registered multiple regression fits at most {sel.limit} columns, so "
                   + " and ".join(parts) + ".")
    if groups:
        out.append(f"Numeric columns read by groups (one term per group against the reference group): {_names(groups)}.")
    if two_values:
        out.append(f"'{sel.y}' has two values: every model is a linear regression on 0/1, so a coefficient is a "
                   "difference of share. Use logistic regression to model the odds of a binary event.")
    if sel.final is not None:
        n = sel.final.metrics["n"]
        out.append(f"The final model uses {n} of the {rows} rows ({rows - n} left out for missing or non-numeric "
                   "values in its columns); each model of the selection uses the rows complete for its own columns. "
                   + sel.final.payload["deterministic_interpretation"])
    out.append("The selection describes associations conditional on the models: it does not demonstrate causality, a "
               "column left out may still have an effect (these data do not show that it has none), and columns that "
               "matter only together can stay out.")
    return out


def multiple_regression_selection_tool(data: pd.DataFrame, arguments: dict[str, Any]) -> AgentToolResult:
    """
    Choose, among candidate columns, those that explain a numeric response together (multiple regression).

    Use this tool when the user names a numeric response `y_col` and a list `x_cols` of candidate
    columns (numeric or categorical) and asks which of them matter, or to choose the columns of the
    model; optional inputs are `group_cols` (numeric candidates to read by groups) and `alpha`.
    Every model is the registered multiple linear regression with all its gates. Forward selection
    (criterion of the application): at each step the column with the lowest p-value of the partial
    F test of all its terms enters, if it is below alpha divided by the number of candidates and
    every VIF of the model stays below 5 with it; it stops when no column can enter. A column
    significant but kept out by the VIF is not separable from the columns it overlaps with. The
    gates refuse it, with the reasons, when no model can be estimated.

    It returns the selected columns in their order of entry, the reading of every candidate (holds,
    no additional evidence beyond the other columns, does not hold, not separable only when kept out
    by the VIF, not estimable, not tested) with its p-values (alone, in the final model, or of adding
    it to the columns named) and the R² it adds, the steps of the selection with the highest VIF after each
    entry, the columns not tested at a step with the reason, the rows used and left out, whether
    the limit of columns of the regression stopped the method, the coefficients, VIF, encoding and
    residual reading of the final model. A response with two values is fitted as a linear regression
    on 0/1 and the result says so. Associations only, never causality.
    """
    y, names = arguments["y_col"], list(arguments["x_cols"])
    groups = [c for c in arguments.get("group_cols") or [] if c in names]
    alpha = arguments.get("alpha", ALPHA)
    work, read_as_groups = as_groups(data, groups)
    sel = select(work, y, names, alpha)
    if sel.refused:  # the parameter checks refuse it before; never a result
        raise ValueError(sel.refused)
    two_values = bool(data[y].dropna().nunique() == 2)
    final, rows = sel.final, len(data)
    terms = {c: sel.alone[c].metrics.get("n_predictors_after_encoding") for c in names}
    candidates = [{"column": c, "read_as": "groups" if (c in read_as_groups or not pd.api.types.is_numeric_dtype(
        data[c]) or pd.api.types.is_bool_dtype(data[c])) else "numeric", "terms": terms[c],
                   "reading": sel.reading[c]["reading"], "not_separable_from": sel.reading[c].get("from", []),
                   "blocked_by_vif": bool(sel.reading[c].get("blocked_by_vif")),
                   "p_value_alone": sel.reading[c]["p_value_alone"],
                   "p_value_in_model": sel.reading[c]["p_value_in_model"],
                   "p_value_if_added": sel.reading[c]["p_value_if_added"],
                   "tested_with": sel.reading[c]["tested_with"], "n_tested": sel.reading[c]["n_tested"],
                   "p_value_alone_same_rows": sel.reading[c]["p_value_alone_same_rows"],
                   "n_alone": sel.alone[c].metrics.get("n"), "r_squared_alone": sel.reading[c]["r_squared_alone"],
                   "r_squared_added": sel.reading[c]["r_squared_added"], "reason": sel.reading[c].get("reason")}
                  for c in names]
    steps = [{"step": s["step"], "column": s["column"], "p_value": s["p_value"], "columns_in_model": s["columns"],
              "n": s["n"], "r_squared": s["r_squared"], "r_squared_added": s["r_squared_added"],
              "max_vif": s["max_vif"], "residual_bend": s["residual_bend"], "residual_fan": s["residual_fan"]}
             for s in sel.steps]
    null_reasons = {}
    final_metrics = {}
    for key in FINAL_METRICS:
        value = final.metrics.get(key) if final is not None else None
        final_metrics[key] = value
        if value is None:
            null_reasons[key] = (final.payload.get("null_reasons") or {}).get(key, NO_FINAL) if final else NO_FINAL
    metrics = {"y_col": y, "x_cols": names, "group_cols": read_as_groups, "alpha": alpha, "method": sel.method,
               "test": "partial F", "threshold": sel.threshold, "vif_limit": VIF_LIMIT, "n_candidates": len(names),
               "selected_columns": list(sel.columns), "n_selected": len(sel.columns),
               "column_limit": sel.limit, "column_limit_reached": sel.limit_reached, "rows_in_table": rows,
               "rows_left_out": rows - final.metrics["n"] if final is not None else None,
               "y_two_values": two_values, **final_metrics}
    if metrics["rows_left_out"] is None:
        null_reasons["rows_left_out"] = NO_FINAL
    warnings = list(final.payload.get("warnings") or []) if final is not None else []
    if two_values:
        warnings.append(f"'{y}' has two values: linear regression on 0/1, not a logistic regression.")
    if sel.limit_reached:
        warnings.append(f"The limit of {sel.limit} columns of the multiple regression stopped part of the selection.")
    tables = {"candidates": candidates, "steps": steps, "not_tested": sel.not_tested,
              **{name: final.table(name) if final is not None else [] for name in FINAL_TABLES}}
    native = final.native.artifacts if final is not None else {}
    return AgentToolResult(
        capability_id="multiple_regression_selection",
        key_metrics=json_safe(metrics),
        tables_as_records=json_safe(tables),
        warnings=warnings,
        null_reasons=null_reasons,
        deterministic_interpretation=" ".join(interpretation(sel, rows, read_as_groups, two_values)),
        artifacts={**native, "y_col": y, "x_cols": names, "selected_columns": list(sel.columns)},
    )


def refusal(data: pd.DataFrame, y: str, names: list[str], groups: list[str], alpha: float = ALPHA) -> str | None:
    """Why no model of the selection can be estimated (the check of the tool), or None. Only the models of one column
    are fitted, and the full model when every one of them is refused."""
    work, _ = as_groups(data, groups)
    alone = {c: gated_fit(work, y, [c], alpha) for c in names}
    if any(f.done for f in alone.values()):
        return None
    full = gated_fit(work, y, names, alpha)
    return None if full.done else refused_text(names, alone, full)


def run_for_page(data: pd.DataFrame, arguments: dict[str, Any]) -> tuple[AgentToolResult | None, str | None]:
    """Page 07: the tool through its own gates (dataset contract, parameters and checks, result contract), as the chat
    runs it; the result, or the reasons of the refusal."""
    from src.agent.capability_registry import get_capability
    from src.agent.validation import check_dataset_contract, resolve_parameters, validate_tool_result

    capability = get_capability("multiple_regression_selection")
    contract = check_dataset_contract(capability, data)
    if contract.errors:
        return None, _messages(contract.errors)
    resolution = resolve_parameters(capability, arguments, data)
    if not resolution.valid:
        return None, _messages(resolution.issues)
    result = capability.executor(data, resolution.approved)
    validate_tool_result(capability, result)
    return result, None
