"""Numeric analysis parameters must come from the user, not from the model.

A numeric parameter (target, limits, counts, proportions, alpha…) proposed by the model for execution is accepted
only when it equals the declared default or appears in the user's messages, in the facts the user declared, in a
plan already shown to the user, or in a current validated result. Anything else was computed or invented by the
model and execution stops with a question.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

from src.agent.capability_registry import get_capability
from src.agent.manual_results import written_numbers
from src.agent.presentation import ARGUMENT_LABELS, PARAMETER_LABELS, format_number
from src.agent.schemas import Issue, IssueCode


NUMERIC_KINDS = frozenset({"number", "probability", "integer"})
NUMBER = re.compile(r"[-+−]?\d+(?:[.,]\d+)*")


def _candidates(token: str) -> set[float]:
    token = token.replace("−", "-")
    if "," in token and "." in token:  # 1.234,5 -> thousands dots, decimal comma
        token = token.replace(".", "").replace(",", ".")
        return {float(token)} if token.count(".") <= 1 else set()
    separator = "," if "," in token else "." if "." in token else ""
    if not separator:
        return {float(token)}
    parts = token.split(separator)
    values = set()
    if len(parts) == 2:
        values.add(float(parts[0] + "." + parts[1]))
    if all(len(part) == 3 for part in parts[1:]):  # 1.000 or 12,500 may be a thousands separator
        values.add(float("".join(parts)))
    return values


def numbers_in_text(text: str) -> set[float]:
    """Every possible value of the numbers written in a text. To the readings with Italian or English separators are
    added those of `manual_results.written_numbers` (thousands grouped by spaces or apostrophes, the Indian grouping,
    Arabic separators, exponents; user decision 2.14 of 2026-10-27): never a reading less than before."""
    values: set[float] = set()
    for token in NUMBER.findall(text or ""):
        values |= _candidates(token)
    text = text or ""
    for match, _, readings in written_numbers(text):
        sign = -1.0 if match.start() and text[match.start() - 1] in "-−" else 1.0
        values |= {sign * value for value, _ in readings}
    return values


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        try:
            number = float(value.strip().replace(",", "."))
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _same(value: float, candidate: float) -> bool:
    return abs(value - candidate) <= 1e-9 * max(1.0, abs(candidate))


def _rounded_from(value: float, candidate: float) -> bool:
    """A value written with at least two decimals that is the rounding of a validated result."""
    text = repr(value)
    decimals = len(text.split(".")[1]) if "." in text and "e" not in text else 0
    return decimals >= 2 and round(candidate, decimals) == value


def _matches(value: float, kind: str, stated: set[float], results: set[float]) -> bool:
    forms = {value}
    if kind == "probability":
        forms |= {value * 100, (1 - value) * 100}  # 5% or a 95% confidence level
    return (any(_same(form, item) for form in forms for item in stated)
            or any(_same(value, item) or _rounded_from(value, item) for item in results))


def collect_values(items: Iterable[Any]) -> set[float]:
    """Numbers found in nested results or arguments (dicts, lists, scalars)."""
    values: set[float] = set()
    stack = list(items)
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif (number := _numeric(item)) is not None and not isinstance(item, str):
            values.add(number)
    return values


def unanchored_parameters(plan, arguments: dict[str, dict], *, user_texts: Iterable[str],
                          shown: Iterable[Any] = (), results: Iterable[Any] = (),
                          confirmed: dict[str, dict[str, float]] | None = None) -> list[Issue]:
    """Issues for numeric parameters whose value the user never gave (one question per parameter)."""
    stated = set().union(*(numbers_in_text(text) for text in user_texts)) | collect_values(shown)
    validated = collect_values(results)
    issues = []
    for step in plan.steps:
        cap = get_capability(step.capability_id)
        for spec in cap.parameters:
            if spec.kind not in NUMERIC_KINDS or spec.name not in arguments.get(step.step_id, {}):
                continue
            value = _numeric(arguments[step.step_id][spec.name])
            if value is None or (spec.default is not None and _same(value, float(spec.default))):
                continue
            declared = (confirmed or {}).get(step.step_id, {}).get(spec.name)
            if declared is not None and _same(value, declared):
                continue
            if _matches(value, spec.kind, stated, validated):
                continue
            label = ARGUMENT_LABELS.get(spec.name) or PARAMETER_LABELS.get(spec.name) or spec.name
            issues.append(Issue(
                code=IssueCode.INFORMATION_NEEDED, field=spec.name, step_id=step.step_id,
                message=(f"The value {format_number(value)} for “{label}” ({cap.name}) does not appear in your messages "
                         "or in the validated results: parameter values must come from you. "
                         f"Which value do you want to use for “{label}”?")))
    return issues
