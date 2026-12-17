"""The direction of a one-sided test is confirmed by the user, not chosen by the model alone.

A one-sided alternative ("greater"/"less") inverts the conclusion when the model maps the user's words onto the wrong
group or the wrong difference. Before execution Python states the direction in plain words with the user's own
groups, columns and counts and asks for confirmation, unless the identical call was already shown to the user or,
for tests against a fixed value, the user's current message states the same direction unambiguously.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from src.agent.capability_registry import get_capability
from src.agent.presentation import format_number
from src.agent.schemas import Issue, IssueCode


ONE_SIDED = frozenset({"greater", "less"})
# Arguments that do not change what the direction means.
NEUTRAL_ARGUMENTS = frozenset({"alpha", "equal_var", "rows_are_pairs", "_execute"})
# Tests against a fixed value: "greater" always means "above the value", so a symbol in the user's message confirms it.
AGAINST_VALUE = frozenset({"one_sample_ttest", "one_proportion_test_counts", "one_proportion_test_dataset"})
# Only symbols, the same in every language: a direction written in words is confirmed with the buttons.
GREATER_SYMBOLS = re.compile(r">|≥")
LESS_SYMBOLS = re.compile(r"<|≤")


def _value(value: Any) -> str:
    return format_number(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def direction_statement(capability_id: str, arguments: dict[str, Any]) -> str | None:
    """Plain English statement of what a one-sided alternative verifies, or None for a two-sided test."""
    alternative = arguments.get("alternative")
    if alternative not in ONE_SIDED:
        return None
    a = {key: _value(value) for key, value in arguments.items()}
    word, plural = ("greater", "greater") if alternative == "greater" else ("less", "less")
    statements = {
        "one_sample_ttest": lambda: f"the mean of “{a.get('column')}” is {word} than {a.get('target')}",
        "two_sample_ttest": lambda: (f"the mean of “{a.get('value_col')}” in group “{a.get('group_a')}” is {word} "
                                     f"than that in group “{a.get('group_b')}”"),
        "mann_whitney_test": lambda: (f"the values of “{a.get('value_col')}” in group “{a.get('group_a')}” tend to "
                                      f"be {plural} than those in group “{a.get('group_b')}”"),
        "paired_ttest": lambda: (f"on average “{a.get('after_col')}” (after) is {word} than “{a.get('before_col')}” "
                                 "(before)"),
        "wilcoxon_test": lambda: (f"the values of “{a.get('after_col')}” (after) tend to be {plural} than those of "
                                  f"“{a.get('before_col')}” (before)"),
        "one_proportion_test_counts": lambda: (f"the observed proportion ({a.get('successes')} out of {a.get('nobs')}) "
                                               f"is {word} than {a.get('target_prop')}"),
        "two_proportion_test_counts": lambda: (f"the proportion of the first group ({a.get('successes_a')} out of "
                                               f"{a.get('nobs_a')}) is {word} than that of the second group "
                                               f"({a.get('successes_b')} out of {a.get('nobs_b')})"),
        "one_proportion_test_dataset": lambda: (f"the proportion of “{a.get('success_value')}” in "
                                                f"“{a.get('outcome_col')}” is {word} than {a.get('target_prop')}"),
        "two_proportion_test_dataset": lambda: (f"the proportion of “{a.get('success_value')}” in "
                                                f"“{a.get('outcome_col')}” in group “{a.get('group_a')}” is {word} "
                                                f"than that in group “{a.get('group_b')}”"),
    }
    statement = statements.get(capability_id)
    return statement() if statement else None


TWO_GROUPS = frozenset({"two_sample_ttest", "mann_whitney_test", "two_proportion_test_counts",
                        "two_proportion_test_dataset"})
PAIRED = frozenset({"paired_ttest", "wilcoxon_test"})


def alternative_description(capability_id: str) -> str | None:
    """What two-sided, greater and less verify for one capability, written with its parameter names (for the tool
    schema seen by the model)."""
    capability = get_capability(capability_id)
    names = {spec.name: spec.name for spec in capability.parameters} if capability else {}
    greater = direction_statement(capability_id, {**names, "alternative": "greater"})
    less = direction_statement(capability_id, {**names, "alternative": "less"})
    if greater is None:
        return None
    hint = ("If the second group has lower values than the first (for example first = before, second = after and a "
            "decrease) use greater; if higher use less." if capability_id in TWO_GROUPS else
            "A decrease from before to after is less, an increase is greater." if capability_id in PAIRED else "")
    return (f"Direction of the alternative hypothesis. two-sided: difference in any direction. greater: checks that "
            f"{greater}. less: checks that {less}. {hint}").strip()


def _direction_key(name: Any, arguments: Any) -> tuple | None:
    if not isinstance(arguments, dict):
        return None
    return (name, tuple(sorted((key, repr(value)) for key, value in arguments.items() if key not in NEUTRAL_ARGUMENTS)))


def _stated_by_user(capability_id: str, alternative: str, prompt: str) -> bool:
    if capability_id not in AGAINST_VALUE:
        return False
    greater, less = bool(GREATER_SYMBOLS.search(prompt)), bool(LESS_SYMBOLS.search(prompt))
    return (greater and not less) if alternative == "greater" else (less and not greater)


def unconfirmed_directions(plan, arguments: dict[str, dict], *, prompt: str,
                           shown: Iterable[dict] = (), conducted: bool = False) -> list[Issue]:
    """One question per one-sided step whose direction the user has neither seen nor stated. `conducted`: the
    Statistical Assessment conducted for the person, which has no buttons and no way to confirm a direction (plan A, B,
    D, G, block 2, §2.2): the refusal says that the test must be two-sided, and offers no choice."""
    seen = {_direction_key(item.get("name"), item.get("args")) for item in shown if isinstance(item, dict)}
    issues = []
    for step in plan.steps:
        values = arguments.get(step.step_id, {})
        statement = direction_statement(step.capability_id, values)
        if statement is None:
            continue
        if (_direction_key(step.capability_id, values) in seen
                or _stated_by_user(step.capability_id, values["alternative"], prompt)):
            continue
        issues.append(Issue(
            code=IssueCode.INFORMATION_NEEDED, field="alternative", step_id=step.step_id,
            message=(f"The test is one-sided ({get_capability(step.capability_id).name}): it would check that "
                     f"{statement}. In this assessment nobody can confirm a direction, so a one-sided test is not "
                     "run: ask for the two-sided test (alternative 'two-sided')." if conducted else
                     f"The test is one-sided ({get_capability(step.capability_id).name}): I would check that {statement}. "
                     "Is this the direction you want to check? Choose with the buttons below: this direction, a "
                     "two-sided test, or cancel; you can also write the opposite direction.")))
    return issues
