"""Results saved in the report by the manual pages, offered to the conversational model (plan phase 6b).

An entry is «verified» when it comes from a manual page (`source == "manual_page"`), carries the fingerprint of the
current dataset, maps to a registered capability through the explicit table below and its page metadata pass the
parameter contract of that capability. Verified entries are shown to the model with their provenance; they are not
re-executed or revalidated, never become validated evidence and never make a hypothesis supported or not supported.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping

import pandas as pd

from src.agent.capability_registry import get_capability
from src.agent.validation import dataset_fingerprint, resolve_parameters
from src.agent.word_edges import named, part_of_word


MANUAL_SOURCE = "manual_page"
PROVENANCE = "manual page, verified"
MAX_INTERPRETATION = 1500


def page_provenance(state: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata keys a manual page adds to a report entry: the revision of the session dataset and the source."""
    return {"dataset_fingerprint": dataset_fingerprint(state.get("data"), state.get("file_name") or "dataset"),
            "source": MANUAL_SOURCE}


def _regression(meta: dict) -> tuple[str, dict] | None:
    x_cols = meta.get("x_cols")
    if not isinstance(x_cols, list) or len(x_cols) != 1:
        return None
    return "simple_linear_regression", {"y_col": meta.get("y_col"), "x_col": x_cols[0], "alpha": meta.get("alpha")}


def _imr(meta: dict) -> tuple[str, dict] | None:
    # Row order is never assumed: the page records no confirmation of it.
    if not meta.get("order_col"):
        return None
    return "imr_chart", {"value_col": meta.get("value_col"), "order_mode": "column", "order_col": meta["order_col"]}


def _p_chart(meta: dict) -> tuple[str, dict] | None:
    if not meta.get("sample_size_col") or not meta.get("order_col"):
        return None
    return "p_chart", {"input_mode": "counts", "defective_col": meta.get("defective_col"),
                       "sample_size_col": meta["sample_size_col"], "order_mode": "column",
                       "order_col": meta["order_col"]}


# (module, title) of a manual report entry -> capability and arguments from its metadata, or None.
# Not mapped, so never verifiable: Graphical Analysis, earlier Hypothesis Tests and ANOVA (no columns in the metadata),
# Xbar-R and C charts (the page records no confirmation of rational subgroups or constant opportunity),
# Cause & Effect Matrix and FMEA (tables outside the structured-input store), DOE (no response or factors).
MANUAL_MAP: dict[tuple[str, str], Callable[[dict], tuple[str, dict] | None]] = {
    ("Data Overview", "Data Overview"): lambda meta: ("data_quality_profile", {}),
    ("Regression", "Correlation analysis"): lambda meta: (
        "correlation_matrix", {"columns": meta.get("columns"), "method": meta.get("method")}),
    ("Regression", "Simple linear regression"): _regression,
    ("Regression", "Multiple linear regression"): lambda meta: (
        "multiple_linear_regression", {"y_col": meta.get("y_col"), "x_cols": meta.get("x_cols"),
                                       "alpha": meta.get("alpha")}),
    ("Regression", "Multiple linear regression with selection of the columns"): lambda meta: (
        "multiple_regression_selection", {"y_col": meta.get("y_col"), "x_cols": meta.get("x_cols"),
                                          "group_cols": meta.get("group_cols"), "alpha": meta.get("alpha")}),
    ("Hypothesis Tests", "Chi-square test of independence"): lambda meta: (
        "chi_square_test_dataset", {name: meta.get(name) for name in ("row_col", "col_col", "alpha")}),
    ("Regression", "Logistic regression"): lambda meta: (
        "logistic_regression", {name: meta.get(name) for name in ("y_col", "success_value", "x_cols", "alpha")}),
    ("Regression", "Logistic regression with selection of the columns"): lambda meta: (
        "logistic_regression_selection", {name: meta.get(name) for name in
                                          ("y_col", "success_value", "x_cols", "group_cols", "alpha")}),
    ("Quality Tools", "Pareto analysis"): lambda meta: (
        "pareto_analysis", {"category_col": meta.get("category_col"), "count_col": meta.get("count_col")}),
    ("Control Charts", "I-MR chart"): _imr,
    ("Control Charts", "P chart"): _p_chart,
    ("Capability", "Capability analysis"): lambda meta: (
        "normal_capability", {"value_col": meta.get("value_col"), "lsl": meta.get("lsl"), "usl": meta.get("usl"),
                              "target": meta.get("target")}),
}
TITLE_PREFIX = {("Normality", "Normality check — "): lambda meta: (
    "normality_shapiro", {"column": meta.get("column"), "alpha": meta.get("alpha")})}


def _mapper(module: Any, title: Any) -> Callable[[dict], tuple[str, dict] | None] | None:
    if not isinstance(module, str) or not isinstance(title, str):
        return None
    if (module, title) in MANUAL_MAP:
        return MANUAL_MAP[(module, title)]
    return next((mapper for (page, prefix), mapper in TITLE_PREFIX.items()
                 if module == page and title.startswith(prefix)), None)


def _short(text: Any) -> str:
    text = text.strip() if isinstance(text, str) else ""
    if len(text) <= MAX_INTERPRETATION:
        return text
    return text[:MAX_INTERPRETATION - 1].rsplit(" ", 1)[0] + "…"


OTHER_REVISION = "saved on another version of the data"
NOT_VERIFIABLE = "page settings not verifiable with the corresponding analysis of the assistant"
MAX_UNUSABLE = 5
MIN_LABEL = 3
MAX_LEVELS = 200


def _labels(text: Any, arguments: dict[str, Any], data) -> list[str]:
    """Category levels of the entry's non-numeric columns that its interpretation names (for example Pareto
    priorities): distinctive values of the entry, never sent to the model."""
    text = text if isinstance(text, str) else ""
    labels = []
    for value in arguments.values():
        for column in value if isinstance(value, list) else [value]:
            if not isinstance(column, str) or column not in data.columns or pd.api.types.is_numeric_dtype(data[column]):
                continue
            levels = data[column].dropna().astype(str).unique()
            if len(levels) <= MAX_LEVELS:
                labels += [level for level in levels if len(level) >= MIN_LABEL and level in text]
    return list(dict.fromkeys(labels))


def scan_report(report_items: list[dict] | None, current_fingerprint: str | None, data) -> tuple[list[dict], list[dict]]:
    """Manual-page entries of the report, oldest first: (verified results, entries that cannot be used).

    A verified item has `key` (stable identity), `title`, `capability_id`, `arguments` (only those recorded by the
    page), `interpretation` (at most 1500 characters), `provenance` and `labels` (local only). An unusable entry has
    only `title` and `reason` (another dataset revision, or settings that do not pass the contract), at most five.
    Entries without the manual-page source (assistant results, entries saved before phase 6b) are not listed.
    """
    if current_fingerprint is None or data is None:
        return [], []
    found, unusable = [], []
    for index, item in enumerate(report_items or []):
        meta = item.get("metadata") if isinstance(item, dict) else None
        if not isinstance(meta, dict) or meta.get("source") != MANUAL_SOURCE:
            continue
        title = str(item.get("title") or "Untitled")[:120]
        if meta.get("dataset_fingerprint") != current_fingerprint:
            unusable.append({"title": title, "reason": OTHER_REVISION})
            continue
        mapper = _mapper(item.get("module"), item.get("title"))
        mapped = mapper(meta) if mapper else None
        capability = get_capability(mapped[0]) if mapped else None
        arguments = {name: value for name, value in mapped[1].items() if value is not None} if mapped else {}
        if capability is None or not resolve_parameters(capability, arguments, data).valid:
            unusable.append({"title": title, "reason": NOT_VERIFIABLE})
            continue
        key = json.dumps([item.get("timestamp"), item.get("module"), item.get("title"), current_fingerprint],
                         ensure_ascii=False, default=str)
        found.append((str(item.get("timestamp") or ""), index, {
            "key": key, "title": title, "capability_id": capability.id,
            "arguments": json.loads(json.dumps(arguments, default=str)),
            "interpretation": _short(item.get("interpretation")), "provenance": PROVENANCE,
            "labels": _labels(item.get("interpretation"), arguments, data)}))
    unique = {}
    for _, _, entry in sorted(found, key=lambda value: value[:2]):
        unique.setdefault(entry["key"], entry)
    return list(unique.values()), unusable[-MAX_UNUSABLE:]


def manual_results(report_items: list[dict] | None, current_fingerprint: str | None, data) -> list[dict]:
    """Verified manual-page results of the current dataset, oldest first (see `scan_report`)."""
    return scan_report(report_items, current_fingerprint, data)[0]


# ---------------------------------------------------------------- provenance label of the answer

SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
# Ways of writing a number in any language (user decision 2.14 of LANGUAGE_INDEPENDENCE_PLAN.md, 2026-10-27): thousands
# grouped by a space, a no-break or narrow space, an apostrophe or the Arabic thousands separator («1 234,5», «1'234.5»,
# «١٬٢٣٤»), the Arabic decimal separator «٫», the decimal comma of formulas «3{,}98», and the exponent written as e-19,
# × 10⁻¹⁹, × 10^-19, \times 10^{-19} or 10⁻19. Numbers attached to the words of a script without capital letters
# («均值为87.3») are read too (`word_edges`); a number inside a word of Latin, Greek or Cyrillic letters («x2», «H0») is not.
GROUP = "[ \u00a0\u202f\u2009'\u2019\u066c]"
DECIMAL = "(?:[.,\u066b]|\\{,\\})"
NUMBER = re.compile(r"(?<![\d.,\u066b\u066c])(\d{1,3}(?:" + GROUP + r"\d{3})+(?:" + DECIMAL + r"\d+)?(?![\d])"
                    r"|\d+(?:" + DECIMAL + r"\d+)*)"
                    r"(?:\s*(?:[eE]([+\-−]?\d+)|(?:[×x·*]|\\times|\\cdot)\s*10\s*(?:\^\s*\{?\s*\(?\s*([+\-−]?\d+)\s*\)?\s*\}?"
                    r"|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[⁻⁺]\d+))))?")


def plain_number(written: str) -> str:
    """The digits of a written number with its separators reduced to «.» and «,» (thousand groups removed)."""
    return re.sub(GROUP, "", written).replace("{,}", ",").replace("\u066b", ".")


def _readings(mantissa: str, exponent: str | None) -> list[tuple[float, float]]:
    """Possible values of a written number with the unit of its last shown digit (Italian or English separators)."""
    scale = 10.0 ** int(exponent.replace("−", "-")) if exponent else 1.0
    commas, points = mantissa.count(","), mantissa.count(".")
    if commas and points:
        decimal = "," if mantissa.rfind(",") > mantissa.rfind(".") else "."
        options = [(mantissa.replace("." if decimal == "," else ",", ""), decimal)]
    elif commas == 1:
        options = [(mantissa, ",")] + ([(mantissa.replace(",", ""), None)]
                                       if re.fullmatch(r"[1-9]\d{0,2},\d{3}", mantissa) else [])
    elif points == 1:
        options = [(mantissa, ".")] + ([(mantissa.replace(".", ""), None)]
                                       if re.fullmatch(r"\d{1,3}\.\d{3}", mantissa) else [])
    else:
        options = [(mantissa.replace(",", "").replace(".", ""), None)]
    readings = []
    for digits, decimal in options:
        whole, _, fraction = digits.partition(decimal) if decimal else (digits, "", "")
        value = float(f"{whole}.{fraction}" if fraction else whole)
        readings.append((value * scale, 10.0 ** -len(fraction) * scale))
    return readings


def written_numbers(text: str):
    """Each number written in a text (also 1,28 × 10⁻⁴³ and 1.28e-43): its match, whether it has an exponent, and
    its possible readings with the unit of the last shown digit."""
    text = text or ""
    for match in NUMBER.finditer(text):
        if match.start() and part_of_word(text[match.start() - 1]):
            continue
        mantissa, exp_e, exp_caret, exp_sup = match.groups()
        exponent = exp_e or exp_caret or (exp_sup.translate(SUPERSCRIPTS) if exp_sup else None)
        yield match, exponent is not None, _readings(plain_number(mantissa), exponent)


def numbers(text: str) -> list[tuple[float, float]]:
    """Numbers written in a text with the unit of their last shown digit; whole numbers up to 10 are left out
    (counts, list items)."""
    return [(value, unit) for _, scientific, readings in written_numbers(text) for value, unit in readings
            if not (not scientific and unit == 1.0 and abs(value) <= 10)]


def _same(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Equal at the digits shown by the less precise of the two."""
    return abs(first[0] - second[0]) <= max(first[1], second[1]) / 2 * (1 + 1e-9)


def cited_manual_results(text: str, items: list[dict], recomputed: list[tuple[str, dict]] = ()) -> list[dict]:
    """Verified manual-page results whose own values (numbers of the interpretation other than the page settings, or
    category levels it names) appear in the answer. Items the assistant recomputed (`recomputed`: capability and
    arguments of current validated results) are skipped: their values are validated evidence."""
    written, lowered = numbers(text), (text or "").casefold()
    cited = []
    for item in items:
        if any(capability == item["capability_id"] and all(arguments.get(name) == value
                                                           for name, value in item["arguments"].items())
               for capability, arguments in recomputed):
            continue
        settings = {float(value) for value in item["arguments"].values()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)}
        own = [number for number in numbers(item["interpretation"]) if number[0] not in settings]
        if (any(_same(first, second) for first in own for second in written)
                or any(named(lowered, label.casefold()) for label in item["labels"])):
            cited.append(item)
    return cited


def provenance_note(items: list[dict]) -> str:
    """Deterministic label appended to an answer that uses verified manual-page results."""
    titles = ", ".join(f"“{item['title']}”" for item in items)
    if len(items) == 1:
        return (f"Source: {titles}, result saved in the report by a manual page and not recalculated "
                "by the assistant; for a validated conclusion ask me to run the analysis.")
    return (f"Source: {titles}, results saved in the report by the manual pages and not recalculated by the assistant; "
            "for a validated conclusion ask me to run the analyses.")
