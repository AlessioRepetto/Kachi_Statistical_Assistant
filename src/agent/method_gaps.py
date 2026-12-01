"""Common methods named by users that the registry does not execute.

Python recognises them in the user's own message and tells the model before it answers, so a missing
method is declared unavailable instead of being treated as executable. The list never authorises or
substitutes anything; a test keeps it disjoint from the registry.

A non-decisive aid (LANGUAGE_INDEPENDENCE_PLAN.md, decision of 2026-10-26): proper names are recognised in any
language, the methods named in words only in Italian and English. In other languages the model relies on its
instructions, the reference index and the `not_registered` answer of `consult_reference` (live-measured: 12 of 12).
"""
from __future__ import annotations

import re


UNAVAILABLE_METHODS = (
    ("Levene test", r"\blevene\b",
     "The two-sample t-test reports a Levene check between the two groups only as a diagnostic."),
    ("Bartlett test", r"\bbartlett\b", ""),
    ("Kruskal-Wallis test", r"\bkruskal", ""),
    ("Friedman test", r"\bfriedman\b", ""),
    ("Box-Cox transformation", r"\bbox[- ]?cox\b", ""),
    ("CUSUM chart", r"\bcusum\b", ""),
    ("EWMA chart", r"\bewma\b", ""),
    ("survival analysis", r"\bsurvival\b|\bsopravvivenz|\bkaplan", ""),
    ("Weibull analysis", r"\bweibull\b", ""),
    ("logistic regression", r"regression\w*\s+logistic|logistic\s+regression|\blogit\b", ""),
    ("χ² test", r"\bchi[- ]?(?:quadr|squar)|χ\s?(?:2|²)", ""),
    ("Gage R&R / MSA study", r"\bgage\b|\br\s?&\s?r\b|\bmsa\b", ""),
    ("F-test on variances", r"\bf[- ]test\b|\btest\s+f\b", ""),
    ("Xbar-S chart", r"\bx\s?-?bar[- ]?s\b", ""),
    ("u chart", r"\bcarta\s+u\b|\bu[- ]chart\b", ""),
    ("np chart", r"\bcarta\s+np\b|\bnp[- ]chart\b", ""),
    ("sample size calculation",
     r"numerosit\w*\s+campionari|calcol\w*\s+(?:la\s+|della\s+)?(?:numerosit|dimensione del campione)|"
     r"sample[- ]size\s+(?:calculation|determination|planning)|how\s+(?:many\s+samples|large\s+a\s+sample)", ""),
    ("Multi-Vari chart", r"\bmulti[- ]?vari\b",
     "Grouped summaries, box plots by group and the two-way ANOVA show part of the same variation, but not as a "
     "Multi-Vari chart."),
    ("Rolled Throughput Yield", r"\brty\b|rolled throughput", ""),
    ("fractional factorial design", r"fattorial\w*\s+frazionat|fractional factorial",
     "Only two-level full factorial designs are available."),
    ("response surface methodology", r"superficie di risposta|response surface", ""),
    # A count or share of values beyond a threshold («quanti … sono sotto 50»). A share compared with a reference
    # («la quota di difettosi è superiore a 0,05», «greater than 5%») is a proportion test and is not matched.
    ("count or share of values above or below a threshold",
     r"\b(?:quant[ie]|numero di|percentuale di|quota di|frazione di|how many|number of|share of|percentage of|"
     r"proportion of|fraction of)\b(?:(?!\b(?:è|sia|is|was)\b)[^.?!]){0,60}?\b(?:sotto|sopra|inferior[ie]|"
     r"superior[ie]|minor[ie]|maggior[ie]|oltre|meno di|più di|below|above|under|over|less than|greater than|"
     r"more than|exceed\w*)\b[^.?!\d]{0,15}(?!0[.,]\d)\d+(?:[.,]\d+)?(?![\d.,]*\s*%)",
     "No tool counts the values beyond a threshold. The dataset profile reports minimum, maximum and percentiles "
     "(5, 25, 50, 75, 95), useful only for an approximate indication."),
)


def unavailable_methods(prompt: str) -> list[dict[str, str]]:
    """Methods named in the user's message that this application cannot execute (empty when none)."""
    found = []
    for name, pattern, note in UNAVAILABLE_METHODS:
        if re.search(pattern, prompt, re.IGNORECASE):
            found.append({"method": name, **({"note": note} if note else {})})
    return found
