"""How to write two numbers that are compared, such as a p-value and its threshold or a mean and a limit.

The rule (PIANO_MIGLIORAMENTO_VALUTAZIONE_STATISTICA_A_B_D_G.md, block 1, check of 15 December 2026): each number is
written with the usual significant digits; when two different values would then read the same, both get as many more
digits as it takes for them to differ. Rounding both values to the same number of significant digits never reverses
their order, so once they read differently the printed numbers agree with the comparison and with the decision taken
on the unrounded values. Equal values stay equal. Thresholds and decisions are never changed here.
"""
from __future__ import annotations

import math

MAX_DIGITS = 17  # enough to tell apart any two different double-precision numbers


def digits_apart(value: float, limit: float, digits: int = 6) -> int:
    """The significant digits `apart` uses for `value` and `limit`: `digits`, or more when they differ and would read
    the same."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (value, limit)) or value == limit:
        return digits
    for count in range(digits, MAX_DIGITS + 1):
        if f"{value:.{count}g}" != f"{limit:.{count}g}":
            return count
    return MAX_DIGITS


def apart(value: float, limit: float, digits: int = 6) -> tuple[str, str]:
    """`value` and `limit` written with `digits` significant digits, or with more when they differ and would read the
    same."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (value, limit)):
        return f"{value:.{digits}g}", f"{limit:.{digits}g}"
    count = digits_apart(value, limit, digits)
    return f"{value:.{count}g}", f"{limit:.{count}g}"


def against(value: float, limit, digits: int = 3) -> str:
    """`value` alone, written so that it never reads the same as the `limit` it was compared with (for a p-value whose
    threshold is stated elsewhere, for example alpha). Without a usable limit, `value` with `digits` digits."""
    if not isinstance(limit, (int, float)) or isinstance(limit, bool):
        return f"{value:.{digits}g}"
    return apart(value, limit, digits)[0]
