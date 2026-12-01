"""Where a number or a name ends, in any script (user decisions 2.14 and 2.28 of LANGUAGE_INDEPENDENCE_PLAN.md,
2026-10-27).

A character next to a number or a name keeps it inside a word only when it is a letter of an alphabet with capitals and
small letters (Latin, Greek, Cyrillic, Armenian…), a digit or the underscore. Scripts without such letters, which
often write numbers and names attached to the words (Chinese, Japanese…), leave them separate: «均值为87.3», «画age的直方图».
A property of the characters, the same for every language; in texts written in Latin letters nothing changes.
"""
from __future__ import annotations

import re


def part_of_word(char: str) -> bool:
    """A character that joins the number or name next to it into one word."""
    return bool(char) and (char == "_" or char.isdigit() or (char.isalpha() and (char.isupper() or char.islower())))


def named(text: str, name: str) -> bool:
    """`name` appears in `text` (both already in the same case) as a whole name: the characters next to it, where they
    and the name's own edge would make one word, are not letters with case, digits or the underscore."""
    if not name:
        return False
    for match in re.finditer(re.escape(name), text):
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if part_of_word(before) and part_of_word(name[0]):
            continue
        if part_of_word(after) and part_of_word(name[-1]):
            continue
        return True
    return False
