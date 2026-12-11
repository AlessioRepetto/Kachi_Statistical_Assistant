"""The interview sheet of the autonomous DMAIC project (08 §3, 09 §4, rules in file 06): filled by `interview.py`,
immutable; Python builds the work list from it and from the data, and nothing in the list comes from the model."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agent.conversation_actions import quoted_request

ROLES = ("measure", "cause", "part_of_measure", "defect_type", "order", "subgroup", "identifier", "not_used")
MAGNITUDES = ("mean", "median", "unsaid", "share", "variability")
RELIABILITY = ("adequate", "not_verified", "inadequate")
MEASURE_TYPES = ("numeric", "yes_no", "count")
DIRECTIONS = ("lower", "higher", "toward", "unsaid")
SIDES = ("above", "below")
PIECES = re.compile(r";|\.(?=\s|$)")  # a quote in pieces: split at «;» and at a sentence end
WRITTEN = ("effect", "population")  # Define items the person writes in the box when the interview left them empty
# File 20 §1: the closed list of the topics an answer of the interview can refer to, from the fields of the sheet, with
# «other» for the rest; and how the answer stands (a closed choice of the model, checked by Python)
TOPICS = ("effect", "population", "period", "measure", "event", "exposure", "direction", "magnitude", "target",
          "comparison", "reference", "specification_limits", "order", "subgroups", "parallel_streams", "pairs",
          "reliability", "defect_types", "explanation", "solution", "change", "possible_causes", "other")
STATUSES = ("gives_information", "does_not_know", "says_there_is_none")


@dataclass(frozen=True)
class Answer:
    """One box of the interview form (file 20 §1): its number, the question as asked, the person's answer as written
    (empty when the box was left empty), the topics and the columns it refers to and how it stands, as Python kept them
    from the model's links (none for an empty box or a link that failed the checks)."""
    box: int
    question: str
    answer: str = ""
    topics: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    status: str = ""


@dataclass(frozen=True)
class Context:
    """The interview as it happened (file 20 §1), apart from the corpus of the person's words (`Sheet.messages`): the
    first message, every box with its question (empty ones too), the free note with its topics, and the corrections the
    person made in the box before confirming (field, value at the interview, value confirmed)."""
    first: str
    answers: tuple[Answer, ...] = ()
    note: str = ""
    note_topics: tuple[str, ...] = ()
    note_columns: tuple[str, ...] = ()
    corrections: tuple[tuple[str, str, str], ...] = ()


def person_words(text: str, messages, dropped: list | None = None) -> str:
    """File 13, row 11: the person's words found in a message as they are; otherwise the pieces (split at «;» and at
    a sentence end) found as they are, joined with «; », the others dropped (added to `dropped`); empty when no
    piece is found. The single check of every quote of the package (rule A, 28 November 2026)."""
    found = lambda words: next((w for m in messages if (w := quoted_request(words, m))), "")  # noqa: E731
    whole = found(text)
    pieces = [p.strip() for p in PIECES.split(text or "") if p.strip()] if not whole else []
    kept = [w for p in pieces if (w := found(p))] if len(pieces) > 1 else []
    if kept and dropped is not None:
        dropped += [p for p in pieces if not found(p)]
    return whole or "; ".join(kept)


def named(column: str, messages) -> bool:
    """06 §3.1: the column's name in the person's messages, case-insensitive, as a whole word (underscores belong to
    the word): «linea» is not named by «linea_b» nor by «allineato»."""
    pattern = re.compile(rf"(?<!\w){re.escape(column)}(?!\w)", re.IGNORECASE)
    return any(pattern.search(m or "") for m in messages)


@dataclass(frozen=True)
class Column:
    role: str
    modifiable: bool = False
    reading: str | None = None  # "groups" or "numeric", only for a numeric possible cause with at most 10 values


@dataclass(frozen=True)
class Sheet:
    language: str
    messages: tuple[str, ...]  # the person's messages: every quote must be found in them (06 §3)
    effect: str = ""
    population: str = ""
    measure_quote: str = ""
    measure_col: str | None = None  # for pairs, the «before» column
    measure_type: str = "numeric"  # one of MEASURE_TYPES
    event: object = None  # the value that counts, for a yes/no measure
    direction: str = "lower"  # one of DIRECTIONS
    magnitude: str = "unsaid"
    target: str | None = None  # the person's words, or None: "target to be agreed"
    comparison_quote: str = ""
    comparison_col: str | None = None
    worse_group: object = None  # the group the person expects to be worse (optional with a whole column)
    other_group: object = None  # None with a whole column (three or more groups)
    columns: dict[str, Column] = field(default_factory=dict)
    order_col: str | None = None
    reliability: str = "not_verified"
    cause_text: str = ""
    cause_col: str | None = None
    solution: str = ""
    exposure_constant: bool = False  # a count measure: the same exposure for every unit
    pairs: tuple[str, str] | None = None  # («before», «after») on the same row
    reference_value: float | None = None
    expected_side: str | None = None  # one of SIDES, for a comparison with the reference value
    specs: tuple[float | None, float | None] | None = None  # (lower, upper)
    spec_columns: tuple[str | None, str | None] = (None, None)  # the file's columns the limits were read from
    no_defect: tuple[str, object] | None = None  # (defect type column, its value that means no defect)
    long_pairs: str = ""  # the person's words: before and after on different rows
    inadequate_part: str = ""  # the person's words: the measure is wrong for a part
    change: str = ""  # the person's words: a change during the period of the data
    stream_col: str | None = None  # the column whose values are parallel processes (a chart each)
    stream_reason: str = ""  # the model's line of reason for it, only shown in the box
    # PIANO_COLLOQUIO_CONFERME §1: the time order is one of three choices of the box, a column (`order_col`), «the rows
    # are already in time order» (`row_order`) or none; the desired value is the requirement of a measure by
    # categories, from which Python derives the value that counts (the other) and the direction («lower»)
    row_order: bool = False
    # PIANO_PERIODO_DI_RIFERIMENTO: the reference period of the charts over time of a share, chosen by the person in the
    # box (`date`, `week_start`, `month_start` of the order column), or None: not indicated (with the menu shown, Python
    # uses the day at the confirmation, `conductor.start(default_period=True)`; the sheet keeps the person's choice)
    period: str | None = None
    desired: object = None
    desired_of: str | None = None  # the person's column, when Python measures «different from the desired value»
    # the person's words each proposal of the top of the box comes from (measure, requirement, order), when found:
    # shown in the box only, never required (the confirmation is the person's word)
    words: dict = field(default_factory=dict, compare=False)
    # the interview as it happened (file 20 §1), None in states before file 20; a record of how the sheet was filled,
    # not part of what it says: two sheets with the same items are equal whatever their interviews
    context: Context | None = field(default=None, compare=False)
    project_question: str = field(default="", compare=False)

    lower_is_better = property(lambda self: self.direction == "lower")

    def __post_init__(self):
        """§34, for pairs only: with before and after the person's comparison is between the pairs, so no group of
        `comparison_col` is expected worse. PIANO_COLLOQUIO_CONFERME §1 removed the half of the rule on a reference
        value: a target and a comparison between groups live together in the sheet."""
        if self.pairs:
            object.__setattr__(self, "worse_group", None)
            object.__setattr__(self, "other_group", None)

    def quoted(self, text: str) -> bool:
        """A Define item counts only with words of the person found in their messages (file 13, row 11)."""
        return bool(person_words(text, self.messages))

    def role_columns(self, role: str) -> list[str]:
        return [name for name, column in self.columns.items() if column.role == role]


def check(sheet: Sheet) -> None:
    """An explicit error for a closed field outside its values (no branch left half done)."""
    closed = {"measure type": (sheet.measure_type, MEASURE_TYPES), "magnitude": (sheet.magnitude, MAGNITUDES),
              "reliability": (sheet.reliability, RELIABILITY), "direction": (sheet.direction, DIRECTIONS),
              "expected side": (sheet.expected_side, (*SIDES, None))}
    wrong = [f"{name} {value!r}" for name, (value, allowed) in closed.items() if value not in allowed]
    wrong += [f"role {c.role!r}" for c in sheet.columns.values() if c.role not in ROLES]
    if wrong:
        raise ValueError(f"Unknown values in the sheet: {', '.join(wrong)}.")
