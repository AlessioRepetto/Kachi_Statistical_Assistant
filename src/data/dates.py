"""Recognition of date and date-time text columns by strict formats: a column changes type, never its values."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import timedelta, timezone
from functools import lru_cache
from typing import Any

import pandas as pd


AUTO = "auto"
AMBIGUOUS_RULES = ("keep_text", "day_first", "month_first")
AMBIGUOUS_LABELS = {"keep_text": "Keep as text and warn", "day_first": "Day first", "month_first": "Month first"}
# Periods: every value is the start of its period (a date), so two different days, weeks, months or hours never share
# a value and the columns can order a chart. The other parts are calendar components; all but the year repeat.
PERIOD_PARTS = ("date", "week_start", "month_start", "hour_start")
DERIVED_PARTS = (*PERIOD_PARTS, "year", "quarter", "month", "iso_week", "day", "weekday", "hour", "minute")
DERIVED_LABELS = {"date": "Calendar date (period)", "week_start": "Week starting on Monday (period)",
                  "month_start": "Month with its year (period)", "hour_start": "Hour with its date (period)",
                  "year": "Year", "quarter": "Quarter number (repeats every year)",
                  "month": "Month number (repeats every year)", "iso_week": "ISO week number (repeats every year)",
                  "day": "Day of the month (repeats every month)", "weekday": "Weekday, 1 = Monday (repeats every week)",
                  "hour": "Hour of the day (repeats every day)", "minute": "Minute of the hour (repeats every hour)"}
SUFFIXES = {"date": "date", "week_start": "week_start", "month_start": "month_start", "hour_start": "hour_start",
            "year": "year", "quarter": "quarter_number", "month": "month_number", "iso_week": "week_number",
            "day": "day_of_month", "weekday": "weekday", "hour": "hour_of_day", "minute": "minute_of_hour"}
DERIVED_ATTR = "derived_date_columns"
KEEP_AS_TEXT = "keep_as_text"  # a column choice: the column is not read as dates
COMMON_FORMATS = (
    ("Auto", AUTO),
    ("31/12/2026 (%d/%m/%Y)", "%d/%m/%Y"),
    ("31-12-2026 (%d-%m-%Y)", "%d-%m-%Y"),
    ("31.12.2026 (%d.%m.%Y)", "%d.%m.%Y"),
    ("12/31/2026 (%m/%d/%Y)", "%m/%d/%Y"),
    ("2026-12-31 (%Y-%m-%d)", "%Y-%m-%d"),
    ("31/12/2026 23:59 (%d/%m/%Y %H:%M)", "%d/%m/%Y %H:%M"),
    ("31-12-2026 23:59 (%d-%m-%Y %H:%M)", "%d-%m-%Y %H:%M"),
    ("31.12.2026 23:59 (%d.%m.%Y %H:%M)", "%d.%m.%Y %H:%M"),
    ("12/31/2026 23:59 (%m/%d/%Y %H:%M)", "%m/%d/%Y %H:%M"),
    ("2026-12-31 23:59:59 (%Y-%m-%d %H:%M:%S)", "%Y-%m-%d %H:%M:%S"),
    ("31/12/26 (%d/%m/%y)", "%d/%m/%y"),
    ("12/31/26 (%m/%d/%y)", "%m/%d/%y"),
)
_PART_DIRECTIVE = {"hour": "%H", "minute": "%M", "hour_start": "%H", "date": "%H"}  # parts that need a clock

_DIRECTIVES = {
    "d": r"\d{1,2}", "m": r"\d{1,2}", "Y": r"\d{4}", "y": r"\d{2}", "H": r"\d{1,2}", "I": r"\d{1,2}", "M": r"\d{2}",
    "S": r"\d{2}", "f": r"\d{1,9}", "z": r"(?:Z|[+-]\d{2}:?\d{2})", "p": r"(?i:AM|PM)", "j": r"\d{1,3}",
    "b": r"[^\W\d_]+", "B": r"[^\W\d_]+", "a": r"[^\W\d_]+", "A": r"[^\W\d_]+", "%": "%",
}
_OFFSET = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")


@dataclass(frozen=True)
class Candidate:
    label: str
    formats: tuple[str, ...]
    pair: tuple[str, str] | None = None  # day-first and month-first candidates with the same pair read the same texts


@dataclass(frozen=True)
class DateColumnReport:
    column: Any
    status: str  # converted, already_dates, ambiguous, partial, mixed_timezones, kept_as_text
    formats: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    readable: int = 0
    total: int = 0
    derived: tuple[str, ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()
    by_choice: bool = False


@dataclass(frozen=True)
class ColumnChoice:
    """The options of one column; None keeps the general option."""
    date_format: str | None = None  # AUTO, a format, or KEEP_AS_TEXT
    ambiguous: str | None = None
    derived: tuple[str, ...] | None = None


def _auto_candidates() -> tuple[Candidate, ...]:
    times = ("%H:%M", "%H:%M:%S", "%H:%M:%S.%f")
    iso = ["%Y-%m-%d"] + [f"%Y-%m-%d{sep}{time}" for sep in (" ", "T") for time in times]
    iso += [fmt + "%z" for fmt in iso if "%H" in fmt]
    candidates = [Candidate("year-month-day", tuple(iso)),
                  Candidate("year/month/day", ("%Y/%m/%d", "%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S"))]
    for sep in ("/", "-", "."):
        for time in ("", " %H:%M", " %H:%M:%S"):
            candidates.append(Candidate("day-first", (f"%d{sep}%m{sep}%Y{time}",), (sep, time)))
            candidates.append(Candidate("month-first", (f"%m{sep}%d{sep}%Y{time}",), (sep, time)))
    return tuple(candidates)


AUTO_CANDIDATES = _auto_candidates()


@lru_cache(maxsize=256)
def format_shape(fmt: str) -> re.Pattern:
    """The exact text a format accepts; every field is a fixed run of digits or letters, so nothing is reinterpreted."""
    parts, position, directives = [], 0, set()
    while position < len(fmt):
        char = fmt[position]
        if char != "%":
            parts.append(re.escape(char))
            position += 1
            continue
        code = fmt[position + 1:position + 2]
        if code not in _DIRECTIVES:
            raise ValueError(f"Unsupported directive '%{code}' in the date format '{fmt}'.")
        parts.append(_DIRECTIVES[code])
        directives.add(code)
        position += 2
    if not ({"Y", "y"} & directives and ("j" in directives or ({"m", "b", "B"} & directives and "d" in directives))):
        raise ValueError(f"The date format '{fmt}' must contain a year, a month and a day.")
    if "I" in directives and "p" not in directives:
        raise ValueError(f"The date format '{fmt}' uses a 12-hour clock without AM/PM.")
    return re.compile("".join(parts))


def _texts(series: pd.Series) -> tuple[pd.Series, int]:
    present = series[series.notna()]
    is_text = present.map(lambda value: isinstance(value, str)).astype(bool)
    return present[is_text].astype(str).str.strip(), int(len(present))


def _offset(text: str) -> timedelta:
    token = _OFFSET.search(text).group(1)
    if token == "Z":
        return timedelta(0)
    sign = -1 if token[0] == "-" else 1
    digits = token[1:].replace(":", "")
    return sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))


@dataclass
class _Reading:
    candidate: Candidate
    parts: list[tuple[str, pd.Series]]  # format, parsed values indexed by text
    readable: int


def _read(candidate: Candidate, counts: pd.Series) -> _Reading:
    remaining = pd.Series(counts.index, index=counts.index, dtype="str")
    parts, readable = [], 0
    for fmt in candidate.formats:
        if remaining.empty:
            break
        matched = remaining.str.fullmatch(format_shape(fmt).pattern).astype(bool)
        texts = remaining[matched]
        remaining = remaining[~matched]
        if texts.empty:
            continue
        parsed = pd.to_datetime(texts, format=fmt, errors="coerce", utc="%z" in fmt)
        parsed = parsed[parsed.notna()]
        if not parsed.empty:
            parts.append((fmt, parsed))
            readable += int(counts[parsed.index].sum())
    return _Reading(candidate, parts, readable)


def _single_timezone(reading: _Reading) -> timezone | None | bool:
    """None for naive dates, the common offset for aware ones, False when the column mixes time zones."""
    aware = {"%z" in fmt for fmt, _ in reading.parts}
    if aware == {False}:
        return None
    if len(aware) > 1:
        return False
    offsets = {_offset(text) for _, parsed in reading.parts for text in parsed.index}
    return timezone(offsets.pop()) if len(offsets) == 1 else False


def _is_day_month_pair(full: list[_Reading]) -> bool:
    pairs = {reading.candidate.pair for reading in full}
    labels = sorted(reading.candidate.label for reading in full)
    return len(full) == 2 and len(pairs) == 1 and None not in pairs and labels == ["day-first", "month-first"]


def _choose(full: list[_Reading], ambiguous: str) -> _Reading | None:
    if len(full) == 1:
        return full[0]
    if ambiguous != "keep_text" and _is_day_month_pair(full):
        wanted = "day-first" if ambiguous == "day_first" else "month-first"
        return next(reading for reading in full if reading.candidate.label == wanted)
    return None


def _used(reading: _Reading) -> tuple[str, ...]:
    return tuple(fmt for fmt, _ in reading.parts)


def _assemble(texts: pd.Series, reading: _Reading, zone: timezone | None) -> pd.Series:
    parts = [parsed.dt.tz_convert(zone) if zone is not None else parsed for _, parsed in reading.parts]
    mapping = pd.concat(parts)
    return texts.map(mapping)


def _has_part(formats: tuple[str, ...] | None, values: pd.Series, part: str) -> bool:
    directive = _PART_DIRECTIVE.get(part)
    if directive is None:
        return True
    if formats is not None:
        return all(directive in fmt for fmt in formats)
    clock = values.dropna()
    if part != "minute":
        return bool(((clock.dt.hour != 0) | (clock.dt.minute != 0) | (clock.dt.second != 0)).any())
    return bool(((clock.dt.minute != 0) | (clock.dt.second != 0)).any())


def derived_name(column, part: str) -> str:
    return f"{column}_{SUFFIXES[part]}"


def _part_values(values: pd.Series, part: str) -> pd.Series:
    if part == "date":
        return values.dt.normalize()
    if part == "week_start":
        return values.dt.normalize() - pd.to_timedelta(values.dt.dayofweek, unit="D")
    if part == "month_start":
        return values.dt.normalize() - pd.to_timedelta(values.dt.day - 1, unit="D")
    if part == "hour_start":
        return values.dt.floor("h")
    if part == "iso_week":
        return values.dt.isocalendar().week.astype("Int64")
    if part == "weekday":
        return (values.dt.dayofweek + 1).astype("Int64")
    return getattr(values.dt, part).astype("Int64")


def _add_derived(df: pd.DataFrame, column, parts, formats: tuple[str, ...] | None = None
                 ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Append (in place) the chosen calendar parts of a date column; an existing name or a missing clock is skipped."""
    created, skipped = [], []
    values = df[column]
    marks = dict(df.attrs.get(DERIVED_ATTR, {}))
    for part in parts:
        name = derived_name(column, part)
        if name in df.columns:
            skipped.append((name, "name_exists"))
        elif not _has_part(formats, values, part):
            skipped.append((name, "date_only" if part == "date" else "no_time"))
        else:
            df[name] = _part_values(values, part).array
            marks[name] = {"column": str(column), "part": part}
            created.append(name)
    if created:
        df.attrs[DERIVED_ATTR] = marks
    return tuple(created), tuple(skipped)


def derived_columns(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Columns of the dataset derived from a date column, with their source and part; stale marks are ignored."""
    names = {str(column) for column in df.columns}
    marks = df.attrs.get(DERIVED_ATTR, {}) if isinstance(df.attrs.get(DERIVED_ATTR), dict) else {}
    return {name: mark for name, mark in marks.items() if name in names and mark.get("column") in names}


# Parts whose values come back in every cycle of the calendar; the year never does.
REPEATING_PARTS = ("quarter", "month", "iso_week", "day", "weekday", "hour", "minute")


def _still_part(df: pd.DataFrame, column, mark: dict[str, str]) -> pd.Series | None:
    """The rows where both the column and its source date are present, when its values still equal the part."""
    source = df[mark["column"]]
    if not pd.api.types.is_datetime64_any_dtype(source):
        return None
    used = df[column].notna() & source.notna()
    if not used.any():
        return None
    expected = pd.Series(_part_values(source[used], mark["part"]).array, index=df.index[used])
    return used if (expected == df.loc[used, column]).all() else None


def period_part(df: pd.DataFrame, column) -> str | None:
    """The period a column created by the application holds (date, week_start…), or None; never read from the name."""
    mark = derived_columns(df).get(str(column))
    if mark is None or mark.get("part") not in PERIOD_PARTS:
        return None
    return mark["part"] if _still_part(df, column, mark) is not None else None


def _cycle_keys(values: pd.Series, part: str) -> pd.Series:
    """One key per cycle in which a value of the part is unique: the year of a month, the month of a day…"""
    year, month = values.dt.year.astype("Int64"), values.dt.month.astype("Int64")
    if part in ("quarter", "month"):
        return year
    iso = values.dt.isocalendar()
    if part == "iso_week":
        return iso.year.astype("Int64")
    if part == "weekday":
        return iso.year.astype("Int64") * 100 + iso.week.astype("Int64")
    if part == "day":
        return year * 100 + month
    date = year * 10_000 + month * 100 + values.dt.day.astype("Int64")
    return date if part == "hour" else date * 100 + values.dt.hour.astype("Int64")


@dataclass(frozen=True)
class RepeatingUse:
    column: str
    source: str
    part: str
    values: int  # distinct values of the part in the rows used
    cycles: int  # distinct cycles those rows cover
    joined: bool  # some value of the part comes from more than one cycle


def repeating_use(df: pd.DataFrame, column, rows: pd.Series | None = None) -> RepeatingUse | None:
    """How a derived repeating part behaves on the rows used, or None when the column is not one.

    Only the marks of the application count, never the name or the values; a column whose values no longer equal the
    part of its source date is not treated."""
    mark = derived_columns(df).get(str(column))
    if mark is None or mark.get("part") not in REPEATING_PARTS:
        return None
    source, part = df[mark["column"]], mark["part"]
    if not pd.api.types.is_datetime64_any_dtype(source):
        return None
    used = df[column].notna() & source.notna()
    if rows is not None:
        used &= rows.reindex(df.index, fill_value=False).astype(bool)
    if not used.any():
        return None
    values, dates = df.loc[used, column], source[used]
    if not (pd.Series(_part_values(dates, part).array, index=values.index) == values).all():
        return None
    frame = pd.DataFrame({"value": values.to_numpy(), "cycle": _cycle_keys(dates, part).to_numpy()})
    joined = bool((frame.groupby("value")["cycle"].nunique() > 1).any())
    return RepeatingUse(str(column), str(mark["column"]), part, int(frame["value"].nunique()),
                        int(frame["cycle"].nunique()), joined)


def _check_options(date_format: str, ambiguous: str, derived) -> None:
    if ambiguous not in AMBIGUOUS_RULES:
        raise ValueError(f"Unknown rule for ambiguous dates: '{ambiguous}'.")
    unknown = [part for part in derived if part not in DERIVED_PARTS]
    if unknown:
        raise ValueError("Unknown derived date columns: " + ", ".join(map(str, unknown)) + ".")
    if date_format != AUTO:
        format_shape(date_format)


def _check_choices(choices) -> None:
    for column, choice in choices.items():
        if not isinstance(choice, ColumnChoice):
            raise ValueError(f"The choice for the column '{column}' is not a column choice.")
        if choice.date_format not in (None, AUTO, KEEP_AS_TEXT):
            format_shape(choice.date_format)
        if choice.ambiguous is not None and choice.ambiguous not in AMBIGUOUS_RULES:
            raise ValueError(f"Unknown rule for ambiguous dates: '{choice.ambiguous}'.")
        unknown = [part for part in choice.derived or () if part not in DERIVED_PARTS]
        if unknown:
            raise ValueError("Unknown derived date columns: " + ", ".join(map(str, unknown)) + ".")


def _candidates(date_format: str) -> tuple[Candidate, ...]:
    return AUTO_CANDIDATES if date_format == AUTO else (Candidate("given", (date_format,)),)


def recognise_date_columns(df: pd.DataFrame, *, columns=None, date_format: str = AUTO, ambiguous: str = "keep_text",
                           derived=(), choices=None) -> tuple[pd.DataFrame, list[DateColumnReport]]:
    """Copy where a text column becomes dates only when one format reads all its values; `choices` are per column."""
    derived = tuple(derived)
    _check_options(date_format, ambiguous, derived)
    choices = dict(choices or {})
    _check_choices(choices)
    result = df.copy()
    if columns is None:
        columns = list(result.select_dtypes(include=["object", "string"]).columns)
    reports: list[DateColumnReport] = []
    for column in columns:
        choice = choices.get(column, ColumnChoice())
        fmt = date_format if choice.date_format is None else choice.date_format
        if fmt == KEEP_AS_TEXT:
            reports.append(DateColumnReport(column, "kept_as_text", by_choice=True))
            continue
        rule = ambiguous if choice.ambiguous is None else choice.ambiguous
        parts = derived if choice.derived is None else tuple(choice.derived)
        insist = choice.date_format not in (None, AUTO)
        report = _recognise(result, column, _candidates(fmt), rule, parts, insist)
        if report is not None:
            reports.append(replace(report, by_choice=choice != ColumnChoice()))
    for column in list(df.columns):
        if column in columns or not pd.api.types.is_datetime64_any_dtype(result[column]):
            continue
        choice = choices.get(column, ColumnChoice())
        parts = derived if choice.derived is None else tuple(choice.derived)
        if parts or choice.derived is not None:
            made, skipped = _add_derived(result, column, parts)
            reports.append(DateColumnReport(column, "already_dates", derived=made, skipped=skipped,
                                            by_choice=choice.derived is not None))
    return result, reports


def _recognise(result: pd.DataFrame, column, candidates, ambiguous: str, derived, insist: bool = False
               ) -> DateColumnReport | None:
    """`insist`: a format chosen for this very column, so a column it reads nowhere is reported too."""
    texts, total = _texts(result[column].reset_index(drop=True))
    if total == 0:
        return None
    if not texts.str.contains(r"\d").any():
        return DateColumnReport(column, "partial", candidates[0].formats, total=total) if insist else None
    counts = texts.value_counts()
    readings = [_read(candidate, counts) for candidate in candidates]
    full = [reading for reading in readings if reading.readable == total]
    name = column
    if not full:
        best = max(readings, key=lambda reading: reading.readable)
        if best.readable == 0:
            return DateColumnReport(name, "partial", candidates[0].formats, total=total) if insist else None
        return DateColumnReport(name, "partial", _used(best), readable=best.readable, total=total)
    chosen = _choose(full, ambiguous)
    if chosen is None:
        alternatives = tuple(fmt for reading in full for fmt in _used(reading))
        return DateColumnReport(name, "ambiguous", alternatives=alternatives, readable=total, total=total)
    zone = _single_timezone(chosen)
    if zone is False:
        return DateColumnReport(name, "mixed_timezones", _used(chosen), readable=total, total=total)
    values = _assemble(texts, chosen, zone).reindex(range(len(result)))
    result[column] = pd.Series(values.array, index=result.index)
    made, skipped = (), ()
    if derived:
        made, skipped = _add_derived(result, column, derived, _used(chosen))
    return DateColumnReport(name, "converted", _used(chosen), readable=total, total=total, derived=made, skipped=skipped)


def date_report_lines(reports: list[DateColumnReport]) -> list[str]:
    """Fixed English sentences on what the recognition did; no value of the dataset is quoted."""
    lines = []
    for report in reports:
        formats = " or ".join(f"'{fmt}'" for fmt in report.formats)
        if report.status == "converted":
            lines.append(f"'{report.column}': converted to dates with the format {formats} ({report.total} values).")
            if any("%y" in fmt for fmt in report.formats):
                lines.append(f"'{report.column}': two-digit years are read as 1969-2068 (69 is 1969, 68 is 2068).")
        elif report.status == "already_dates":
            lines.append(f"'{report.column}': already dates in the file, unchanged.")
        elif report.status == "ambiguous":
            options = " or ".join(f"'{fmt}'" for fmt in report.alternatives)
            lines.append(f"'{report.column}': kept as text: every value can be read with the day or the month first "
                         f"({options}); choose the order in the date options.")
        elif report.status == "partial":
            lines.append(f"'{report.column}': kept as text: {report.total - report.readable} of {report.total} values "
                         f"cannot be read as dates with the format {formats}.")
        elif report.status == "mixed_timezones":
            lines.append(f"'{report.column}': kept as text: the values have different time zones.")
        elif report.status == "kept_as_text":
            lines.append(f"'{report.column}': kept as text by the choice made for this column.")
        if report.by_choice and report.status != "kept_as_text":
            lines.append(f"'{report.column}': the choice made for this column was used.")
        if report.derived:
            lines.append(f"Columns derived from '{report.column}' (exact calendar values computed from the dates, not "
                         "observations): " + ", ".join(f"'{name}'" for name in report.derived) + ".")
        for name, reason in report.skipped:
            why = {"name_exists": "a column with this name already exists",
                   "date_only": f"the dates of '{report.column}' have no time, so '{report.column}' is already the "
                                "calendar date"}.get(reason, f"the dates of '{report.column}' have no time")
            lines.append(f"Not created: '{name}' ({why}).")
    return lines


def _shown(value) -> str:
    if pd.isna(value):
        return "empty"
    stamp = pd.Timestamp(value)
    return str(stamp.date()) if stamp == stamp.normalize() and stamp.tzinfo is None else stamp.isoformat(sep=" ")


def _read_by(texts: pd.Series, formats: tuple[str, ...]) -> pd.Series:
    """Values read with the first format whose exact shape the text has; NaT when none reads it."""
    read = pd.Series(pd.NaT, index=texts.index, dtype="object")
    left = texts
    for fmt in formats:
        matched = left.str.fullmatch(format_shape(fmt).pattern).astype(bool)
        if matched.any():
            read[left[matched].index] = list(pd.to_datetime(left[matched], format=fmt, errors="coerce",
                                                            utc="%z" in fmt))
        left = left[~matched]
    return read


def date_examples(original: pd.DataFrame, converted: pd.DataFrame, reports: list[DateColumnReport],
                  per_column: int = 2) -> pd.DataFrame:
    """For the page only (never the chat): a few texts of each reported column and how they were read."""
    rows = []
    for report in reports:
        def add(text, read):
            rows.append({"column": str(report.column), "text in the file": text, "read as": read})

        if report.status == "already_dates":
            for value in converted[report.column].dropna().drop_duplicates().head(per_column):
                add("(already a date)", _shown(value))
            continue
        texts = _texts(original[report.column].reset_index(drop=True))[0].drop_duplicates()
        if report.status == "converted":
            values = converted[report.column].reset_index(drop=True)
            for position, text in texts.head(per_column).items():
                add(text, _shown(values[position]))
        elif report.status == "partial":
            unread = texts[_read_by(texts, report.formats).isna()]
            for text in unread.head(per_column):
                add(text, "not read")
        elif report.status == "ambiguous":
            for text in texts.head(per_column):
                add(text, " or ".join(_shown(pd.to_datetime(text, format=fmt)) for fmt in report.alternatives))
        elif report.status == "mixed_timezones":
            for text in texts.head(per_column):
                add(text, "different time zones")
        elif report.status == "kept_as_text":
            for text in texts.head(per_column):
                add(text, "kept as text")
    return pd.DataFrame(rows, columns=["column", "text in the file", "read as"])
