"""Streamlit controls for the date options and the «Date columns» summary, shared by the Data Upload page and the
Dataset panel of the assistant page."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.data.dates import (
    AMBIGUOUS_LABELS,
    AMBIGUOUS_RULES,
    AUTO,
    COMMON_FORMATS,
    DERIVED_LABELS,
    DERIVED_PARTS,
    KEEP_AS_TEXT,
    ColumnChoice,
    date_examples,
    date_report_lines,
    format_shape,
)

WRITTEN_BY_HAND = "Written by hand (Python codes)"
FORMAT_CODES_HELP = ("%d day, %m month, %Y four-digit year, %y two-digit year, %H hour (00-23), %M minutes, %S seconds, "
                     "%f fraction of a second, %z time zone, %b month name in English (Mar), %p AM/PM with %I hour.")


def _key(prefix: str | None, name: str) -> str | None:
    return f"{prefix}{name}" if prefix else None


def date_options(key_prefix: str | None = None) -> dict:
    """The date options in the current container; `key_prefix` keeps the widgets of two places apart."""
    st.subheader("Dates")
    formats = dict(COMMON_FORMATS)
    choice = st.selectbox("Date format", list(formats) + [WRITTEN_BY_HAND], index=0, key=_key(key_prefix, "date_format"),
                          help="Auto tries the common formats on every text column; any other choice tries only that "
                               "format. A column becomes dates only when the format reads all its values.")
    date_format = formats.get(choice, AUTO)
    if choice == WRITTEN_BY_HAND:
        codes = st.text_input("Date format codes", placeholder="%d/%m/%Y %H:%M", help=FORMAT_CODES_HELP,
                              key=_key(key_prefix, "date_codes")).strip()
        if not codes:
            st.caption("Write the format codes; until then Auto is used.")
        else:
            try:
                format_shape(codes)
                date_format = codes
            except ValueError as exc:
                st.error(f"{exc} Auto is used until the format is valid.")
    ambiguous = st.selectbox("When day and month are ambiguous", AMBIGUOUS_RULES, index=0,
                             format_func=AMBIGUOUS_LABELS.get, disabled=date_format != AUTO,
                             key=_key(key_prefix, "date_ambiguous"),
                             help="Used with Auto when every day and month of a column are at most 12.")
    derived = st.multiselect("Derived date columns", DERIVED_PARTS, default=[], format_func=DERIVED_LABELS.get,
                             key=_key(key_prefix, "date_derived"),
                             help="Exact calendar values computed from each date column, added at the end of the "
                                  "dataset. Periods (calendar date, week starting on Monday, month with its year, hour "
                                  "with its date) hold the start of each period, so different days, weeks or months "
                                  "never share a value; the other parts are numbers that repeat (the day of the month "
                                  "joins the same day of different months). Calendar date, hour and minute only for "
                                  "dates with a time.")
    return {"date_format": date_format, "ambiguous": ambiguous if date_format == AUTO else "keep_text",
            "derived": tuple(derived)}


def escaped(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", text)


def date_summary(original: pd.DataFrame, converted: pd.DataFrame, reports: list) -> None:
    """The fixed sentences of the recognition and, for the page only (never the chat), a table of examples."""
    st.subheader("Date columns")
    lines = date_report_lines(reports)
    if not lines:
        st.caption("No text column was read as dates.")
        return
    st.markdown("\n".join(f"- {escaped(line)}" for line in lines))
    examples = date_examples(original, converted, reports)
    if not examples.empty:
        st.dataframe(examples, use_container_width=True, hide_index=True)


AS_GENERAL = "As the general options"
KEEP_AS_TEXT_LABEL = "Keep as text"
READINGS = [AS_GENERAL] + [label for label, _ in COMMON_FORMATS] + [WRITTEN_BY_HAND, KEEP_AS_TEXT_LABEL]
AMBIGUOUS_CHOICES = [AS_GENERAL, *AMBIGUOUS_RULES]


def _prefix(key_prefix: str | None) -> str:
    return key_prefix or "upload_"


def _store_key(key_prefix: str | None) -> str:
    return f"{_prefix(key_prefix)}date_column_choices"


def _widget_key(key_prefix: str | None, field: str, column) -> str:
    return f"{_prefix(key_prefix)}date_col_{field}::{column!r}"


def _forget_widgets(key_prefix: str | None) -> None:
    start = f"{_prefix(key_prefix)}date_col_"
    for key in [key for key in st.session_state if str(key).startswith(start)]:
        del st.session_state[key]


def file_identity(uploaded) -> tuple:
    return getattr(uploaded, "file_id", None), uploaded.name, getattr(uploaded, "size", None)


def _choice_of(entry: dict) -> ColumnChoice:
    """The choice of one column from what its controls hold; an invalid hand-written format keeps the general one."""
    reading = entry.get("reading", AS_GENERAL)
    date_format = None
    if reading == KEEP_AS_TEXT_LABEL:
        date_format = KEEP_AS_TEXT
    elif reading == WRITTEN_BY_HAND:
        codes = (entry.get("codes") or "").strip()
        try:
            format_shape(codes)
            date_format = codes
        except ValueError:
            date_format = None
    elif reading != AS_GENERAL:
        date_format = dict(COMMON_FORMATS)[reading]
    ambiguous = entry.get("ambiguous", AS_GENERAL)
    derived = tuple(entry.get("derived", ())) if entry.get("own_derived") else None
    return ColumnChoice(date_format, None if ambiguous == AS_GENERAL else ambiguous, derived)


def column_choices(key_prefix: str | None, identity) -> dict:
    """The choices made for single columns of this file, read before the conversion; a new file clears them."""
    store = st.session_state.get(_store_key(key_prefix))
    if store is None or store.get("file") != identity:
        _forget_widgets(key_prefix)
        store = {"file": identity, "columns": {}}
        st.session_state[_store_key(key_prefix)] = store
    choices = {column: _choice_of(entry) for column, entry in store["columns"].items()}
    return {column: choice for column, choice in choices.items() if choice != ColumnChoice()}


def eligible_columns(original: pd.DataFrame, converted: pd.DataFrame) -> list:
    """Text columns left by the number conversion and columns that are dates: the ones a choice can apply to."""
    def is_text(series):
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)

    eligible = []
    for column in original.columns:
        if column not in converted.columns:
            continue
        before, after = original[column], converted[column]
        if pd.api.types.is_datetime64_any_dtype(before) or (
                is_text(before) and (is_text(after) or pd.api.types.is_datetime64_any_dtype(after))):
            eligible.append(column)
    return eligible


def _save(store_key: str, column, field: str, widget_key: str) -> None:
    st.session_state[store_key]["columns"].setdefault(column, {})[field] = st.session_state[widget_key]


def _reset(key_prefix: str | None) -> None:
    st.session_state[_store_key(key_prefix)]["columns"] = {}
    _forget_widgets(key_prefix)


def _described(entry: dict, already_dates: bool) -> dict:
    reading = "(already dates)" if already_dates else entry.get("reading", AS_GENERAL)
    if reading == WRITTEN_BY_HAND:
        reading = f"{WRITTEN_BY_HAND}: {(entry.get('codes') or '').strip() or '(empty)'}"
    ambiguous = entry.get("ambiguous", AS_GENERAL)
    derived = AS_GENERAL
    if entry.get("own_derived"):
        derived = ", ".join(DERIVED_LABELS[part] for part in entry.get("derived", ())) or "none"
    return {"reading": reading, "day and month": AMBIGUOUS_LABELS.get(ambiguous, ambiguous), "derived columns": derived}


def column_choice_controls(key_prefix: str | None, original: pd.DataFrame, converted: pd.DataFrame,
                           general: dict) -> None:
    """Under the summary: the reading, the order of day and month and the derived columns of one column at a time."""
    st.markdown("**Choices for one column**")
    eligible = eligible_columns(original, converted)
    store_key = _store_key(key_prefix)
    store = st.session_state[store_key]
    if not eligible:
        st.caption("No text or date column to choose for.")
        return
    column = st.selectbox("Column", eligible, format_func=str, key=f"{_prefix(key_prefix)}date_column",
                          help="The choices of a column replace the general date options for that column only.")
    entry = store["columns"].get(column, {})
    already_dates = pd.api.types.is_datetime64_any_dtype(original[column])

    def control(widget, field, label, options, **kwargs):
        key = _widget_key(key_prefix, field, column)
        current = entry.get(field, options[0])
        return widget(label, options, index=options.index(current) if current in options else 0, key=key,
                      on_change=_save, args=(store_key, column, field, key), **kwargs)

    if already_dates:
        st.caption("This column is already dates in the file: only its derived columns can be chosen.")
    else:
        reading = control(st.selectbox, "reading", "Reading of this column", READINGS,
                          help="Auto, a common format or codes written by hand are tried on this column only; "
                               "Keep as text leaves it as it is in the file.")
        auto = reading == "Auto" or (reading == AS_GENERAL and general.get("date_format") == AUTO)
        if reading == WRITTEN_BY_HAND:
            key = _widget_key(key_prefix, "codes", column)
            codes = st.text_input("Date format codes for this column", value=entry.get("codes", ""),
                                  placeholder="%d/%m/%Y %H:%M", help=FORMAT_CODES_HELP, key=key, on_change=_save,
                                  args=(store_key, column, "codes", key)).strip()
            if not codes:
                st.caption("Write the format codes; until then the general options are used for this column.")
            else:
                try:
                    format_shape(codes)
                    auto = False
                except ValueError as exc:
                    st.error(f"{exc} The general options are used for this column until the format is valid.")
                    auto = general.get("date_format") == AUTO
        control(st.selectbox, "ambiguous", "When day and month of this column are ambiguous", AMBIGUOUS_CHOICES,
                format_func=lambda rule: AMBIGUOUS_LABELS.get(rule, rule), disabled=not auto)
    key = _widget_key(key_prefix, "own_derived", column)
    own = st.checkbox("Own derived columns for this column", value=bool(entry.get("own_derived")), key=key,
                      on_change=_save, args=(store_key, column, "own_derived", key))
    if own:
        key = _widget_key(key_prefix, "derived", column)
        st.multiselect("Derived columns of this column", DERIVED_PARTS, default=list(entry.get("derived", ())),
                       format_func=DERIVED_LABELS.get, key=key, on_change=_save,
                       args=(store_key, column, "derived", key))
    made = [(name, item) for name, item in store["columns"].items()
            if name in eligible and _choice_of(item) != ColumnChoice()]
    if made:
        rows = [{"column": str(name), **_described(item, pd.api.types.is_datetime64_any_dtype(original[name]))}
                for name, item in made]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.button("Reset the choices of every column", key=f"{_prefix(key_prefix)}date_reset_columns",
                  on_click=_reset, args=(key_prefix,))
