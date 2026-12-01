"""Engagement mode and user-stated analytical facts: the Python side of the interpreter's proposals.

The model proposes `engagement_mode`, `dmaic_phase` and `primary_outcome`; nothing here authorises an execution.
The rule that matters is one-directional: doubt resolves towards GUIDE, which never reaches an analytical executor.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from src.agent.memory import Provenance
from src.agent.schemas import DmaicPhase, EngagementMode


def _plain(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(char))


_PHASE_NAMES = {
    DmaicPhase.DEFINE: ("define", "definizione", "definire"),
    DmaicPhase.MEASURE: ("measure", "misura", "misurazione", "misurare"),
    DmaicPhase.ANALYZE: ("analyze", "analyse", "analisi"),
    DmaicPhase.IMPROVE: ("improve", "miglioramento", "migliorare"),
    DmaicPhase.CONTROL: ("control", "controllo"),
}
# Words that denote the phase with no further context (the others need «fase»/«phase» next to them).
_BARE_PHASE_WORDS = {DmaicPhase.DEFINE: ("define",), DmaicPhase.MEASURE: ("measure",), DmaicPhase.ANALYZE: ("analyze", "analyse"),
                     DmaicPhase.IMPROVE: ("improve",)}


def phase_stated(phase: DmaicPhase, text: str) -> bool:
    """The user's own words mention the phase (bare English name or «fase/phase» next to its name)."""
    plain = _plain(text)
    if any(re.search(rf"\b{word}\b", plain) for word in _BARE_PHASE_WORDS.get(phase, ())):
        return True
    names = "|".join(_PHASE_NAMES[phase])
    return bool(re.search(rf"\b(?:fase|phase|stage)\b\W{{0,3}}(?:\w+\W{{1,3}}){{0,2}}(?:{names})\b", plain)
                or re.search(rf"\b(?:{names})\b\W{{1,3}}(?:phase|fase)\b", plain))


def metadata_column_names(metadata: dict[str, Any]) -> set[str]:
    """Column names of the dataset metadata sent to the model (one dataset or several)."""
    names = {item["name"] for item in metadata.get("columns", []) if isinstance(item, dict) and "name" in item}
    for item in (metadata.get("datasets") or {}).values():
        names |= metadata_column_names(item)
    return names


def user_facts(phase: DmaicPhase | None, outcome: str | None, text: str, metadata: dict[str, Any],
               other_roles: set[str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """Keep only what the user actually said: a phase named in the message and an outcome that is an existing column
    of the dataset written in the message and not the column the message uses for another role (`other_roles`).
    Returns the facts and the names of the dropped proposals."""
    facts: dict[str, Any] = {}
    dropped: list[str] = []
    if phase is not None:
        if phase_stated(phase, text):
            facts["dmaic_phase"] = phase.value
        else:
            dropped.append("dmaic_phase")
    if outcome:
        lowered = text.lower()
        column = next((name for name in metadata_column_names(metadata) if name.lower() == outcome.strip().lower()), None)
        if column is not None and column.lower() in lowered and column not in (other_roles or set()):
            facts.update(primary_outcome=column, primary_outcome_source=Provenance.USER_EXPLICIT.value)
        else:
            dropped.append("primary_outcome")
    return facts, dropped
