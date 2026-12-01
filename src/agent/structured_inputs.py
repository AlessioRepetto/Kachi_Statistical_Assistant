from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


MAX_TABLES = 5
MAX_TEXT = 300
LIMITS = {"cause_effect": {"rows": 50, "columns": 11}, "fmea": {"rows": 200, "columns": 11},
          "summary": {"rows": 10_000, "columns": 60},
          "doe": {"rows": 1_024, "columns": 11}}  # the runs of an experiment, apart from the analysis dataset
TABLE_LABELS = {"cause_effect": "Cause & Effect", "fmea": "FMEA", "summary": "Summary table", "doe": "DOE table"}
DERIVED = "summary"  # made by the application from the dataset (src/agent/summary_table.py), counted apart


@dataclass(frozen=True)
class TableEntry:
    """User-supplied structured table (C&E matrix, FMEA), kept apart from the analytical dataset."""

    ref: str
    kind: str
    label: str
    frame: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)
    revision: str = ""


def table_revision(frame: pd.DataFrame, meta: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps({"columns": [str(c) for c in frame.columns], "shape": list(frame.shape),
                                        "meta": meta}, sort_keys=True, default=str).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame.astype(str), index=True).to_numpy().tobytes())
    return digest.hexdigest()


class StructuredInputStore:
    """Bounded session store of structured tables; the model only ever sees schema and dimensions."""

    def __init__(self) -> None:
        self._tables: dict[str, TableEntry] = {}

    def add(self, kind: str, frame: pd.DataFrame, meta: dict[str, Any] | None = None, label: str = "",
            ref: str | None = None) -> TableEntry:
        if kind not in LIMITS:
            raise ValueError("Structured table type not recognized.")
        if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame.columns) == 0:
            raise ValueError("The structured table is empty.")
        limits = LIMITS[kind]
        if len(frame) > limits["rows"] or len(frame.columns) > limits["columns"] + 1:
            raise ValueError(f"The table exceeds the allowed limits ({limits['rows']} rows).")
        text = frame.select_dtypes(exclude="number").astype(str)
        if text.size and int(text.apply(lambda col: col.fillna("").str.len()).to_numpy().max()) > MAX_TEXT:
            raise ValueError(f"A cell exceeds {MAX_TEXT} characters.")
        ref = ref or f"{kind}_{len(self._tables) + 1}"
        family = [item for item in self._tables.values() if (item.kind == DERIVED) == (kind == DERIVED)]
        if ref not in self._tables and len(family) >= MAX_TABLES:
            raise ValueError(f"At most {MAX_TABLES} structured tables are allowed in the session.")
        stored = frame.copy()
        meta = json.loads(json.dumps(meta or {}, default=str))
        entry = TableEntry(ref=ref, kind=kind, label=label or ref, frame=stored, meta=meta,
                           revision=table_revision(stored, meta))
        self._tables[ref] = entry
        return entry

    def get(self, ref: Any) -> TableEntry | None:
        return self._tables.get(ref) if isinstance(ref, str) else None

    def of_kind(self, kind: str | None) -> list[TableEntry]:
        return [entry for entry in self._tables.values() if entry.kind == kind]

    def remove(self, ref: str) -> None:
        self._tables.pop(ref, None)

    def clear(self) -> None:
        self._tables.clear()

    def revisions(self, derived: bool = True) -> dict[str, str]:
        """Revisions of the tables; `derived=False` leaves out the summary tables, which follow the dataset."""
        return {ref: entry.revision for ref, entry in self._tables.items() if derived or entry.kind != DERIVED}

    def metadata_payload(self) -> list[dict[str, Any]]:
        """Schema and dimensions only: no cell values, weights or text."""
        return [{"ref": entry.ref, "kind": entry.kind, "rows": len(entry.frame),
                 "columns": [str(col) for col in entry.frame.columns],
                 **({"provenance": entry.meta["provenance"]} if entry.kind == DERIVED else {})}
                for entry in self._tables.values()]

    def __len__(self) -> int:
        return len(self._tables)
