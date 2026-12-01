from __future__ import annotations

import hashlib
import json
from typing import Any


MAX_EVIDENCE = 25


def input_scope_revision(capability: Any, arguments: dict[str, Any], dataset_revision: str | None,
                         tables: Any = None, source: str | None = None) -> tuple[str, str | None]:
    """Scope and revision of the effective input of one step: dataset, summary table (`source`), structured table or
    parameters only.

    A dataset foreign to a counts-only or design analysis neither authorizes nor invalidates its evidence; a result on a
    summary table follows the table, which goes when its dataset changes."""
    if capability.dataset_required:
        if source is not None:
            entry = tables.get(source) if tables is not None else None
            return f"table:{source}", entry.revision if entry is not None else None
        return "dataset", dataset_revision
    if capability.table_kind:
        entry = tables.get(arguments.get("table_ref")) if tables is not None else None
        ref = arguments.get("table_ref")
        return f"table:{ref}", entry.revision if entry is not None else None
    digest = hashlib.sha256(json.dumps([capability.id, arguments], sort_keys=True, default=str).encode("utf-8"))
    return "params", digest.hexdigest()


class EvidenceStore:
    """Session-local store of validated step results.

    Only `validate_step_result` records evidence. Entries are keyed by plan, step, capability,
    arguments, projection, input scope and input revision, so stale or foreign results are never reused.
    Each entry also carries the project and the question instances it was recorded for (verified by Python at record
    time). Payloads are JSON-safe validated results: no DataFrames, model objects, tracebacks or LLM text.
    """

    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}

    @staticmethod
    def key(plan_id: str, step_id: str, capability_id: str, arguments: dict[str, Any],
            scope_columns: list[str], revision: str | None, scope: str = "dataset") -> str:
        return json.dumps([plan_id, step_id, capability_id, arguments, scope_columns, scope, revision],
                          sort_keys=True, default=str)

    def record(self, plan_id: str, step_id: str, capability_id: str, arguments: dict[str, Any],
               scope_columns: list[str], revision: str | None, payload: dict[str, Any],
               scope: str = "dataset", *, project_id: str | None = None,
               question_ids: tuple[str, ...] | list[str] = ()) -> str | None:
        """Store a validated result and return its key (the evidence reference)."""
        if revision is None:
            return None
        key = self.key(plan_id, step_id, capability_id, arguments, scope_columns, revision, scope)
        self._items.pop(key, None)
        self._items[key] = {
            "plan_id": plan_id, "step_id": step_id, "revision": revision, "scope": scope, "project_id": project_id,
            "question_ids": list(question_ids)[:9], "capability_id": capability_id,
            "payload": json.loads(json.dumps(payload)),
        }
        while len(self._items) > MAX_EVIDENCE:
            self._items.pop(next(iter(self._items)))
        return key

    def lookup(self, plan_id: str, step_id: str, capability_id: str, arguments: dict[str, Any],
               scope_columns: list[str], revision: str | None, scope: str = "dataset") -> dict[str, Any] | None:
        if revision is None:
            return None
        entry = self._items.get(self.key(plan_id, step_id, capability_id, arguments, scope_columns, revision, scope))
        return json.loads(json.dumps(entry["payload"])) if entry else None

    def entry(self, key: str) -> dict[str, Any] | None:
        """A stored entry by reference (the store key): a copy with the decoded step description, or None."""
        item = self._items.get(key) if isinstance(key, str) else None
        if item is None:
            return None
        try:
            plan_id, step_id, capability_id, arguments, scope_columns, scope, revision = json.loads(key)
        except (ValueError, TypeError):
            return None
        return {"plan_id": plan_id, "step_id": step_id, "capability_id": capability_id, "arguments": arguments,
                "scope_columns": scope_columns, "scope": scope, "revision": revision,
                "project_id": item.get("project_id"), "question_ids": list(item.get("question_ids", [])),
                "payload": json.loads(json.dumps(item["payload"]))}

    def has(self, key: str) -> bool:
        return key in self._items

    def keys(self) -> list[str]:
        return list(self._items)

    def keys_for_project(self, project_id: str | None) -> list[str]:
        return [key for key, item in self._items.items() if project_id is not None and item.get("project_id") == project_id]

    @staticmethod
    def _current(item: dict[str, Any], revision: str | None, table_revisions: dict[str, str | None]) -> bool:
        scope = item["scope"]
        if scope == "dataset":
            return item["revision"] == revision
        if scope.startswith("table:"):
            return item["revision"] == table_revisions.get(scope[6:])
        return True

    def retain(self, plan_ids: set[str | None], revision: str | None,
               table_revisions: dict[str, str | None] | None = None) -> None:
        """Drop evidence of expired/replaced plans and of any other revision of its own input (plan-based retention)."""
        table_revisions = table_revisions or {}
        self._items = {key: item for key, item in self._items.items()
                       if item["plan_id"] in plan_ids and self._current(item, revision, table_revisions)}

    def retain_project(self, project_id: str | None, revision: str | None,
                       table_revisions: dict[str, str | None] | None = None,
                       legacy_plan_ids: set[str | None] | None = None) -> list[str]:
        """Keep the valid evidence of the current project (not only the last plan) and of its own input revision.

        Entries of another project are not proof of this one; entries without a project (legacy) survive only through
        the plans in `legacy_plan_ids`. Returns the references that were dropped."""
        table_revisions = table_revisions or {}
        kept: dict[str, dict[str, Any]] = {}
        dropped: list[str] = []
        for key, item in self._items.items():
            belongs = (item.get("project_id") == project_id if item.get("project_id") is not None
                       else item["plan_id"] in (legacy_plan_ids or set()))
            if belongs and self._current(item, revision, table_revisions):
                kept[key] = item
            else:
                dropped.append(key)
        self._items = kept
        return dropped

    def invalidate_dataset(self, revision: str | None) -> None:
        """A dataset changed: only the evidence that depends on a dataset revision other than the current one goes;
        parameter-only and table-based evidence is independent of it."""
        self._items = {key: item for key, item in self._items.items()
                       if item["scope"] != "dataset" or item["revision"] == revision}

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
