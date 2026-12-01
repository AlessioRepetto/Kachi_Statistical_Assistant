from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


MAX_ARTIFACTS = 30  # the results not in `kept`


@dataclass
class ArtifactEntry:
    """Validated step output kept in the local runtime: native objects stay out of every model payload."""

    id: str
    capability_id: str
    plan_id: str
    step_id: str
    label: str
    scope: str
    revision: str | None
    arguments: dict[str, Any]
    payload: dict[str, Any]
    native: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, Any] | None = None


def artifact_id(plan_id: str, step_id: str, capability_id: str, arguments: dict[str, Any],
                scope: str, revision: str | None) -> str:
    raw = json.dumps([plan_id, step_id, capability_id, arguments, scope, revision], sort_keys=True, default=str)
    return "a_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


class ArtifactStore:
    """Bounded session store of complete local artifacts, filled only after the result contract passes. The results in
    `kept` (those of the autonomous DMAIC project running or last delivered) are never dropped for room; the limit
    holds for the others."""

    def __init__(self) -> None:
        self._items: dict[str, ArtifactEntry] = {}
        self._staged: dict[tuple[str, str], dict[str, Any]] = {}
        self.kept: set[str] = set()

    def stage(self, plan_id: str, step_id: str, native: dict[str, Any]) -> None:
        if native:
            self._staged[(plan_id, step_id)] = native

    def discard_staged(self) -> None:
        self._staged.clear()

    def commit(self, plan_id: str, step_id: str, capability_id: str, label: str, arguments: dict[str, Any],
               scope: str, revision: str | None, payload: dict[str, Any]) -> str:
        key = artifact_id(plan_id, step_id, capability_id, arguments, scope, revision)
        existing = self._items.pop(key, None)
        native = self._staged.pop((plan_id, step_id), None)
        if native is None:
            native = existing.native if existing else {}
        self._items[key] = ArtifactEntry(key, capability_id, plan_id, step_id, label, scope, revision,
                                         json.loads(json.dumps(arguments, default=str)),
                                         json.loads(json.dumps(payload)), native,
                                         existing.figures if existing else None)
        others = [item for item in self._items if item not in self.kept]
        for item in others[:max(0, len(others) - MAX_ARTIFACTS)]:
            self._items.pop(item)
        return key

    def get(self, artifact_ref: Any) -> ArtifactEntry | None:
        return self._items.get(artifact_ref) if isinstance(artifact_ref, str) else None

    def ids(self) -> list[str]:
        return list(self._items)

    def latest_plan_ids(self) -> list[str]:
        """Artifact ids of the most recent plan, in step order."""
        if not self._items:
            return []
        last_plan = next(reversed(self._items.values())).plan_id
        return [item.id for item in self._items.values() if item.plan_id == last_plan]

    def summaries(self, limit: int = 10) -> list[dict[str, str]]:
        """Bounded identifiers for the model: id, capability and label only."""
        items = list(self._items.values())[-limit:]
        return [{"id": item.id, "capability_id": item.capability_id, "label": item.label} for item in items]

    def remove(self, artifact_ref: str) -> None:
        self._items.pop(artifact_ref, None)

    def retain(self, dataset_revision: str | None, table_revisions: dict[str, str] | None = None) -> None:
        """Drop artifacts whose own input (dataset or table) has been replaced or removed."""
        table_revisions = table_revisions or {}

        def current(item: ArtifactEntry) -> bool:
            if item.scope == "dataset":
                return item.revision == dataset_revision
            if item.scope.startswith("table:"):
                return item.revision == table_revisions.get(item.scope[6:])
            return True

        self._items = {key: item for key, item in self._items.items() if current(item)}

    def clear(self) -> None:
        self._items.clear()
        self._staged.clear()
        self.kept.clear()

    def __len__(self) -> int:
        return len(self._items)
