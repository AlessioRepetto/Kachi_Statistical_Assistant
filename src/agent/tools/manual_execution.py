"""Run a registered calculation without adding it to the assistant's evidence store."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.agent.schemas import AgentToolResult, Issue


def run_registered(capability_id: str, data: pd.DataFrame,
                   arguments: dict[str, Any]) -> tuple[AgentToolResult | None, list[Issue]]:
    from src.agent.capability_registry import CAPABILITY_REGISTRY
    from src.agent.validation import check_dataset_contract, resolve_parameters, validate_tool_result

    capability = CAPABILITY_REGISTRY[capability_id]
    contract = check_dataset_contract(capability, data)
    if not contract.valid:
        return None, contract.errors
    resolution = resolve_parameters(capability, arguments, data)
    if not resolution.valid:
        return None, resolution.issues
    found = capability.executor(data, resolution.approved)
    validate_tool_result(capability, found)
    return found, []
