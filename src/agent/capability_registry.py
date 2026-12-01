from __future__ import annotations

from typing import Any

from src.agent.capabilities import CAPABILITIES
from src.agent.contracts import (  # noqa: F401 - re-exported contract types
    Capability,
    DatasetContract,
    ParameterSpec,
    ResultContract,
)


CAPABILITY_REGISTRY = {capability.id: capability for capability in CAPABILITIES}
if len(CAPABILITY_REGISTRY) != len(CAPABILITIES):
    raise RuntimeError("Capability ids must be unique.")


def get_capability(capability_id: str | None) -> Capability | None:
    if not capability_id:
        return None
    return CAPABILITY_REGISTRY.get(capability_id)


def registry_prompt_payload() -> list[dict[str, Any]]:
    return [capability.prompt_summary() for capability in CAPABILITIES]


def _input_description(capability: Capability) -> str:
    if capability.dataset_required:
        return f"Dataset: at least {capability.dataset_contract.min_rows} rows."
    if capability.table_kind:
        return (f"Dataset: not required. It requires a structured “{capability.table_kind}” table provided "
                "by the user (assistant's “Structured data” panel).")
    return "Dataset: not required; the values are provided by the user."


def render_capability_help(capability: Capability) -> str:
    inputs = []
    for spec in capability.parameters:
        requirement = "required" if spec.required else f"optional, default {spec.default}"
        choices = f" Allowed values: {', '.join(spec.choices)}." if spec.choices else ""
        inputs.append(f"- {spec.name} ({requirement}): {spec.description}{choices}")
    requirements = "\n".join(inputs) or "No parameter required."
    limitations = "\n".join(f"- {item}" for item in capability.limitations)
    return (
        f"{capability.name} (`{capability.id}`)\n\nPurpose: {capability.purpose}\n\n"
        f"{_input_description(capability)}\nInput:\n{requirements}\n\n"
        f"Limitations:\n{limitations}"
    )
