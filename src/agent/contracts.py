from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd

from src.agent.schemas import AgentToolResult, ValidationResult


DatasetChecks = Callable[[pd.DataFrame], ValidationResult]
ParameterChecks = Callable[[pd.DataFrame | None, dict[str, Any]], ValidationResult]
Executor = Callable[[pd.DataFrame | None, dict[str, Any]], AgentToolResult]
TableChecks = Callable[[Any], ValidationResult]

ParameterKind = Literal[
    "numeric_column", "column", "column_list", "number", "probability", "choice", "choice_list",
    "integer", "boolean", "scalar", "factor_list", "table_ref", "text",
]
COLUMN_KINDS = {"column", "numeric_column", "column_list"}
# Kinds whose value can only be checked against the user's data (dataset or structured table).
DATA_BOUND_KINDS = COLUMN_KINDS | {"scalar", "table_ref"}


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    kind: ParameterKind
    required: bool = True
    default: Any = None
    choices: tuple[str, ...] = ()
    nullable: bool = False
    min_valid: int = 0
    min_items: int = 0
    max_items: int = 0
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    level_of: str | None = None
    table_kind: str | None = None
    must_equal: Any = None
    column_type: Literal["any", "numeric"] = "any"
    description: str = ""
    question: str = ""

    def prompt_summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {"name": self.name, "kind": self.kind, "required": self.required,
                                   "description": self.description}
        if self.default is not None:
            summary["default"] = self.default
        if self.choices:
            summary["choices"] = list(self.choices)
        if self.level_of:
            summary["level_of"] = self.level_of
        return summary


@dataclass(frozen=True)
class DatasetContract:
    min_rows: int = 1


@dataclass(frozen=True)
class ResultContract:
    required_metrics: tuple[str, ...] = ()
    required_tables: tuple[str, ...] = ()
    optional_tables: tuple[str, ...] = ()
    table_columns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    nullable_metrics: tuple[str, ...] = ()
    p_value_columns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    nullable_p_columns: bool = False


@dataclass(frozen=True)
class Capability:
    id: str
    name: str
    category: str
    purpose: str
    dataset_required: bool
    supported_request_examples: tuple[str, ...]
    unsupported_request_examples: tuple[str, ...]
    limitations: tuple[str, ...]
    parameters: tuple[ParameterSpec, ...]
    dataset_contract: DatasetContract
    result_contract: ResultContract
    executor: Executor
    dataset_checks: DatasetChecks | None = None
    parameter_checks: ParameterChecks | None = None
    table_kind: str | None = None
    table_checks: TableChecks | None = None

    @property
    def input_kind(self) -> str:
        if self.dataset_required:
            return "dataset"
        return "table" if self.table_kind else "none"

    def prompt_summary(self) -> dict[str, Any]:
        input_label = {"dataset": "dataset", "table": f"structured {self.table_kind} table",
                       "none": "no dataset"}[self.input_kind]
        return {
            "id": self.id,
            "name": self.name,
            "purpose": self.purpose,
            "input": input_label,
            "parameters": [spec.prompt_summary() for spec in self.parameters],
            "limitations": list(self.limitations),
        }
