from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.agent.counted_label import levels
from src.agent.schemas import AgentToolResult, Issue, IssueCode, ValidationResult
from src.data.profiling import generate_data_quality_messages, infer_column_types

if TYPE_CHECKING:
    from src.agent.contracts import Capability, ParameterSpec


def build_dataset_metadata(data: pd.DataFrame | None) -> dict[str, Any]:
    """Build bounded dataset metadata without exposing raw observations."""
    if data is None or not isinstance(data, pd.DataFrame):
        return {"available": False, "row_count": 0, "column_count": 0, "columns": []}
    if data.empty or data.columns.duplicated().any():
        return {
            "available": True, "row_count": len(data), "column_count": len(data.columns),
            "columns": [{"name": str(col)} for col in data.columns],
        }
    columns = []
    for row in infer_column_types(data).to_dict(orient="records"):
        columns.append({
            "name": str(row["column"]),
            "inferred_type": row["inferred_type"],
            "missing_pct": float(row["missing_pct"]),
            "distinct_values": int(row["unique_values"]),
        })
    return {"available": True, "row_count": len(data), "column_count": len(data.columns), "columns": columns}


def validate_dataset_structure(data: pd.DataFrame | None) -> ValidationResult:
    if data is None or not isinstance(data, pd.DataFrame):
        return ValidationResult(errors=[Issue(code=IssueCode.WRONG_TYPE, message="A valid pandas dataset is required.")])
    result = ValidationResult()
    if data.empty:
        result.errors.append(Issue(code=IssueCode.EMPTY_DATASET, message="The dataset is empty."))
    if len(data.columns) == 0:
        result.errors.append(Issue(code=IssueCode.NO_COLUMNS, message="The dataset contains no columns."))
    if data.columns.duplicated().any():
        duplicates = [str(col) for col in data.columns[data.columns.duplicated()]]
        result.errors.append(Issue(code=IssueCode.DUPLICATE_COLUMNS,
                                   message="Column names must be unique. Duplicates: " + ", ".join(duplicates) + "."))
    if not result.errors:
        for message in generate_data_quality_messages(data):
            if message.startswith("No evident data quality problems emerged"):
                result.information.append(message)
            else:
                result.warnings.append(Issue(code=IssueCode.DATA_QUALITY, message=message))
    return result


def numeric_summary_checks(data: pd.DataFrame) -> ValidationResult:
    numeric = data.select_dtypes(include=np.number)
    if numeric.empty:
        return ValidationResult(errors=[Issue(code=IssueCode.NO_NUMERIC_COLUMNS,
                                              message="The dataset contains no numeric columns.")])
    usable = numeric.replace([np.inf, -np.inf], np.nan).notna().any()
    if not usable.any():
        return ValidationResult(errors=[Issue(code=IssueCode.NO_NUMERIC_COLUMNS,
                                              message="The numeric columns contain no usable finite observations.")])
    result = ValidationResult()
    unusable = usable.index[~usable].astype(str).tolist()
    if unusable:
        result.warnings.append(Issue(code=IssueCode.DATA_QUALITY,
                                     message="Numeric columns without finite values: " + ", ".join(unusable) + "."))
    return result


def check_dataset_contract(capability: Capability, data: pd.DataFrame | None) -> ValidationResult:
    result = validate_dataset_structure(data)
    if not result.valid:
        return result
    if len(data) < capability.dataset_contract.min_rows:
        result.errors.append(Issue(code=IssueCode.TOO_FEW_ROWS,
                                   message=f"The dataset requires at least {capability.dataset_contract.min_rows} rows; available: {len(data)}."))
    if capability.dataset_checks:
        checks = capability.dataset_checks(data)
        result.errors.extend(checks.errors)
        result.warnings.extend(checks.warnings)
    return result


@dataclass
class ParameterResolution:
    approved: dict[str, Any] = field(default_factory=dict)
    collected: dict[str, Any] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.issues and not self.missing_fields


def numeric_values(data: pd.DataFrame, column: str) -> pd.Series:
    """Finite numeric observations of one column after coercion (missing/non-numeric/infinite excluded)."""
    return pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().astype(float)


MAX_LEVEL_PREVIEW = 20


def _level_equal(level: Any, value: Any) -> bool:
    if isinstance(value, bool):
        return isinstance(level, (bool, np.bool_)) and bool(level) == value
    if isinstance(value, (int, float)):
        return (isinstance(level, (int, float, np.integer, np.floating)) and not isinstance(level, (bool, np.bool_))
                and float(level) == float(value))
    if isinstance(value, str):
        return isinstance(level, str) and level == value
    return False


def match_level(series: pd.Series, value: Any) -> Any:
    """The actual typed level of `series` equal to `value`, or None. Never coerces strings to numbers."""
    for level in series.dropna().unique():
        if _level_equal(level, value):
            return level.item() if hasattr(level, "item") else level
    return None


def level_preview(series: pd.Series) -> list[str]:
    return [str(level) for level in series.dropna().unique()[:MAX_LEVEL_PREVIEW]]


def _within(spec: ParameterSpec, number: float) -> bool:
    if spec.minimum is not None and (number <= spec.minimum if spec.exclusive_minimum else number < spec.minimum):
        return False
    return spec.maximum is None or number <= spec.maximum


def _plain_level(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return bool(np.isfinite(value))
    return type(value) is int or (type(value) is str and bool(value.strip()) and len(value) <= 40)


def _resolve_factors(spec: ParameterSpec, value: Any, invalid: Issue) -> tuple[Any, list[Issue]]:
    if not isinstance(value, list) or not value:
        return None, [invalid]
    if len(value) < spec.min_items or (spec.max_items and len(value) > spec.max_items):
        return None, [invalid]
    factors, names = [], set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"name", "low", "high"}:
            return None, [invalid]
        name, low, high = item["name"], item["low"], item["high"]
        if not isinstance(name, str) or not (_plain_level(name) and _plain_level(low) and _plain_level(high)):
            return None, [invalid]
        name = name.strip()
        if name in names or str(low).strip() == str(high).strip():
            return None, [Issue(code=IssueCode.INVALID_PARAMETER, field=spec.name,
                                message="Factors must have unique names and two different levels.")]
        names.add(name)
        factors.append({"name": name, "low": low, "high": high})
    return factors, []


def _resolve_table(spec: ParameterSpec, value: Any, tables: Any, syntax_only: bool,
                   invalid: Issue) -> tuple[Any, list[Issue]]:
    if syntax_only:
        return (value, []) if isinstance(value, str) and value.strip() else (None, [invalid])
    entries = tables.of_kind(spec.table_kind) if tables is not None else []
    label = spec.table_kind or "structured"
    if value is None:
        if len(entries) == 1:
            return entries[0].ref, []
        if not entries:
            return None, [Issue(
                code=IssueCode.NO_TABLE, field=spec.name,
                message=f"A structured “{label}” table provided by the user is needed: import it or fill it in "
                        "from the assistant's “Structured data” panel.",
                details={"table_kind": spec.table_kind})]
        return None, [Issue(code=IssueCode.TABLE_AMBIGUOUS, field=spec.name,
                            message="Which structured table do you want to use?",
                            details={"candidates": [entry.ref for entry in entries]})]
    entry = tables.get(value) if tables is not None else None
    if entry is None or entry.kind != spec.table_kind:
        return None, [Issue(code=IssueCode.NO_TABLE, field=spec.name,
                            message="The specified structured table does not exist or is not of the required type.",
                            details={"table_kind": spec.table_kind, "candidates": [item.ref for item in entries]})]
    return value, []


def _resolve_scalar(spec: ParameterSpec, value: Any, data: pd.DataFrame | None, syntax_only: bool,
                    resolved: dict[str, Any] | None, invalid: Issue) -> tuple[Any, list[Issue]]:
    if type(value) not in {str, int, float, bool} or (isinstance(value, str) and not value.strip()) or (
            isinstance(value, float) and not np.isfinite(value)):
        return None, [invalid]
    if syntax_only:
        return value, []
    if data is None:
        return None, [Issue(code=IssueCode.NO_DATASET, field=spec.name, message="The level requires a dataset.")]
    column = (resolved or {}).get(spec.level_of)
    if column is None:
        return None, []
    matched = match_level(data[column], value)
    if matched is None:
        return None, [Issue(code=IssueCode.GROUP_NOT_FOUND, field=spec.name,
                            message=f"The value {value!r} is not a level of column '{column}' (the type must match).",
                            details={"available_levels": level_preview(data[column]), "column": column})]
    return matched, []


def _resolve_value(spec: ParameterSpec, value: Any, data: pd.DataFrame | None, tables: Any = None,
                   syntax_only: bool = False, resolved: dict[str, Any] | None = None
                   ) -> tuple[Any, list[Issue], list[Issue]]:
    errors = []
    warnings = []
    key = spec.name
    invalid = Issue(code=IssueCode.INVALID_PARAMETER, field=key,
                    message=f"Parameter '{key}' is not valid. {spec.description}",
                    details={"allowed": list(spec.choices)} if spec.choices else {})
    if value is None and spec.nullable:
        return None, [], []
    if spec.kind in {"number", "probability"}:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return None, [invalid], []
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None, [invalid], []
        if not np.isfinite(value) or (spec.kind == "probability" and not 0 < value < 1) or not _within(spec, value):
            return None, [invalid], []
        return value, [], []
    if spec.kind == "integer":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, [invalid], []
        if isinstance(value, float) and not (np.isfinite(value) and value.is_integer()):
            return None, [invalid], []
        value = int(value)
        return (value, [], []) if _within(spec, value) else (None, [invalid], [])
    if spec.kind == "text":
        limit = int(spec.maximum or 2000)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            return None, [invalid], []
        return value.strip(), [], []
    if spec.kind == "boolean":
        if type(value) is not bool:
            return None, [invalid], []
        if spec.must_equal is not None and value != spec.must_equal:
            return None, [Issue(code=IssueCode.CONFIRMATION_REQUIRED, field=key, message=spec.question or invalid.message)], []
        return value, [], []
    if spec.kind == "choice":
        if not isinstance(value, str) or value.lower() not in spec.choices:
            return None, [invalid], []
        return value.lower(), [], []
    if spec.kind == "choice_list":
        if (not isinstance(value, list) or not value or any(not isinstance(item, str) for item in value)
                or (spec.max_items and len(value) > spec.max_items)):
            return None, [invalid], []
        items = [item.lower() for item in value]
        if any(item not in spec.choices for item in items) or len(items) != len(set(items)):
            return None, [invalid], []
        return items, [], []
    if spec.kind == "factor_list":
        factors, issues = _resolve_factors(spec, value, invalid)
        return factors, issues, []
    if spec.kind == "table_ref":
        resolved_ref, issues = _resolve_table(spec, value, tables, syntax_only, invalid)
        return resolved_ref, issues, []
    if spec.kind == "scalar":
        level, issues = _resolve_scalar(spec, value, data, syntax_only, resolved, invalid)
        return level, issues, []
    if spec.kind == "column_list":
        if not isinstance(value, list) or any(not isinstance(col, str) or not col.strip() for col in value):
            return None, [invalid], []
        if len(value) < spec.min_items or (spec.max_items and len(value) > spec.max_items):
            return None, [invalid], []
        if len(value) != len(set(value)):
            return None, [Issue(code=IssueCode.DUPLICATE_COLUMNS, field=key,
                                message="The selected columns must be distinct.")], []
        columns = value
    else:
        if not isinstance(value, str) or not value.strip():
            return None, [invalid], []
        columns = [value]
    if syntax_only:
        return value, [], []
    if data is None:
        # References remain unvalidated until a user dataset exists.
        return None, [Issue(code=IssueCode.NO_DATASET, field=key, message="The column reference requires a dataset.")], []
    missing = [col for col in columns if col not in data.columns]
    if missing:
        return None, [Issue(code=IssueCode.MISSING_COLUMN, field=key,
                            message=f"Column '{missing[0]}' is not present in the dataset.",
                            details={"available_columns": [str(col) for col in data.columns]})], []
    if spec.kind == "numeric_column":
        valid = numeric_values(data, value)
        if len(valid) < spec.min_valid:
            errors.append(Issue(code=IssueCode.INSUFFICIENT_VALID_VALUES, field=key,
                                message=f"Column '{value}' requires at least {spec.min_valid} finite numeric observations; available: {len(valid)}."))
        excluded = len(data) - len(valid)
        if excluded:
            warnings.append(Issue(code=IssueCode.EXCLUDED_VALUES, field=key,
                                  message=f"Column '{value}' contains {excluded} missing, non-numeric or infinite values that will be excluded."))
    return value, errors, warnings


def resolve_spec_parameters(specs: tuple[ParameterSpec, ...], proposed: dict[str, Any], data: pd.DataFrame | None = None,
                            tables: Any = None) -> ParameterResolution:
    """Typed resolution of declarative parameters (shared by capabilities and application actions)."""
    result = ParameterResolution()
    values = {}
    for spec in specs:
        supplied = spec.name in proposed
        value = proposed.get(spec.name)
        missing = (value is None and (not spec.nullable or not supplied)) or (isinstance(value, str) and not value.strip())
        if missing and spec.required:
            result.missing_fields.append(spec.name)
            details: dict[str, Any] = {}
            column = values.get(spec.level_of) if spec.kind == "scalar" and spec.level_of else None
            if column is not None and data is not None and column in data.columns:
                details = {"available_levels": level_preview(data[column]), "column": column,
                           "levels": levels(data[column])}  # typed, for the buttons of the value to count
            result.issues.append(Issue(code=IssueCode.MISSING_PARAMETER, field=spec.name, message=spec.question,
                                       details=details))
            continue
        if missing and not spec.required:
            value = spec.default
        value, errors, warnings = _resolve_value(spec, value, data, tables, resolved=values)
        result.issues.extend(errors)
        result.warnings.extend(warnings)
        if not errors:
            values[spec.name] = value
            if supplied:
                result.collected[spec.name] = value
    if result.valid:
        result.approved = values
    return result


def resolve_parameters(capability: Capability, proposed: dict[str, Any], data: pd.DataFrame | None,
                       tables: Any = None) -> ParameterResolution:
    from src.agent.calendar_parts import order_errors

    result = resolve_spec_parameters(capability.parameters, proposed, data, tables)
    if result.issues or result.missing_fields:
        return result
    if data is None and capability.dataset_required:
        return result
    calendar = order_errors(capability.id, data, result.approved)
    if not capability.parameter_checks and not calendar:
        return result
    checks = capability.parameter_checks(data, result.approved) if capability.parameter_checks else ValidationResult()
    result.issues.extend([*calendar, *checks.errors])
    result.warnings.extend(checks.warnings)
    for issue in [*calendar, *checks.errors]:
        result.collected.pop(issue.field, None)
    if result.issues:
        result.approved = {}
    return result


def correlation_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    columns = arguments["columns"]
    converted = data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    complete = converted.dropna()
    errors = []
    warnings = []
    if len(complete) < 3:
        errors.append(Issue(code=IssueCode.INSUFFICIENT_VALID_VALUES, field="columns",
                            message=f"At least 3 complete numeric rows are required; available: {len(complete)}."))
    constant = [str(col) for col in columns if complete[col].nunique() < 2]
    if constant:
        errors.append(Issue(code=IssueCode.CONSTANT_COLUMN, field="columns",
                            message="Correlation is not defined for constant columns: " + ", ".join(constant) + "."))
    excluded = len(data) - len(complete)
    if excluded:
        warnings.append(Issue(code=IssueCode.EXCLUDED_ROWS, field="columns",
                              message=f"{excluded} rows will be excluded because they are incomplete or not finite in the selected columns."))
    return ValidationResult(errors=errors, warnings=warnings)


def pareto_checks(data: pd.DataFrame, arguments: dict[str, Any]) -> ValidationResult:
    category_col = arguments["category_col"]
    count_col = arguments["count_col"]
    errors = []
    warnings = []
    missing_categories = int(data[category_col].isna().sum())
    if data[category_col].notna().sum() == 0:
        errors.append(Issue(code=IssueCode.INSUFFICIENT_VALID_VALUES, field="category_col",
                            message=f"Category column '{category_col}' contains no usable values."))
    elif missing_categories and not count_col:
        warnings.append(Issue(code=IssueCode.MISSING_VALUES, field="category_col",
                              message=f"{missing_categories} missing categories will be represented as '<missing>' in the Pareto."))
    if count_col:
        converted = pd.to_numeric(data[count_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if (converted.dropna() < 0).any():
            errors.append(Issue(code=IssueCode.NEGATIVE_COUNTS, field="count_col",
                                message="The count column cannot contain negative values."))
        valid_rows = converted.notna() & data[category_col].notna()
        if float(converted[valid_rows].sum()) <= 0:
            errors.append(Issue(code=IssueCode.NON_POSITIVE_TOTAL, field="count_col",
                                message="The total of the valid counts must be positive."))
    return ValidationResult(errors=errors, warnings=warnings)


def validate_tool_result(capability: Capability, result: AgentToolResult) -> dict[str, Any]:
    """Enforce the capability's result contract; returns the JSON-safe payload or raises ValueError."""
    if result.capability_id != capability.id:
        raise ValueError("The capability of the result does not match the approved one.")
    contract = capability.result_contract
    metrics = result.key_metrics
    if any(key not in metrics for key in contract.required_metrics):
        raise ValueError("Required metric missing.")
    for key, value in metrics.items():
        if value is None and (key not in contract.nullable_metrics or not result.null_reasons.get(key)):
            raise ValueError("Unexplained null value in a metric.")
    for key, (low, high) in contract.ranges.items():
        value = metrics.get(key)
        if value is None and key in contract.nullable_metrics and result.null_reasons.get(key):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError("Metric out of range.")
    tables = result.tables_as_records
    if any(key not in tables or not tables[key] for key in contract.required_tables):
        raise ValueError("Required table missing or empty.")
    if any(key not in tables for key in contract.optional_tables):
        raise ValueError("Expected table missing.")
    for name, columns in contract.table_columns.items():
        rows = tables.get(name, [])
        if rows and any(column not in row for row in rows for column in columns):
            raise ValueError("Required column missing from a table.")
    for name, columns in contract.p_value_columns.items():
        for row in tables.get(name, []):
            for column in columns:
                value = row.get(column)
                if value is None and contract.nullable_p_columns:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                        or not 0 <= value <= 1:
                    raise ValueError("Invalid table p-value.")
    payload = result.model_dump(mode="json")
    json.dumps(payload, allow_nan=False)
    return payload


def dataset_fingerprint(data: pd.DataFrame | None, name: str = "dataset") -> str | None:
    """Local revision of a dataset: name, schema, index/order and values. None when it cannot be verified."""
    if not isinstance(data, pd.DataFrame):
        return None
    signature = {"name": name, "shape": list(data.shape), "columns": [str(col) for col in data.columns],
                 "dtypes": [str(dtype) for dtype in data.dtypes]}
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    try:
        digest.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
    except TypeError:
        try:
            digest.update(pd.util.hash_pandas_object(data.astype(str), index=True).to_numpy().tobytes())
        except Exception:
            return None
    return digest.hexdigest()
