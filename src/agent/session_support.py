"""Session helpers of the assistant page, written against a plain mapping so they can be tested without Streamlit."""
from __future__ import annotations

import hashlib
import io
import json
from collections.abc import MutableMapping
from datetime import datetime
from typing import Any

import pandas as pd

from src.agent.actions import ActionPorts
from src.agent import summary_table
from src.agent.analysis_knowledge import OPERATION_REGISTRY
from src.agent.artifacts import ArtifactStore
from src.agent.checks_tables import cause_effect_table_checks, doe_table_checks, fmea_table_checks
from src.agent.evidence import EvidenceStore
from src.agent.structured_inputs import StructuredInputStore, TableEntry, table_revision
from src.agent.validation import dataset_fingerprint


TABLE_CHECKS = {"cause_effect": cause_effect_table_checks, "fmea": fmea_table_checks, "doe": doe_table_checks}


def init_session(state: MutableMapping[str, Any]) -> None:
    state.setdefault("agent_messages", [])
    state.setdefault("agent_trace", [])
    state.setdefault("agent_plan", None)
    state.setdefault("agent_prepared", None)
    state.setdefault("agent_ui_hint", None)
    state.setdefault("agent_dataset_signature", None)
    state.setdefault("agent_diagnostic", None)
    if "agent_evidence" not in state:
        state["agent_evidence"] = EvidenceStore()
    if "agent_artifacts" not in state:
        state["agent_artifacts"] = ArtifactStore()
    if "agent_tables" not in state:
        state["agent_tables"] = StructuredInputStore()


def sync_dataset(state: MutableMapping[str, Any], data: pd.DataFrame | None, name: str | None) -> bool:
    """Invalidate everything derived from a dataset that has been replaced (evidence, artifacts, the prepared copy);
    the conversation drops its own proposals on the next turn. Returns True when a replacement was detected. Never runs
    an analysis."""
    signature = dataset_fingerprint(data, name or "dataset") if data is not None else None
    summary_table.drop_stale(state.get("agent_tables"), data, name or "dataset")  # made from another dataset
    previous = state.get("agent_dataset_signature")
    state["agent_dataset_signature"] = signature
    if previous is None or previous == signature:
        return False
    state["agent_plan"] = None
    state["agent_evidence"].invalidate_dataset(signature)  # only what depends on the replaced dataset goes
    state["agent_artifacts"].retain(signature, state["agent_tables"].revisions())
    state["agent_prepared"] = None
    return True


def clear_conversation(state: MutableMapping[str, Any]) -> None:
    """Explicit user action: conversation, pending proposals, validated evidence and local result artifacts."""
    state["agent_messages"] = []
    state["agent_trace"] = []
    state["agent_plan"] = None
    state["agent_ui_hint"] = None
    state["agent_diagnostic"] = None
    state["agent_conversation"] = None
    state["agent_evidence"].clear()
    state["agent_artifacts"].clear()


# provider failure categories of the factory mapped onto the four observable families of the diagnostics view
DIAGNOSTIC_CATEGORIES = {"configuration": "configuration", "auth": "configuration", "quota": "transport", "timeout": "transport",
                         "transport": "transport", "schema": "structured_output", "structured_output": "structured_output",
                         "contract": "contract", "unknown": "unexpected", "unexpected": "unexpected"}
DIAGNOSTIC_ERRORS = {"LLMConfigurationError", "LLMInvocationError", "ValidationError", "ValueError", "RuntimeError",
                     "TypeError", "KeyError", "OSError", "TimeoutError", "ConnectionError", "AttributeError"}


def sanitized_diagnostic(agent_state: dict[str, Any]) -> dict[str, Any] | None:
    """Stage, category and error codes of the last turn, without any input value, prompt, header, key or message text."""
    raw = agent_state.get("diagnostic")
    codes = [str(issue.get("code")) for issue in agent_state.get("validation_errors", []) if issue.get("code")]
    if raw is None and not any(code in {"CLASSIFICATION_UNAVAILABLE", "PLAN_UNAVAILABLE", "EXECUTION_ERROR",
                                        "RESULT_CONTRACT_VIOLATION", "INTERNAL_ERROR"} for code in codes):
        return None
    raw = raw or {}
    stage = raw.get("stage") or ("execution" if "EXECUTION_ERROR" in codes else
                                 "result_validation" if "RESULT_CONTRACT_VIOLATION" in codes else
                                 "plan" if "PLAN_UNAVAILABLE" in codes else "interpret")
    category = DIAGNOSTIC_CATEGORIES.get(raw.get("category") or "unexpected", "unexpected")
    error = raw.get("error")
    return {"stage": stage if stage in {"interpret", "plan", "execution", "result_validation"} else "interpret",
            "category": category, "error_type": error if error in DIAGNOSTIC_ERRORS else None, "codes": codes[:6]}


def plan_summary(agent_state: dict[str, Any]) -> dict[str, Any] | None:
    """Readable summary of the last plan for the «Piano analitico» panel."""
    plan = agent_state.get("plan")
    if plan is None:
        return None
    return {
        "support": plan.support.value,
        "goal_id": plan.goal_id,
        "steps": [{
            "step": step.step_id,
            "metodo": OPERATION_REGISTRY[step.operation].method_name,
            "esito": step.resolution.value,
            "capability": step.capability_id or "—",
            "essenziale": step.essential,
            "motivo": step.reason or "",
        } for step in plan.steps],
    }


def build_ports(state: MutableMapping[str, Any], report: Any) -> ActionPorts:
    """Ports of the whitelisted actions: report functions of the Report Builder and the shared dataset."""

    def replace_dataset(frame: pd.DataFrame) -> None:
        state["data"] = frame

    return ActionPorts(
        report_items=lambda: report.get_report_items(),
        report_add=lambda item: report.add_analysis_to_report(**item),
        report_metadata=lambda fields: report.update_report_metadata(**fields),
        report_comment=report.update_report_item_comment,
        report_move=report.move_report_item,
        report_remove=report.remove_report_item,
        report_clear=report.clear_report_state,
        report_summary_append=getattr(report, "append_executive_summary", None),  # absent from the bench's stand-in
        prepared_get=lambda: state.get("agent_prepared"),
        prepared_set=lambda frame, summary: state.__setitem__("agent_prepared", (frame, summary)),
        prepared_clear=lambda: state.__setitem__("agent_prepared", None),
        dataset_replace=replace_dataset,
    )


def dataset_csv_bytes(data: pd.DataFrame) -> bytes:
    return data.to_csv(index=False).encode("utf-8")


def plan_csv_bytes(plan: pd.DataFrame) -> bytes:
    return plan.to_csv(index=False).encode("utf-8")


def plan_xlsx_bytes(plan: pd.DataFrame, factors: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        plan.to_excel(writer, sheet_name="DOE Plan", index=False)
        factors.to_excel(writer, sheet_name="Factors", index=False)
    return buffer.getvalue()


def design_artifacts(artifacts: ArtifactStore) -> list[Any]:
    return [artifacts.get(key) for key in artifacts.ids()
            if artifacts.get(key).capability_id == "doe_full_factorial_2level_design" and artifacts.get(key).native]


def register_table(store: StructuredInputStore, kind: str, frame: pd.DataFrame, meta: dict[str, Any] | None,
                   label: str, ref: str | None = None) -> tuple[TableEntry | None, list[str]]:
    """Explicit user registration of a structured table: contract problems are returned and nothing is stored."""
    meta = meta or {}
    try:
        candidate = TableEntry(ref="candidate", kind=kind, label=label, frame=frame.copy(), meta=meta,
                               revision=table_revision(frame, meta))
        problems = [issue.message for issue in TABLE_CHECKS[kind](candidate).errors]
        if problems:
            return None, problems
        return store.add(kind, frame, meta, label=label, ref=ref), []
    except ValueError as exc:
        return None, [str(exc)]


def report_signature(report: Any) -> str:
    """What an export shows of the report: its items in order (texts, comment, result), metadata and executive summary.
    A prepared export stays downloadable only while this is unchanged."""
    items = [[item.get(key) for key in ("title", "description", "interpretation", "user_comment", "timestamp")]
             + [(item.get("metadata") or {}).get("assistant_artifact_id")] for item in report.get_report_items()]
    raw = json.dumps([items, dict(report.get_report_metadata()), report.get_executive_summary()], sort_keys=True,
                     ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def report_exports(report: Any) -> tuple[str, bytes]:
    """HTML (existing renderer, tables limited as documented there) and Excel (tables only, no figures)."""
    from src.reporting.excel_export import export_report_tables_to_excel
    from src.reporting.html_report import render_html_report

    items, metadata = report.get_report_items(), dict(report.get_report_metadata())
    metadata["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (render_html_report(items, metadata, executive_summary=report.get_executive_summary()),
            export_report_tables_to_excel(items, metadata))
