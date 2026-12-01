from __future__ import annotations

import logging

from src.agent.actions import ACTION_REGISTRY, ActionContext, ActionRefused
from src.agent.schemas import Issue, IssueCode, WorkflowStatus
from src.agent.state import AgentState, failure, trace_step
from src.agent.validation import resolve_spec_parameters


def execute_action_node(state: AgentState, ctx: ActionContext) -> AgentState:
    """Run one whitelisted application action: registered id, typed arguments, controlled failure. Whether the user
    asked for it is checked before, by the chat (the user's words quoted from the current message, or a button)."""
    action = ACTION_REGISTRY.get(state.get("action_id"))
    if action is None:
        return failure("execute_action", IssueCode.UNKNOWN_ACTION,
                       "The requested action is not among the available actions. No action was performed.")
    proposed = state.get("action_arguments") or {}
    resolution = resolve_spec_parameters(action.parameters, proposed if isinstance(proposed, dict) else {}, ctx.data)
    if not resolution.valid:
        issues = [issue.model_copy(update={"code": IssueCode.INVALID_ACTION}).model_dump(mode="json")
                  for issue in resolution.issues]
        return {"status": WorkflowStatus.NEEDS_USER_INPUT, "validation_errors": issues,
                "trace": trace_step("execute_action", "invalid_arguments", WorkflowStatus.NEEDS_USER_INPUT,
                                    action_id=action.id)}
    try:
        result = action.executor(ctx, resolution.approved)
    except ActionRefused as exc:
        return {"status": WorkflowStatus.NEEDS_USER_INPUT,
                "validation_errors": [Issue(code=IssueCode.INVALID_ACTION, message=str(exc)).model_dump(mode="json")],
                "trace": trace_step("execute_action", "refused", WorkflowStatus.NEEDS_USER_INPUT, action_id=action.id)}
    except Exception as exc:
        logging.getLogger("sixsigma.agent").exception("Action failed: %s", action.id)
        return failure("execute_action", IssueCode.EXECUTION_ERROR,
                       "The action was not completed because of a controlled internal error.", error_type=type(exc).__name__)
    return {"status": WorkflowStatus.OK, "action_result": {key: value for key, value in result.items() if key != "message"},
            "final_response": result["message"],
            "trace": trace_step("execute_action", "executed", action_id=action.id)}
