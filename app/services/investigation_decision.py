from app.models.tool_execution import RagAskExecution, DocumentListExecution


def decide_continuation(
    pending: list[str],
    attempts: int,
    max_attempts: int,
    terminal_tool_error: bool,
    decision_rounds: int,
    max_decision_rounds: int,
    missing_user_fields: list[str] | None = None,
) -> tuple[bool, str | None]:
    if terminal_tool_error:
        return False, "tool_failed"

    if missing_user_fields:
        return False, "awaiting_user_input"

    if not pending:
        return False, "completed"

    if attempts >= max_attempts:
        return False, "step_limit"

    if decision_rounds >= max_decision_rounds:
        return False, "decision_limit"

    return True, None

def derive_business_finding(statuses, pending) -> str:
    if "conflict" in statuses:
        return "conflict_needs_review"
    if not statuses:
        return "unknown"
    if all(status == "refused" for status in statuses):
        return "insufficient_evidence"
    if pending:
        return "unresolved"
    if "refused" in statuses:
        return "insufficient_evidence"
    return "answered"


def evaluate_progress(
    executions: list[RagAskExecution],
    pending: list[str],
    max_attempts: int,
    terminal_tool_error: bool,
    decision_rounds: int,
    max_decision_rounds: int,
    list_executions: list[DocumentListExecution] | None = None,
) -> dict:
    ask_attempts = sum(execution.attempts for execution in executions)
    list_attempts = sum(
        execution.attempts for execution in (list_executions or [])
    )
    attempts = ask_attempts + list_attempts

    statuses = []
    for execution in executions:
        if execution.result is not None:
             statuses.append(execution.result.status)
    business_finding = derive_business_finding(statuses=statuses, pending=pending)
    should_continue, stop_reason = decide_continuation(
        pending=pending,
        attempts=attempts,
        max_attempts=max_attempts,
        terminal_tool_error=terminal_tool_error,
        decision_rounds=decision_rounds,
        max_decision_rounds=max_decision_rounds,)


    return {
        "attempts": attempts,
        "business_finding": business_finding,
        "should_continue": should_continue,
        "stop_reason": stop_reason,
    }
