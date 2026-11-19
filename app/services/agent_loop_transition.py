"""统一受控 Agent 循环的状态转移契约。"""

from app.models.agent_loop import AgentLoopState


def validate_state_transition(
    previous: AgentLoopState,
    current: AgentLoopState,
) -> None:
    """检查两个合法状态之间的变化是否合法。"""

    if previous.stop_reason is not None:
        raise ValueError("停止后不能继续转移")

    if (
        current.decision_rounds < previous.decision_rounds
        or current.tool_attempts < previous.tool_attempts
    ):
        raise ValueError("累计计数不能倒退")

    previous_budget = previous.remaining_budget
    current_budget = current.remaining_budget

    if (
        current_budget.decision_rounds
        > previous_budget.decision_rounds
        or current_budget.tool_attempts
        > previous_budget.tool_attempts
        or current_budget.time_seconds
        > previous_budget.time_seconds
    ):
        raise ValueError("剩余预算不能增加")

    decision_usage_delta = (
        current.decision_rounds
        - previous.decision_rounds
    )
    decision_budget_delta = (
        previous_budget.decision_rounds
        - current_budget.decision_rounds
    )

    tool_usage_delta = (
        current.tool_attempts
        - previous.tool_attempts
    )
    tool_budget_delta = (
        previous_budget.tool_attempts
        - current_budget.tool_attempts
    )
    if (
        decision_usage_delta != decision_budget_delta
        or tool_usage_delta != tool_budget_delta
    ):
        raise ValueError("计数与预算变化不一致")

    if current.task != previous.task:
        raise ValueError("原始任务不能在循环中改变")

    if current.resolved_task != previous.resolved_task:
        raise ValueError("解析后的可信任务只能在恢复边界设置")

    if current.task_constraints != previous.task_constraints:
        raise ValueError("任务约束不能在循环中改写")

    if (
        previous.allowed_document_ids is not None
        and current.allowed_document_ids
        != previous.allowed_document_ids
    ):
        raise ValueError("已确认的活动文档范围不能被改写")

    previous_summary = previous.context_summary
    current_summary = current.context_summary
    if previous_summary is not None and current_summary is None:
        raise ValueError("结构化摘要不能被删除")
    if previous_summary is not None and current_summary is not None:
        if (
            current_summary.compacted_context_items
            < previous_summary.compacted_context_items
            or current_summary.compacted_observations
            < previous_summary.compacted_observations
        ):
            raise ValueError("摘要中的累计压缩计数不能倒退")

    previous_trace = previous.trace_events
    current_trace = current.trace_events
    if current_trace[: len(previous_trace)] != previous_trace:
        raise ValueError("已有Trace事件不能被修改或删除")
    return None
