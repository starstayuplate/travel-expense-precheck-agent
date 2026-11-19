"""只允许从等待用户的安全边界恢复任务。"""

from app.models.agent_loop import AgentLoopState
from app.models.agent_trace import AgentTraceEvent


def validate_resume_transition(
    waiting: AgentLoopState,
    resumed: AgentLoopState,
) -> None:
    """恢复不是普通循环转移，因此使用一套更窄的专用校验。"""

    if (
        waiting.stop_reason != "awaiting_user_input"
        or not waiting.awaiting_user_input
    ):
        raise ValueError("只有等待用户的任务可以恢复")
    if resumed.stop_reason is not None or resumed.awaiting_user_input:
        raise ValueError("恢复后必须回到可运行状态")
    if resumed.business_finding is not None:
        raise ValueError("恢复后必须清除旧的未决结论")
    if resumed.pending_action is not None:
        raise ValueError("恢复时不能夹带待执行动作")
    if resumed.task != waiting.task:
        raise ValueError("恢复不能改写原始任务")
    if (
        resumed.decision_rounds != waiting.decision_rounds
        or resumed.tool_attempts != waiting.tool_attempts
        or resumed.remaining_budget != waiting.remaining_budget
    ):
        raise ValueError("恢复不能重置累计计数或剩余预算")
    if (
        resumed.observations != waiting.observations
        or resumed.citations != waiting.citations
        or resumed.allowed_document_ids != waiting.allowed_document_ids
    ):
        raise ValueError("恢复不能丢失已有工具事实")
    if resumed.pending_user_fields:
        raise ValueError("恢复后待补充字段必须清空")
    if resumed.trace_events[: len(waiting.trace_events)] != waiting.trace_events:
        raise ValueError("恢复不能修改已有Trace")
    if len(resumed.trace_events) != len(waiting.trace_events) + 1:
        raise ValueError("恢复必须且只能追加一个安全Trace事件")
    event = resumed.trace_events[-1]
    if event.event_type != "task_resumed" or event.outcome != "resumed":
        raise ValueError("恢复Trace事件非法")


def resume_awaiting_state(
    state: AgentLoopState,
    user_input: str,
) -> AgentLoopState:
    """合入用户补充；暂停期间不扣单调时长预算。"""

    supplement = user_input.strip()
    if not supplement:
        raise ValueError("用户补充不能为空")
    if len(supplement) > 2000:
        raise ValueError("用户补充不能超过2000字符")
    if state.stop_reason != "awaiting_user_input":
        raise ValueError("当前任务不在等待用户状态")

    pending_fields = state.pending_user_fields
    payload = state.model_dump()
    payload["context"] = [*state.context, f"用户补充：{supplement}"]
    if pending_fields == ("指代对象",):
        resolved_task = supplement
    else:
        constraints = (*state.task_constraints, supplement)
        resolved_task = (
            f"原始问题：{state.task}\n"
            f"用户已确认条件：{'；'.join(constraints)}"
        )
        payload["task_constraints"] = constraints
    payload["resolved_task"] = resolved_task
    payload["pending_action"] = None
    payload["business_finding"] = None
    payload["stop_reason"] = None
    payload["awaiting_user_input"] = False
    payload["pending_user_fields"] = ()
    if state.context_summary is not None:
        payload["context_summary"]["pending_user_fields"] = ()

    payload["trace_events"] = [
        *state.trace_events,
        AgentTraceEvent(
            sequence=len(state.trace_events) + 1,
            event_type="task_resumed",
            outcome="resumed",
            duration_ms=0,
            decision_rounds=state.decision_rounds,
            tool_attempts=state.tool_attempts,
            remaining_time_seconds=(
                state.remaining_budget.time_seconds
            ),
        ),
    ]
    resumed = AgentLoopState.model_validate(payload)
    validate_resume_transition(state, resumed)
    return resumed
