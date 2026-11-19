"""统一受控Agent循环控制器与V2.4安全Trace。"""

from collections.abc import Callable
from time import monotonic

from app.models.agent_loop import AgentLoopState, BusinessFinding
from app.models.agent_decision import ContextBudgetPolicy
from app.models.agent_loop_control import ObservationEvaluation
from app.models.agent_trace import (
    AgentTraceEvent,
    TraceEventType,
    TraceOutcome,
)
from app.models.evaluation import StopReason
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.models.rag_tool import Citation, RagToolResult
from app.services.agent_loop_nodes import (
    DecisionProvider,
    ToolRunner,
    await_user,
    evaluate_stop,
    execute_tool,
    finish,
    guard_action,
    model_decide_async,
    record_observation,
)
from app.services.agent_loop_transition import (
    validate_state_transition,
)
from app.services.context_budget import (
    DEFAULT_CONTEXT_BUDGET_POLICY,
    TokenCounter,
    estimate_tokens,
)
from app.services.context_summary import (
    ContextCompactionPolicy,
    DEFAULT_COMPACTION_POLICY,
    compact_loop_state,
)


MonotonicClock = Callable[[], float]
_SAFE_TOOL_NAMES = {
    "list_documents",
    "list_document_metadata",
    "rag_ask",
}


def _safe_tool_name(action: ToolAction) -> str:
    if action.tool_name in _SAFE_TOOL_NAMES:
        return action.tool_name
    return "unapproved_tool"


def _duration_ms(started_at: float, ended_at: float) -> float:
    if ended_at < started_at:
        raise ValueError("单调时钟不能倒退")
    return round((ended_at - started_at) * 1000, 3)


def _sync_time_budget(
    state: AgentLoopState,
    *,
    loop_started_at: float,
    initial_time_budget: float,
    now: float,
) -> AgentLoopState:
    """用循环真实墙钟耗时重新计算剩余总时长。"""

    if now < loop_started_at:
        raise ValueError("单调时钟不能早于循环开始时间")

    remaining = max(
        0.0,
        initial_time_budget - (now - loop_started_at),
    )
    remaining = round(remaining, 6)
    if remaining == state.remaining_budget.time_seconds:
        return state

    payload = state.model_dump()
    payload["remaining_budget"]["time_seconds"] = remaining
    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def _append_trace(
    state: AgentLoopState,
    *,
    event_type: TraceEventType,
    outcome: TraceOutcome,
    duration_ms: float = 0.0,
    action: ToolAction | None = None,
    attempts: int = 0,
) -> AgentLoopState:
    """只追加白名单Trace字段，不接收任意配置或正文。"""

    payload = state.model_dump()
    event = AgentTraceEvent(
        sequence=len(state.trace_events) + 1,
        event_type=event_type,
        outcome=outcome,
        duration_ms=duration_ms,
        tool_name=(
            _safe_tool_name(action)
            if action is not None
            else None
        ),
        attempts=attempts,
        decision_rounds=state.decision_rounds,
        tool_attempts=state.tool_attempts,
        remaining_time_seconds=(
            state.remaining_budget.time_seconds
        ),
    )
    payload["trace_events"] = [
        *state.trace_events,
        event,
    ]
    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def _discard_unexecuted_action(
    state: AgentLoopState,
) -> AgentLoopState:
    """总时长耗尽时丢弃尚未跨过工具边界的候选动作。"""

    if state.pending_action is None:
        return state

    payload = state.model_dump()
    payload["pending_action"] = None
    current = AgentLoopState.model_validate(payload)
    validate_state_transition(state, current)
    return current


def _stop_with_trace(
    state: AgentLoopState,
    *,
    business_finding: BusinessFinding,
    stop_reason: StopReason,
    citations: list[Citation] | None = None,
) -> AgentLoopState:
    traced = _append_trace(
        state,
        event_type="loop_stopped",
        outcome=stop_reason,
    )
    if stop_reason == "awaiting_user_input":
        return await_user(traced)
    return finish(
        traced,
        business_finding=business_finding,
        stop_reason=stop_reason,
        citations=citations,
    )


def classify_observation(
    observation: ToolObservation,
) -> ObservationEvaluation:
    """把工具事实映射为循环的业务结论和停止原因。"""

    if observation.error == "invalid_arguments":
        return ObservationEvaluation(
            business_finding=None,
            stop_reason=None,
        )

    if observation.error == "permission_denied":
        return ObservationEvaluation(
            business_finding="unknown",
            stop_reason="permission_denied",
        )

    if observation.error == "timeout":
        return ObservationEvaluation(
            business_finding="unknown",
            stop_reason="timeout",
        )

    if observation.error is not None:
        return ObservationEvaluation(
            business_finding="unknown",
            stop_reason="tool_failed",
        )

    result = observation.result

    # 文档清单和元数据清单只是中间材料，
    # 得到它们以后还需要让模型继续决策。
    if not isinstance(result, RagToolResult):
        return ObservationEvaluation(
            business_finding=None,
            stop_reason=None,
        )

    if result.status == "answered":
        return ObservationEvaluation(
            business_finding="answered",
            stop_reason="completed",
            citations=tuple(result.citations),
        )

    if result.status == "refused":
        return ObservationEvaluation(
            business_finding="insufficient_evidence",
            stop_reason="completed",
        )

    return ObservationEvaluation(
        business_finding="conflict_needs_review",
        stop_reason="completed",
        citations=tuple(result.citations),
    )


async def run_controlled_loop(
    state: AgentLoopState,
    decide: DecisionProvider,
    run_tool: ToolRunner,
    *,
    missing_user_fields: list[str] | None = None,
    clock: MonotonicClock = monotonic,
    context_policy: ContextBudgetPolicy = (
        DEFAULT_CONTEXT_BUDGET_POLICY
    ),
    token_counter: TokenCounter = estimate_tokens,
    compaction_policy: ContextCompactionPolicy = (
        DEFAULT_COMPACTION_POLICY
    ),
) -> AgentLoopState:
    """运行有界循环，并按真实墙钟动态结算总时长。"""

    current = state
    if missing_user_fields:
        payload = current.model_dump()
        payload["pending_user_fields"] = tuple(
            dict.fromkeys(missing_user_fields)
        )
        updated = AgentLoopState.model_validate(payload)
        validate_state_transition(current, updated)
        current = updated
    initial_time_budget = state.remaining_budget.time_seconds
    loop_started_at = clock()

    while True:
        current = _sync_time_budget(
            current,
            loop_started_at=loop_started_at,
            initial_time_budget=initial_time_budget,
            now=clock(),
        )
        current = compact_loop_state(
            current,
            policy=compaction_policy,
        )
        stop_reason = evaluate_stop(
            current,
            task_complete=False,
            missing_user_fields=missing_user_fields,
        )

        if stop_reason == "awaiting_user_input":
            return _stop_with_trace(
                current,
                business_finding="unresolved",
                stop_reason=stop_reason,
            )

        if stop_reason is not None:
            return _stop_with_trace(
                current,
                business_finding=(
                    current.business_finding
                    or "unresolved"
                ),
                stop_reason=stop_reason,
            )

        phase_started_at = clock()
        decided = await model_decide_async(
            current,
            decide,
            context_policy=context_policy,
            token_counter=token_counter,
        )
        phase_ended_at = clock()
        decided = _sync_time_budget(
            decided,
            loop_started_at=loop_started_at,
            initial_time_budget=initial_time_budget,
            now=phase_ended_at,
        )
        action = decided.pending_action
        if action is None:
            raise RuntimeError("模型决策后缺少候选动作")
        decided = _append_trace(
            decided,
            event_type="model_decision",
            outcome="proposed",
            duration_ms=_duration_ms(
                phase_started_at,
                phase_ended_at,
            ),
            action=action,
        )

        if decided.remaining_budget.time_seconds == 0:
            decided = _discard_unexecuted_action(decided)
            return _stop_with_trace(
                decided,
                business_finding="unresolved",
                stop_reason="timeout",
            )

        phase_started_at = clock()
        allowed, guard_error = guard_action(decided)
        phase_ended_at = clock()
        decided = _sync_time_budget(
            decided,
            loop_started_at=loop_started_at,
            initial_time_budget=initial_time_budget,
            now=phase_ended_at,
        )
        if allowed:
            guard_outcome: TraceOutcome = "allowed"
        elif guard_error in {
            "invalid_arguments",
            "permission_denied",
        }:
            guard_outcome = guard_error
        else:
            raise RuntimeError(
                f"控制器发现意外守卫结果：{guard_error}"
            )
        decided = _append_trace(
            decided,
            event_type="action_guard",
            outcome=guard_outcome,
            duration_ms=_duration_ms(
                phase_started_at,
                phase_ended_at,
            ),
            action=action,
        )

        if decided.remaining_budget.time_seconds == 0:
            decided = _discard_unexecuted_action(decided)
            return _stop_with_trace(
                decided,
                business_finding="unresolved",
                stop_reason="timeout",
            )

        phase_started_at = clock()
        observation = await execute_tool(
            decided,
            run_tool,
        )
        phase_ended_at = clock()
        decided = _sync_time_budget(
            decided,
            loop_started_at=loop_started_at,
            initial_time_budget=initial_time_budget,
            now=phase_ended_at,
        )
        execution_outcome: TraceOutcome
        if not allowed:
            execution_outcome = "not_executed"
        elif observation.error is not None:
            execution_outcome = observation.error
        else:
            execution_outcome = "succeeded"
        decided = _append_trace(
            decided,
            event_type="tool_execution",
            outcome=execution_outcome,
            duration_ms=_duration_ms(
                phase_started_at,
                phase_ended_at,
            ),
            action=action,
            attempts=observation.attempts,
        )

        phase_started_at = clock()
        current = record_observation(
            decided,
            observation,
        )
        phase_ended_at = clock()
        current = _sync_time_budget(
            current,
            loop_started_at=loop_started_at,
            initial_time_budget=initial_time_budget,
            now=phase_ended_at,
        )
        current = _append_trace(
            current,
            event_type="observation_recorded",
            outcome=(observation.error or "recorded"),
            duration_ms=_duration_ms(
                phase_started_at,
                phase_ended_at,
            ),
            action=action,
        )

        if current.remaining_budget.time_seconds == 0:
            return _stop_with_trace(
                current,
                business_finding="unknown",
                stop_reason="timeout",
            )

        evaluation = classify_observation(observation)

        if evaluation.stop_reason is None:
            continue

        if evaluation.business_finding is None:
            raise RuntimeError(
                "停止结果缺少业务结论"
            )

        return _stop_with_trace(
            current,
            business_finding=evaluation.business_finding,
            stop_reason=evaluation.stop_reason,
            citations=list(evaluation.citations),
        )
