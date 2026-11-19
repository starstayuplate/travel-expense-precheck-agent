"""把RAG工具执行结果映射为Agent任务响应。"""

from app.models.task_api import (
    AgentTaskRequest,
    AgentTaskResponse,
)
from app.models.agent_loop import AgentLoopState
from app.models.rag_tool import RagToolResult
from app.models.tool_execution import RagAskExecution


def build_agent_task_response(
    request: AgentTaskRequest,
    execution: RagAskExecution,
    base_warnings: list[str] | None = None,
) -> AgentTaskResponse:
    """保留RAG业务状态，同时统一工具失败响应。"""

    warnings = list(base_warnings or [])

    if execution.result is None:
        warnings.append(
            f"RAG工具错误：{execution.error}"
        )
        return AgentTaskResponse(
            session_id=request.session_id,
            mode=request.mode,
            business_finding="unknown",
            stop_reason="tool_failed",
            answer=None,
            citations=[],
            tool_attempts=execution.attempts,
            decision_rounds=1,
            warnings=warnings,
        )

    result = execution.result

    if result.status == "answered":
        return AgentTaskResponse(
            session_id=request.session_id,
            mode=request.mode,
            business_finding="answered",
            stop_reason="completed",
            answer=result.answer,
            citations=result.citations,
            tool_attempts=execution.attempts,
            decision_rounds=1,
            warnings=warnings,
        )

    if result.status == "refused":
        warnings.append(
            result.detail or "证据不足"
        )
        return AgentTaskResponse(
            session_id=request.session_id,
            mode=request.mode,
            business_finding="insufficient_evidence",
            stop_reason="completed",
            answer=None,
            citations=[],
            tool_attempts=execution.attempts,
            decision_rounds=1,
            warnings=warnings,
        )

    warnings.append(
        result.detail or "资料存在冲突"
    )
    return AgentTaskResponse(
        session_id=request.session_id,
        mode=request.mode,
        business_finding="conflict_needs_review",
        stop_reason="completed",
        answer=None,
        citations=result.citations,
        tool_attempts=execution.attempts,
        decision_rounds=1,
        warnings=warnings,
    )


def build_loop_task_response(
    request: AgentTaskRequest,
    state: AgentLoopState,
    base_warnings: list[str] | None = None,
    clarification_question: str | None = None,
) -> AgentTaskResponse:
    """把循环终态及最后一次 RAG 事实映射为 Web 响应。"""

    if state.stop_reason is None or state.business_finding is None:
        raise ValueError("循环尚未产生可返回的终态")

    warnings = list(base_warnings or [])
    answer: str | None = None
    rag_result: RagToolResult | None = None

    for observation in reversed(state.observations):
        if isinstance(observation.result, RagToolResult):
            rag_result = observation.result
            break

    if rag_result is not None:
        if rag_result.status == "answered":
            answer = rag_result.answer
        elif rag_result.status == "refused":
            warnings.append(
                rag_result.detail or "证据不足"
            )
        else:
            warnings.append(
                rag_result.detail or "资料存在冲突"
            )
    elif state.observations:
        error = state.observations[-1].error
        if error is not None:
            prefix = (
                "Agent动作错误"
                if state.observations[-1].attempts == 0
                else "RAG工具错误"
            )
            warnings.append(f"{prefix}：{error}")

    if state.stop_reason in {
        "step_limit",
        "decision_limit",
        "timeout",
    }:
        warnings.append(
            f"Agent受控停止：{state.stop_reason}"
        )

    return AgentTaskResponse(
        session_id=request.session_id,
        mode=request.mode,
        business_finding=state.business_finding,
        stop_reason=state.stop_reason,
        answer=answer,
        clarification_question=clarification_question,
        citations=state.citations,
        tool_attempts=state.tool_attempts,
        decision_rounds=state.decision_rounds,
        warnings=warnings,
        trace_events=state.trace_events,
    )
