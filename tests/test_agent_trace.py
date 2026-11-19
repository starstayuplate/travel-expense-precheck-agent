"""统一 Trace、墙钟预算与脱敏边界测试。"""

import asyncio
import json

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.rag_tool import Citation, RagToolResult
from app.models.task_api import AgentTaskRequest
from app.models.tool_action import ToolAction
from app.models.tool_execution import RagAskExecution
from app.services.agent_loop_controller import run_controlled_loop
from app.services.task_result_mapper import build_loop_task_response


class ScriptedClock:
    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


class IncrementingClock:
    def __init__(self, step: float = 0.001) -> None:
        self._current = -step
        self._step = step

    def __call__(self) -> float:
        self._current += self._step
        return self._current


def _state(
    *,
    decision_budget: int = 1,
    time_budget: float = 10.0,
) -> AgentLoopState:
    return AgentLoopState(
        task="晚餐报销需要什么材料？",
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding=None,
        stop_reason=None,
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=decision_budget,
            tool_attempts=1,
            time_seconds=time_budget,
        ),
        awaiting_user_input=False,
    )


def _action(**extra_arguments: object) -> ToolAction:
    return ToolAction(
        tool_name="rag_ask",
        arguments={
            "session_id": "trace-41",
            "question": "晚餐报销需要什么材料？",
            **extra_arguments,
        },
    )


async def _answered_tool(
    action: ToolAction,
    remaining_attempts: int,
) -> RagAskExecution:
    return RagAskExecution(
        attempts=1,
        result=RagToolResult(
            status="answered",
            answer="需要加班审批记录和合规发票。",
            citations=[
                Citation(
                    evidence_rank=1,
                    document_id="doc-11",
                    source_filename="DOC-011.md",
                    page_number=None,
                    chunk_id="chunk-11",
                    snippet="申请时需提供加班审批记录和合规发票。",
                )
            ],
            detail=None,
        ),
        error=None,
    )


def test_trace_records_ordered_nodes_and_dynamic_wall_clock() -> None:
    clock = ScriptedClock(
        [
            0.0,  # 循环开始
            0.0,  # 首轮停止检查
            0.0, 0.2,  # 模型决策
            0.2, 0.25,  # 动作守卫
            0.25, 0.8,  # 工具执行
            0.8, 0.81,  # Observation入账
        ]
    )

    final_state = asyncio.run(
        run_controlled_loop(
            _state(),
            lambda context: _action(),
            _answered_tool,
            clock=clock,
        )
    )

    assert final_state.remaining_budget.time_seconds == 9.19
    assert [
        event.event_type for event in final_state.trace_events
    ] == [
        "model_decision",
        "action_guard",
        "tool_execution",
        "observation_recorded",
        "loop_stopped",
    ]
    assert [event.sequence for event in final_state.trace_events] == [1, 2, 3, 4, 5]
    assert [event.duration_ms for event in final_state.trace_events[:4]] == [200.0, 50.0, 550.0, 10.0]
    assert final_state.trace_events[-1].outcome == "completed"

    response = build_loop_task_response(
        AgentTaskRequest(
            mode="demo",
            session_id="trace-41",
            question="晚餐报销需要什么材料？",
        ),
        final_state,
    )
    assert response.trace_events == final_state.trace_events


def test_model_consuming_total_budget_stops_before_tool() -> None:
    runner_was_called = False

    async def should_not_run(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        nonlocal runner_was_called
        runner_was_called = True
        raise AssertionError("模型耗尽总时长后不能再调用工具")

    final_state = asyncio.run(
        run_controlled_loop(
            _state(time_budget=1.0),
            lambda context: _action(),
            should_not_run,
            clock=ScriptedClock([0.0, 0.0, 0.0, 1.5]),
        )
    )

    assert runner_was_called is False
    assert final_state.stop_reason == "timeout"
    assert final_state.pending_action is None
    assert final_state.remaining_budget.time_seconds == 0
    assert [event.event_type for event in final_state.trace_events] == [
        "model_decision",
        "loop_stopped",
    ]


def test_trace_never_serializes_task_arguments_or_secret_config() -> None:
    secret = "test-token-do-not-log-this-value"

    final_state = asyncio.run(
        run_controlled_loop(
            _state(decision_budget=1),
            lambda context: _action(api_key=secret),
            _answered_tool,
            clock=IncrementingClock(),
        )
    )

    serialized = json.dumps(
        [
            event.model_dump(mode="json")
            for event in final_state.trace_events
        ],
        ensure_ascii=False,
    )
    assert secret not in serialized
    assert "晚餐报销需要什么材料" not in serialized
    assert "api_key" not in serialized
    assert final_state.stop_reason == "decision_limit"
    assert final_state.trace_events[1].outcome == "invalid_arguments"
    assert final_state.trace_events[2].outcome == "not_executed"
