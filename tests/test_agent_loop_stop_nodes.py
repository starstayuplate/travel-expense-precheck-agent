"""统一受控循环的停止与等待节点测试。"""

import asyncio
from copy import deepcopy

import pytest

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.tool_action import ToolAction
from app.models.tool_execution import RagAskExecution
from app.services.agent_loop_nodes import (
    await_user,
    evaluate_stop,
    execute_tool,
    finish,
    model_decide,
)


def _state(**updates: object) -> AgentLoopState:
    payload: dict[str, object] = {
        "task": "核查晚餐报销材料",
        "context": [],
        "pending_action": None,
        "observations": [],
        "citations": [],
        "business_finding": None,
        "stop_reason": None,
        "decision_rounds": 0,
        "tool_attempts": 0,
        "remaining_budget": RemainingBudget(
            decision_rounds=2,
            tool_attempts=2,
            time_seconds=60.0,
        ),
        "awaiting_user_input": False,
    }
    payload.update(updates)
    return AgentLoopState.model_validate(payload)


def test_evaluate_stop_prioritizes_missing_user_fields() -> None:
    state = _state(
        remaining_budget=RemainingBudget(
            decision_rounds=0,
            tool_attempts=2,
            time_seconds=60.0,
        )
    )

    result = evaluate_stop(
        state,
        task_complete=False,
        missing_user_fields=["审批状态"],
    )

    assert result == "awaiting_user_input"


def test_evaluate_stop_prioritizes_completed_task_over_tool_limit() -> None:
    state = _state(
        remaining_budget=RemainingBudget(
            decision_rounds=1,
            tool_attempts=0,
            time_seconds=60.0,
        )
    )

    assert evaluate_stop(state, task_complete=True) == "completed"


@pytest.mark.parametrize(
    ("remaining_budget", "expected_reason"),
    [
        (RemainingBudget(decision_rounds=1, tool_attempts=1, time_seconds=0), "timeout"),
        (RemainingBudget(decision_rounds=0, tool_attempts=1, time_seconds=60), "decision_limit"),
        (RemainingBudget(decision_rounds=1, tool_attempts=0, time_seconds=60), "step_limit"),
    ],
)
def test_evaluate_stop_maps_exhausted_budgets(
    remaining_budget: RemainingBudget,
    expected_reason: str,
) -> None:
    state = _state(remaining_budget=remaining_budget)

    assert evaluate_stop(
        state,
        task_complete=False,
    ) == expected_reason


def test_evaluate_stop_returns_none_when_loop_can_continue() -> None:
    state = _state()
    original = deepcopy(state)

    assert evaluate_stop(state, task_complete=False) is None
    assert state == original


def test_evaluate_stop_rejects_unrecorded_pending_action() -> None:
    state = _state(
        pending_action=ToolAction(
            tool_name="list_documents",
            arguments={},
        )
    )

    with pytest.raises(ValueError, match="待执行动作"):
        evaluate_stop(state, task_complete=False)


def test_finish_commits_terminal_state_without_charging_budget() -> None:
    state = _state(decision_rounds=1, tool_attempts=1)
    original = deepcopy(state)

    current = finish(
        state,
        business_finding="answered",
        stop_reason="completed",
    )

    assert current.business_finding == "answered"
    assert current.stop_reason == "completed"
    assert current.awaiting_user_input is False
    assert current.decision_rounds == 1
    assert current.tool_attempts == 1
    assert current.remaining_budget == state.remaining_budget
    assert state == original


def test_await_user_commits_consistent_waiting_state() -> None:
    state = _state(decision_rounds=1, tool_attempts=1)
    original = deepcopy(state)

    current = await_user(state)

    assert current.business_finding == "unresolved"
    assert current.stop_reason == "awaiting_user_input"
    assert current.awaiting_user_input is True
    assert current.decision_rounds == 1
    assert current.tool_attempts == 1
    assert current.remaining_budget == state.remaining_budget
    assert state == original


def test_finish_rejects_waiting_reason() -> None:
    with pytest.raises(ValueError, match="await_user"):
        finish(
            _state(),
            business_finding="unresolved",
            stop_reason="awaiting_user_input",
        )


def test_stopped_state_cannot_call_model_or_tool() -> None:
    stopped = await_user(_state())
    model_was_called = False
    runner_was_called = False

    def fake_decide(context: object) -> ToolAction:
        nonlocal model_was_called
        model_was_called = True
        raise AssertionError("等待用户时不应调用模型")

    async def fake_run_tool(
        action: ToolAction,
        remaining_attempts: int,
    ) -> RagAskExecution:
        nonlocal runner_was_called
        runner_was_called = True
        raise AssertionError("等待用户时不应调用工具")

    with pytest.raises(ValueError, match="已经停止"):
        model_decide(stopped, fake_decide)

    with pytest.raises(ValueError, match="已经停止"):
        asyncio.run(execute_tool(stopped, fake_run_tool))

    assert model_was_called is False
    assert runner_was_called is False
