"""统一受控 Agent 循环的状态契约。"""

import pytest
from pydantic import ValidationError

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.tool_action import ToolAction


def test_accepts_clean_initial_state() -> None:
    """刚收到任务、尚未决策时，应允许一张干净的初始状态表。"""

    state = AgentLoopState(
        task="核查晚餐报销材料",
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding=None,
        stop_reason=None,
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=8,
            tool_attempts=5,
            time_seconds=120.0,
        ),
        awaiting_user_input=False,
    )

    assert state.task == "核查晚餐报销材料"
    assert state.pending_action is None
    assert state.observations == []
    assert state.stop_reason is None
    assert state.decision_rounds == 0
    assert state.tool_attempts == 0


def test_rejects_stopped_state_with_pending_action() -> None:
    """一旦已有停止原因，就不能再藏着一个等待执行的工具动作。"""

    with pytest.raises(ValidationError):
        AgentLoopState(
            task="核查晚餐报销材料",
            context=[],
            pending_action=ToolAction(
                tool_name="rag_ask",
                arguments={"question": "需要什么材料？"},
            ),
            observations=[],
            citations=[],
            business_finding="answered",
            stop_reason="completed",
            decision_rounds=1,
            tool_attempts=1,
            remaining_budget=RemainingBudget(
                decision_rounds=7,
                tool_attempts=4,
                time_seconds=110.0,
            ),
            awaiting_user_input=False,
        )


def test_accepts_state_waiting_for_user_input() -> None:
    """等待用户时应暂停循环，并保留未使用的恢复预算。"""

    state = AgentLoopState(
        task="核查差旅报销标准",
        context=["缺少出差城市"],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding="unresolved",
        stop_reason="awaiting_user_input",
        decision_rounds=1,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=7,
            tool_attempts=5,
            time_seconds=115.0,
        ),
        awaiting_user_input=True,
    )

    assert state.awaiting_user_input is True
    assert state.stop_reason == "awaiting_user_input"
    assert state.pending_action is None
    assert state.remaining_budget.tool_attempts == 5


@pytest.mark.parametrize(
    ("stop_reason", "awaiting_user_input"),
    [
        ("awaiting_user_input", False),
        (None, True),
    ],
)
def test_rejects_inconsistent_user_waiting_fields(
    stop_reason: str | None,
    awaiting_user_input: bool,
) -> None:
    """暂停原因和布尔标记必须始终表达同一件事。"""

    with pytest.raises(ValidationError):
        AgentLoopState(
            task="核查差旅报销标准",
            context=["缺少出差城市"],
            pending_action=None,
            observations=[],
            citations=[],
            business_finding="unresolved",
            stop_reason=stop_reason,
            decision_rounds=1,
            tool_attempts=0,
            remaining_budget=RemainingBudget(
                decision_rounds=7,
                tool_attempts=5,
                time_seconds=115.0,
            ),
            awaiting_user_input=awaiting_user_input,
        )
