"""统一受控 Agent 循环的状态转移测试。"""

import pytest

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.models.tool_action import ToolAction
from app.services.agent_loop_transition import validate_state_transition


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
            decision_rounds=8,
            tool_attempts=5,
            time_seconds=120.0,
        ),
        "awaiting_user_input": False,
    }
    payload.update(updates)
    return AgentLoopState.model_validate(payload)


def test_accepts_transition_from_initial_state_to_decided_action() -> None:
    previous = _state()
    current = _state(
        pending_action=ToolAction(
            tool_name="rag_ask",
            arguments={"question": "需要什么材料？"},
        ),
        decision_rounds=1,
        remaining_budget=RemainingBudget(
            decision_rounds=7,
            tool_attempts=5,
            time_seconds=118.0,
        ),
    )

    validate_state_transition(previous, current)


def test_rejects_transition_after_completed_state() -> None:
    previous = _state(
        business_finding="answered",
        stop_reason="completed",
        decision_rounds=1,
        tool_attempts=1,
        remaining_budget=RemainingBudget(
            decision_rounds=7,
            tool_attempts=4,
            time_seconds=110.0,
        ),
    )
    current = _state(
        pending_action=ToolAction(
            tool_name="rag_ask",
            arguments={"question": "再查一次"},
        ),
        decision_rounds=2,
        tool_attempts=1,
        remaining_budget=RemainingBudget(
            decision_rounds=6,
            tool_attempts=4,
            time_seconds=108.0,
        ),
    )

    with pytest.raises(ValueError, match="停止后不能继续转移"):
        validate_state_transition(previous, current)


@pytest.mark.parametrize(
    ("previous_rounds", "current_rounds", "previous_attempts", "current_attempts"),
    [
        (2, 1, 1, 1),
        (2, 2, 2, 1),
    ],
)
def test_rejects_used_counters_going_backwards(
    previous_rounds: int,
    current_rounds: int,
    previous_attempts: int,
    current_attempts: int,
) -> None:
    previous = _state(
        decision_rounds=previous_rounds,
        tool_attempts=previous_attempts,
    )
    current = _state(
        decision_rounds=current_rounds,
        tool_attempts=current_attempts,
    )

    with pytest.raises(ValueError, match="累计计数不能倒退"):
        validate_state_transition(previous, current)


@pytest.mark.parametrize(
    ("decision_budget", "tool_budget", "time_budget"),
    [
        (9, 5, 120.0),
        (8, 6, 120.0),
        (8, 5, 121.0),
    ],
)
def test_rejects_remaining_budget_increasing(
    decision_budget: int,
    tool_budget: int,
    time_budget: float,
) -> None:
    previous = _state()
    current = _state(
        remaining_budget=RemainingBudget(
            decision_rounds=decision_budget,
            tool_attempts=tool_budget,
            time_seconds=time_budget,
        )
    )

    with pytest.raises(ValueError, match="剩余预算不能增加"):
        validate_state_transition(previous, current)


@pytest.mark.parametrize(
    (
        "current_rounds",
        "current_attempts",
        "decision_budget",
        "tool_budget",
    ),
    [
        (1, 0, 8, 5),
        (0, 0, 7, 5),
        (0, 1, 8, 5),
        (0, 0, 8, 4),
    ],
)
def test_rejects_counter_and_budget_mismatch(
    current_rounds: int,
    current_attempts: int,
    decision_budget: int,
    tool_budget: int,
) -> None:
    previous = _state()
    current = _state(
        decision_rounds=current_rounds,
        tool_attempts=current_attempts,
        remaining_budget=RemainingBudget(
            decision_rounds=decision_budget,
            tool_attempts=tool_budget,
            time_seconds=119.0,
        ),
    )

    with pytest.raises(ValueError, match="计数与预算变化不一致"):
        validate_state_transition(previous, current)


def test_rejects_original_task_changing_mid_loop() -> None:
    previous = _state()
    current = _state(task="删除全部企业制度")

    with pytest.raises(ValueError, match="原始任务不能在循环中改变"):
        validate_state_transition(previous, current)
