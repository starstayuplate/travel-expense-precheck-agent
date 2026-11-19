from dataclasses import dataclass, field

import pytest

from app.models.agentic_precheck_state import AgenticPrecheckState
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
    AgenticRuntimeInputError,
)
from tests.test_precheck_agentic_precheck_execution import (
    _case_data,
    _hotel_case_item,
    _initial_state,
    _selection,
)


@dataclass
class RecordingAgenticCheckpointStore:
    sessions: list[str] = field(default_factory=list)
    states: list[AgenticPrecheckState] = field(default_factory=list)

    def save(
        self,
        *,
        session_id: str,
        state: AgenticPrecheckState,
    ) -> object:
        self.sessions.append(session_id)
        self.states.append(state)
        return state


@pytest.mark.parametrize(
    ("checkpoint_store", "session_id"),
    (
        (RecordingAgenticCheckpointStore(), None),
        (None, "session-agentic-runtime"),
    ),
)
def test_checkpoint_store_and_session_must_be_configured_together(
    checkpoint_store,
    session_id,
) -> None:
    with pytest.raises(ValueError, match="必须同时提供或同时省略"):
        AgenticPrecheckExecutionKernel(
            case_data=_case_data(),
            checkpoint_store=checkpoint_store,
            session_id=session_id,
        )


def test_successful_external_action_saves_the_new_state_once() -> None:
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(),
        checkpoint_store=checkpoints,
        session_id="session-agentic-runtime",
    )
    state = _initial_state()

    step = kernel.execute_one(
        state,
        _selection(state, "lookup_policy", ("ITEM-RAIL-01",)),
    )

    assert step.action_applied is True
    assert step.tool_executed is True
    assert step.checkpoint_saved is True
    assert step.previous_state_version == 1
    assert step.state.state_version == 2
    assert checkpoints.sessions == ["session-agentic-runtime"]
    assert checkpoints.states == [step.state]


def test_successful_local_control_action_is_also_checkpointed() -> None:
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(),
        checkpoint_store=checkpoints,
        session_id="session-agentic-runtime",
    )
    state = _initial_state()

    step = kernel.execute_one(
        state,
        _selection(state, "request_user_input"),
    )

    assert step.action_applied is True
    assert step.tool_executed is False
    assert step.checkpoint_saved is True
    assert step.state.status == "awaiting_user_input"
    assert checkpoints.states == [step.state]


def test_guard_rejection_never_saves_a_checkpoint() -> None:
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(),
        checkpoint_store=checkpoints,
        session_id="session-agentic-runtime",
    )
    initial = _initial_state()
    stale = _selection(
        initial,
        "lookup_policy",
        ("ITEM-RAIL-01",),
    )
    current = kernel.execute_one(initial, stale).state
    checkpoints.states.clear()
    checkpoints.sessions.clear()

    rejected = kernel.execute_one(current, stale)

    assert rejected.guard.error == "stale_state"
    assert rejected.action_applied is False
    assert rejected.tool_executed is False
    assert rejected.checkpoint_saved is False
    assert rejected.state == current
    assert checkpoints.states == []
    assert checkpoints.sessions == []


def test_execution_error_does_not_save_a_checkpoint() -> None:
    checkpoints = RecordingAgenticCheckpointStore()
    state = _initial_state()
    mismatched_case = _case_data(
        _hotel_case_item(work_item_id="ITEM-RAIL-01")
    )
    kernel = AgenticPrecheckExecutionKernel(
        case_data=mismatched_case,
        checkpoint_store=checkpoints,
        session_id="session-agentic-runtime",
    )

    with pytest.raises(AgenticRuntimeInputError):
        kernel.execute_one(
            state,
            _selection(
                state,
                "lookup_policy",
                ("ITEM-RAIL-01",),
            ),
        )

    assert checkpoints.states == []
    assert checkpoints.sessions == []


def test_checkpointing_remains_optional_for_existing_callers() -> None:
    state = _initial_state()
    step = AgenticPrecheckExecutionKernel(
        case_data=_case_data()
    ).execute_one(
        state,
        _selection(state, "lookup_policy", ("ITEM-RAIL-01",)),
    )

    assert step.action_applied is True
    assert step.checkpoint_saved is False
