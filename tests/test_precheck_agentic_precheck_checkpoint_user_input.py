import pytest

from app.models.agentic_precheck_state import (
    AdjustmentConfirmationResponse,
    AgenticPrecheckState,
    PendingUserFactResponse,
    UserFactResponseItem,
)
from app.services.agentic_precheck_execution import (
    AgenticPrecheckExecutionKernel,
    AgenticRuntimeInputError,
)
from tests.test_precheck_agentic_precheck_checkpoint_execution import (
    RecordingAgenticCheckpointStore,
)
from tests.test_precheck_agentic_precheck_execution import (
    _case_data,
    _control_state,
    _hotel_case_item,
    _hotel_waiting_for_adjustment,
    _initial_state,
    _selection,
)


SESSION_ID = "session-agentic-user-input"


def _waiting_for_combined_facts():
    initial = _control_state()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(_hotel_case_item())
    )
    return kernel.execute_one(
        initial,
        _selection(initial, "request_user_input"),
    ).state


def _complete_fact_response(state: AgenticPrecheckState):
    request = state.pending_user_request
    assert request is not None
    return PendingUserFactResponse(
        request_id=request.request_id,
        items=(
            UserFactResponseItem(
                work_item_id="ITEM-HOTEL-01",
                field="designated_hotel_proof",
                value=False,
            ),
            UserFactResponseItem(
                work_item_id="ITEM-MEAL-01",
                field="organizer_provided_meals",
                value=1,
            ),
        ),
    )


def test_combined_fact_response_is_applied_and_checkpointed() -> None:
    waiting = _waiting_for_combined_facts()
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(_hotel_case_item()),
        checkpoint_store=checkpoints,
        session_id=SESSION_ID,
    )

    result = kernel.apply_combined_user_fact_response(
        waiting,
        _complete_fact_response(waiting),
    )

    assert result.input_type == "combined_fact_response"
    assert result.previous_state_version == waiting.state_version
    assert result.state.state_version == waiting.state_version + 1
    assert result.state.status == "active"
    assert result.state.pending_user_request is None
    assert result.checkpoint_saved is True
    assert checkpoints.sessions == [SESSION_ID]
    assert checkpoints.states == [result.state]


def test_adjustment_confirmation_is_applied_and_checkpointed() -> None:
    waiting = _hotel_waiting_for_adjustment()
    request = waiting.pending_adjustment_confirmation
    assert request is not None
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(_hotel_case_item()),
        checkpoint_store=checkpoints,
        session_id=SESSION_ID,
    )

    result = kernel.apply_adjustment_confirmation_response(
        waiting,
        AdjustmentConfirmationResponse(
            request_id=request.request_id,
            accepted=True,
        ),
    )

    hotel = result.state.work_items[0]
    assert result.input_type == "adjustment_confirmation"
    assert result.previous_state_version == waiting.state_version
    assert result.state.state_version == waiting.state_version + 1
    assert result.state.status == "active"
    assert result.state.pending_adjustment_confirmation is None
    assert hotel.adjustment_status == "confirmed"
    assert hotel.disposition == "ready_for_draft"
    assert result.checkpoint_saved is True
    assert checkpoints.sessions == [SESSION_ID]
    assert checkpoints.states == [result.state]


@pytest.mark.parametrize("response_kind", ("facts", "adjustment"))
def test_invalid_user_response_is_not_checkpointed(
    response_kind: str,
) -> None:
    checkpoints = RecordingAgenticCheckpointStore()
    if response_kind == "facts":
        waiting = _waiting_for_combined_facts()
        valid = _complete_fact_response(waiting)
        response = valid.model_copy(
            update={"request_id": "fact-request-wrong"}
        )
        kernel = AgenticPrecheckExecutionKernel(
            case_data=_case_data(_hotel_case_item()),
            checkpoint_store=checkpoints,
            session_id=SESSION_ID,
        )
        apply_response = kernel.apply_combined_user_fact_response
    else:
        waiting = _hotel_waiting_for_adjustment()
        response = AdjustmentConfirmationResponse(
            request_id="adjustment-request-wrong",
            accepted=True,
        )
        kernel = AgenticPrecheckExecutionKernel(
            case_data=_case_data(_hotel_case_item()),
            checkpoint_store=checkpoints,
            session_id=SESSION_ID,
        )
        apply_response = kernel.apply_adjustment_confirmation_response

    with pytest.raises(ValueError, match="不属于当前请求"):
        apply_response(waiting, response)

    assert checkpoints.states == []
    assert checkpoints.sessions == []


def test_mismatched_task_response_is_not_checkpointed() -> None:
    waiting = _waiting_for_combined_facts()
    response = _complete_fact_response(waiting)
    payload = waiting.model_dump()
    payload["task_id"] = "PRECHECK-AGENT-OTHER"
    mismatched = AgenticPrecheckState.model_validate(payload)
    checkpoints = RecordingAgenticCheckpointStore()
    kernel = AgenticPrecheckExecutionKernel(
        case_data=_case_data(_hotel_case_item()),
        checkpoint_store=checkpoints,
        session_id=SESSION_ID,
    )

    with pytest.raises(AgenticRuntimeInputError, match="不属于同一任务"):
        kernel.apply_combined_user_fact_response(mismatched, response)

    assert checkpoints.states == []


def test_user_response_persistence_is_optional_for_existing_callers() -> None:
    initial = _initial_state()
    waiting = AgenticPrecheckExecutionKernel(
        case_data=_case_data()
    ).execute_one(
        initial,
        _selection(initial, "request_user_input"),
    ).state
    request = waiting.pending_user_request
    assert request is not None
    result = AgenticPrecheckExecutionKernel(
        case_data=_case_data()
    ).apply_combined_user_fact_response(
        waiting,
        PendingUserFactResponse(
            request_id=request.request_id,
            items=(
                UserFactResponseItem(
                    work_item_id="ITEM-HOTEL-01",
                    field="designated_hotel_proof",
                    value=False,
                ),
            ),
        ),
    )

    assert result.state.status == "active"
    assert result.checkpoint_saved is False
