from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.models.agentic_precheck_checkpoint import (
    AGENTIC_PRECHECK_CHECKPOINT_SCHEMA_VERSION,
    AgenticPrecheckCheckpoint,
)
from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    PendingFactRequestItem,
    PendingUserFactRequest,
    PrecheckWorkItemState,
)


NOW = datetime(2026, 10, 22, 14, 0, tzinfo=timezone.utc)


def _active_state() -> AgenticPrecheckState:
    return AgenticPrecheckState(
        task_id="PRECHECK-AGENT-01",
        state_version=3,
        work_items=(
            PrecheckWorkItemState(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
                last_changed_version=2,
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-HOTEL-01",
                expense_category="lodging",
                pending_fact_fields=("designated_hotel_proof",),
                last_changed_version=3,
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-MEAL-01",
                expense_category="meals",
                pending_fact_fields=("organizer_provided_meals",),
                last_changed_version=3,
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                risk_flags=("suspected_duplicate",),
                last_changed_version=1,
            ),
        ),
    )


def _checkpoint(
    state: AgenticPrecheckState | None = None,
) -> AgenticPrecheckCheckpoint:
    state = state or _active_state()
    return AgenticPrecheckCheckpoint(
        session_id="session-agentic-01",
        task_id=state.task_id,
        saved_at=NOW,
        expires_at=NOW + timedelta(hours=1),
        state=state,
    )


def test_checkpoint_round_trip_preserves_every_work_item_state() -> None:
    checkpoint = _checkpoint()

    restored = AgenticPrecheckCheckpoint.model_validate_json(
        checkpoint.model_dump_json()
    )

    assert restored == checkpoint
    assert restored.schema_version == (
        AGENTIC_PRECHECK_CHECKPOINT_SCHEMA_VERSION
    )
    assert restored.state.state_version == 3
    assert tuple(
        item.work_item_id for item in restored.state.work_items
    ) == (
        "ITEM-RAIL-01",
        "ITEM-HOTEL-01",
        "ITEM-MEAL-01",
        "ITEM-TAXI-01",
    )
    assert restored.state.work_items[-1].risk_flags == (
        "suspected_duplicate",
    )


def test_checkpoint_preserves_a_combined_pending_user_request() -> None:
    state = _active_state().model_copy(
        update={
            "state_version": 4,
            "status": "awaiting_user_input",
            "pending_user_request": PendingUserFactRequest(
                request_id="fact-request-agentic-01",
                items=(
                    PendingFactRequestItem(
                        work_item_id="ITEM-HOTEL-01",
                        field="designated_hotel_proof",
                    ),
                    PendingFactRequestItem(
                        work_item_id="ITEM-MEAL-01",
                        field="organizer_provided_meals",
                    ),
                ),
                created_state_version=4,
            ),
            "stop_reason": "awaiting_user_input",
        }
    )
    state = AgenticPrecheckState.model_validate(state.model_dump())

    restored = AgenticPrecheckCheckpoint.model_validate_json(
        _checkpoint(state).model_dump_json()
    )

    assert restored.state.status == "awaiting_user_input"
    assert restored.state.pending_user_request is not None
    assert tuple(
        (item.work_item_id, item.field)
        for item in restored.state.pending_user_request.items
    ) == (
        ("ITEM-HOTEL-01", "designated_hotel_proof"),
        ("ITEM-MEAL-01", "organizer_provided_meals"),
    )


def test_checkpoint_preserves_a_frozen_draft_operation() -> None:
    state = _active_state().model_copy(
        update={
            "state_version": 8,
            "status": "operation_status_check",
            "draft_operation_id": "operation-agentic-fixed-01",
            "draft_operation_state_version": 7,
        }
    )
    state = AgenticPrecheckState.model_validate(state.model_dump())

    restored = AgenticPrecheckCheckpoint.model_validate_json(
        _checkpoint(state).model_dump_json()
    )

    assert restored.state.status == "operation_status_check"
    assert restored.state.draft_operation_id == (
        "operation-agentic-fixed-01"
    )
    assert restored.state.draft_operation_state_version == 7


@pytest.mark.parametrize(
    ("saved_at", "expires_at", "message"),
    (
        (
            datetime(2026, 10, 22, 14, 0),
            NOW + timedelta(hours=1),
            "必须包含时区",
        ),
        (NOW, datetime(2026, 10, 22, 15, 0), "必须包含时区"),
        (NOW, NOW, "必须晚于保存时间"),
        (NOW, NOW - timedelta(seconds=1), "必须晚于保存时间"),
    ),
)
def test_checkpoint_rejects_invalid_time_boundaries(
    saved_at: datetime,
    expires_at: datetime,
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        AgenticPrecheckCheckpoint(
            session_id="session-agentic-01",
            task_id="PRECHECK-AGENT-01",
            saved_at=saved_at,
            expires_at=expires_at,
            state=_active_state(),
        )


def test_checkpoint_rejects_a_mismatched_task() -> None:
    with pytest.raises(ValidationError, match="任务ID与状态不一致"):
        AgenticPrecheckCheckpoint(
            session_id="session-agentic-01",
            task_id="PRECHECK-AGENT-OTHER",
            saved_at=NOW,
            expires_at=NOW + timedelta(hours=1),
            state=_active_state(),
        )


def test_old_linear_checkpoint_schema_cannot_be_loaded() -> None:
    payload = _checkpoint().model_dump(mode="json")
    payload["schema_version"] = "precheck-travel-precheck-1"

    with pytest.raises(ValidationError, match="schema_version"):
        AgenticPrecheckCheckpoint.model_validate(payload)


def test_checkpoint_is_immutable_and_forbids_unknown_fields() -> None:
    checkpoint = _checkpoint()
    with pytest.raises(ValidationError):
        checkpoint.state = _active_state()

    payload = checkpoint.model_dump(mode="json")
    payload["model_prompt"] = "不得保存任意模型上下文"
    with pytest.raises(ValidationError, match="model_prompt"):
        AgenticPrecheckCheckpoint.model_validate(payload)
