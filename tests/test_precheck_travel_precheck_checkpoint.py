from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.models.tool_action import ToolAction
from app.services.travel_precheck_checkpoint_store import (
    JsonTravelPrecheckCheckpointStore,
    StaleTravelCheckpointError,
    TravelCheckpointError,
)
from app.services.travel_precheck_guard import guard_precheck_action
from app.services.travel_precheck_transitions import (
    record_draft_created,
    record_draft_timeout,
    start_travel_precheck,
)
from tests.test_precheck_travel_precheck_transitions import (
    _facts,
    _receipt,
    _state_at_calculation,
    _state_at_draft_creation,
)


NOW = datetime(2026, 10, 22, 14, 0, tzinfo=timezone.utc)


def test_precheck_12_restart_resumes_after_material_check_without_repeating(
    tmp_path: Path,
) -> None:
    state, _ = _state_at_calculation("PRECHECK-12")
    first_process = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )
    saved = first_process.save(session_id="session-precheck", state=state)

    restarted_process = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )
    loaded = restarted_process.load(
        session_id="session-precheck",
        task_id=state.task_id,
    )

    assert loaded == saved
    assert loaded is not None
    assert loaded.state.phase == "calculation"
    assert loaded.state.material_result == state.material_result
    assert guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="calculate_reimbursement"),
    ).allowed
    assert not guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="policy_lookup"),
    ).allowed
    assert not guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="check_materials"),
    ).allowed
    assert list(tmp_path.glob("*.tmp")) == []


def test_timeout_checkpoint_preserves_operation_identity_and_next_action(
    tmp_path: Path,
) -> None:
    state, _ = _state_at_draft_creation("checkpoint-timeout")
    checking = record_draft_timeout(state)
    store = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )
    store.save(session_id="session-timeout", state=checking)

    loaded = store.load(
        session_id="session-timeout",
        task_id=checking.task_id,
    )

    assert loaded is not None
    assert loaded.state.operation_id == state.operation_id
    assert loaded.state.draft_attempts == 1
    assert guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="get_operation_status"),
    ).allowed
    retry = guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="create_draft"),
    )
    assert retry.error == "status_lookup_required"


def test_completed_receipt_is_checkpointed_to_prevent_duplicate_write(
    tmp_path: Path,
) -> None:
    state, _ = _state_at_draft_creation("checkpoint-completed")
    completed = record_draft_created(state, _receipt(state))
    store = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )

    store.save(session_id="session-completed", state=completed)
    loaded = store.load(
        session_id="session-completed",
        task_id=completed.task_id,
    )

    assert loaded is not None
    assert loaded.state.phase == "completed"
    assert loaded.state.draft_receipt == completed.draft_receipt
    decision = guard_precheck_action(
        loaded.state,
        ToolAction(tool_name="create_draft"),
    )
    assert decision.error == "task_stopped"


def test_older_state_cannot_overwrite_newer_checkpoint(
    tmp_path: Path,
) -> None:
    newer, _ = _state_at_calculation("checkpoint-stale")
    older = start_travel_precheck(
        task_id=newer.task_id,
        goal="draft_precheck",
        confirmed_facts=_facts(),
    )
    store = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )
    store.save(session_id="session-stale", state=newer)

    with pytest.raises(StaleTravelCheckpointError, match="旧状态"):
        store.save(session_id="session-stale", state=older)


def test_incompatible_schema_fails_closed(tmp_path: Path) -> None:
    state, _ = _state_at_calculation("checkpoint-schema")
    store = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        clock=lambda: NOW,
    )
    store.save(session_id="session-schema", state=state)
    path = tmp_path / "session-schema--checkpoint-schema.json"
    text = path.read_text(encoding="utf-8").replace(
        '"schema_version": "precheck-travel-precheck-1"',
        '"schema_version": "future-version"',
        1,
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(TravelCheckpointError, match="版本不兼容"):
        store.load(
            session_id="session-schema",
            task_id=state.task_id,
        )


def test_checkpoint_is_isolated_by_session_and_task(tmp_path: Path) -> None:
    state, _ = _state_at_calculation("checkpoint-isolation")
    store = JsonTravelPrecheckCheckpointStore(tmp_path)
    store.save(session_id="session-one", state=state)

    assert store.load(
        session_id="session-two",
        task_id=state.task_id,
    ) is None
    assert store.load(
        session_id="session-one",
        task_id="another-task",
    ) is None


def test_expired_checkpoint_is_removed(tmp_path: Path) -> None:
    current = [NOW]
    state, _ = _state_at_calculation("checkpoint-expired")
    store = JsonTravelPrecheckCheckpointStore(
        tmp_path,
        ttl_seconds=60,
        clock=lambda: current[0],
    )
    store.save(session_id="session-expired", state=state)
    current[0] += timedelta(seconds=61)

    assert store.load(
        session_id="session-expired",
        task_id=state.task_id,
    ) is None
    assert list(tmp_path.glob("*.json")) == []


def test_delete_is_explicit_and_idempotent(tmp_path: Path) -> None:
    state, _ = _state_at_calculation("checkpoint-delete")
    store = JsonTravelPrecheckCheckpointStore(tmp_path)
    store.save(session_id="session-delete", state=state)

    assert store.delete(
        session_id="session-delete",
        task_id=state.task_id,
    )
    assert not store.delete(
        session_id="session-delete",
        task_id=state.task_id,
    )
