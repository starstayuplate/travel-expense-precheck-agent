import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.models.agentic_precheck_state import (
    AgenticPrecheckState,
    AgenticTaskPreferences,
    PrecheckWorkItemState,
)
from app.services.agentic_precheck_checkpoint_store import (
    AgenticCheckpointError,
    JsonAgenticPrecheckCheckpointStore,
    StaleAgenticCheckpointError,
)


NOW = datetime(2026, 10, 22, 14, 0, tzinfo=timezone.utc)
SESSION_ID = "session-agentic-store"
TASK_ID = "PRECHECK-AGENT-01"


def _state(*, state_version: int = 1) -> AgenticPrecheckState:
    return AgenticPrecheckState(
        task_id=TASK_ID,
        state_version=state_version,
        work_items=(
            PrecheckWorkItemState(
                work_item_id="ITEM-RAIL-01",
                expense_category="transport",
                last_changed_version=state_version,
            ),
            PrecheckWorkItemState(
                work_item_id="ITEM-TAXI-01",
                expense_category="local_transport",
                risk_flags=("suspected_duplicate",),
                last_changed_version=1,
            ),
        ),
    )


def _store(
    root: Path,
    *,
    current: list[datetime] | None = None,
    ttl_seconds: int = 3_600,
) -> JsonAgenticPrecheckCheckpointStore:
    current = current or [NOW]
    return JsonAgenticPrecheckCheckpointStore(
        root,
        ttl_seconds=ttl_seconds,
        clock=lambda: current[0],
    )


def test_save_and_load_round_trip_uses_atomic_target_file(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    state = _state(state_version=3)

    saved = store.save(session_id=SESSION_ID, state=state)
    loaded = store.load(session_id=SESSION_ID, task_id=TASK_ID)

    assert loaded == saved
    assert loaded is not None
    assert loaded.state == state
    assert loaded.expires_at - loaded.saved_at == timedelta(hours=1)
    assert [path.name for path in tmp_path.glob("*.json")] == [
        f"{SESSION_ID}--{TASK_ID}.json"
    ]
    assert list(tmp_path.glob("*.tmp")) == []


def test_identical_same_version_save_is_idempotent(tmp_path: Path) -> None:
    current = [NOW]
    store = _store(tmp_path, current=current)
    state = _state(state_version=2)
    first = store.save(session_id=SESSION_ID, state=state)
    current[0] += timedelta(minutes=5)

    second = store.save(session_id=SESSION_ID, state=state)

    assert second == first
    assert second.saved_at == NOW
    assert list(tmp_path.glob("*.tmp")) == []


def test_newer_state_replaces_an_unexpired_checkpoint(
    tmp_path: Path,
) -> None:
    current = [NOW]
    store = _store(tmp_path, current=current)
    store.save(session_id=SESSION_ID, state=_state(state_version=1))
    current[0] += timedelta(seconds=10)

    saved = store.save(
        session_id=SESSION_ID,
        state=_state(state_version=2),
    )

    assert saved.state.state_version == 2
    assert saved.saved_at == current[0]
    loaded = store.load(session_id=SESSION_ID, task_id=TASK_ID)
    assert loaded is not None
    assert loaded.state.state_version == 2


def test_older_state_cannot_overwrite_a_newer_checkpoint(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    newer = _state(state_version=3)
    store.save(session_id=SESSION_ID, state=newer)

    with pytest.raises(StaleAgenticCheckpointError, match="旧状态"):
        store.save(
            session_id=SESSION_ID,
            state=_state(state_version=2),
        )

    loaded = store.load(session_id=SESSION_ID, task_id=TASK_ID)
    assert loaded is not None
    assert loaded.state == newer


def test_same_version_divergence_fails_closed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    original = _state(state_version=2)
    divergent = original.model_copy(
        update={
            "preferences": AgenticTaskPreferences(
                minimize_user_interruptions=False,
            )
        }
    )
    divergent = AgenticPrecheckState.model_validate(
        divergent.model_dump()
    )
    store.save(session_id=SESSION_ID, state=original)

    with pytest.raises(StaleAgenticCheckpointError, match="分叉"):
        store.save(session_id=SESSION_ID, state=divergent)

    loaded = store.load(session_id=SESSION_ID, task_id=TASK_ID)
    assert loaded is not None
    assert loaded.state == original


def test_load_is_isolated_by_session_and_task(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(session_id=SESSION_ID, state=_state())

    assert store.load(
        session_id="session-other",
        task_id=TASK_ID,
    ) is None
    assert store.load(
        session_id=SESSION_ID,
        task_id="PRECHECK-AGENT-OTHER",
    ) is None


def test_file_with_a_mismatched_embedded_key_is_rejected(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    store.save(session_id=SESSION_ID, state=_state())
    path = tmp_path / f"{SESSION_ID}--{TASK_ID}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["session_id"] = "session-tampered"
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(AgenticCheckpointError, match="隔离键"):
        store.load(session_id=SESSION_ID, task_id=TASK_ID)


@pytest.mark.parametrize(
    "replacement",
    ("future-agentic-schema", "precheck-travel-precheck-1"),
)
def test_incompatible_schema_fails_closed(
    tmp_path: Path,
    replacement: str,
) -> None:
    store = _store(tmp_path)
    store.save(session_id=SESSION_ID, state=_state())
    path = tmp_path / f"{SESSION_ID}--{TASK_ID}.json"
    text = path.read_text(encoding="utf-8").replace(
        '"schema_version": "precheck-agentic-precheck-1"',
        f'"schema_version": "{replacement}"',
        1,
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(AgenticCheckpointError, match="版本不兼容"):
        store.load(session_id=SESSION_ID, task_id=TASK_ID)


def test_expired_checkpoint_is_removed(tmp_path: Path) -> None:
    current = [NOW]
    store = _store(tmp_path, current=current, ttl_seconds=60)
    store.save(session_id=SESSION_ID, state=_state())
    current[0] += timedelta(seconds=61)

    assert store.load(session_id=SESSION_ID, task_id=TASK_ID) is None
    assert list(tmp_path.glob("*.json")) == []


def test_delete_is_explicit_and_idempotent(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(session_id=SESSION_ID, state=_state())

    assert store.delete(session_id=SESSION_ID, task_id=TASK_ID)
    assert not store.delete(session_id=SESSION_ID, task_id=TASK_ID)


@pytest.mark.parametrize(
    ("session_id", "task_id"),
    (
        ("../escape", TASK_ID),
        ("session/escape", TASK_ID),
        (SESSION_ID, "../escape"),
        ("", TASK_ID),
    ),
)
def test_invalid_keys_are_rejected_before_path_access(
    tmp_path: Path,
    session_id: str,
    task_id: str,
) -> None:
    store = _store(tmp_path)

    with pytest.raises(ValueError, match="非法"):
        store.load(session_id=session_id, task_id=task_id)


def test_ttl_has_a_safe_minimum(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="不能小于60秒"):
        JsonAgenticPrecheckCheckpointStore(tmp_path, ttl_seconds=59)
