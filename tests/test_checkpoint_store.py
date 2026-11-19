"""Checkpoint 版本、隔离、过期和原子替换测试。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.models.agent_loop import AgentLoopState, RemainingBudget
from app.services.checkpoint_store import (
    CheckpointError,
    JsonCheckpointStore,
)


def _waiting_state() -> AgentLoopState:
    return AgentLoopState(
        task="那需要什么材料？",
        context=[],
        pending_action=None,
        observations=[],
        citations=[],
        business_finding="unresolved",
        stop_reason="awaiting_user_input",
        decision_rounds=0,
        tool_attempts=0,
        remaining_budget=RemainingBudget(
            decision_rounds=8,
            tool_attempts=5,
            time_seconds=120,
        ),
        awaiting_user_input=True,
        pending_user_fields=("指代对象",),
    )


def test_new_store_instance_restores_same_unfinished_state(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 10, 12, tzinfo=timezone.utc)
    first = JsonCheckpointStore(tmp_path, clock=lambda: now)
    saved = first.save(
        mode="demo",
        session_id="session-45",
        state=_waiting_state(),
    )

    restarted = JsonCheckpointStore(tmp_path, clock=lambda: now)
    loaded = restarted.load(mode="demo", session_id="session-45")

    assert loaded == saved
    assert loaded is not None
    assert loaded.state.pending_user_fields == ("指代对象",)
    assert list(tmp_path.glob("*.tmp")) == []


def test_checkpoint_isolated_by_mode_and_session(tmp_path: Path) -> None:
    store = JsonCheckpointStore(tmp_path)
    store.save(
        mode="demo",
        session_id="one",
        state=_waiting_state(),
    )

    assert store.load(mode="live", session_id="one") is None
    assert store.load(mode="demo", session_id="two") is None


def test_expired_checkpoint_is_removed(tmp_path: Path) -> None:
    current = [datetime(2026, 10, 12, tzinfo=timezone.utc)]
    store = JsonCheckpointStore(
        tmp_path,
        ttl_seconds=60,
        clock=lambda: current[0],
    )
    store.save(
        mode="demo",
        session_id="expired",
        state=_waiting_state(),
    )
    current[0] += timedelta(seconds=61)

    assert store.load(mode="demo", session_id="expired") is None
    assert list(tmp_path.glob("*.json")) == []


def test_incompatible_schema_fails_closed(tmp_path: Path) -> None:
    store = JsonCheckpointStore(tmp_path)
    store.save(
        mode="demo",
        session_id="bad-version",
        state=_waiting_state(),
    )
    path = tmp_path / "demo--bad-version.json"
    text = path.read_text(encoding="utf-8").replace(
        '"schema_version": "1.0"',
        '"schema_version": "9.9"',
        1,
    )
    path.write_text(text, encoding="utf-8")

    with pytest.raises(CheckpointError, match="版本不兼容"):
        store.load(mode="demo", session_id="bad-version")


def test_completed_state_cannot_be_saved(tmp_path: Path) -> None:
    payload = _waiting_state().model_dump()
    payload.update(
        business_finding="answered",
        stop_reason="completed",
        awaiting_user_input=False,
        pending_user_fields=(),
    )
    completed = AgentLoopState.model_validate(payload)

    with pytest.raises(ValueError, match="尚未完成"):
        JsonCheckpointStore(tmp_path).save(
            mode="demo",
            session_id="done",
            state=completed,
        )


def test_delete_is_explicit_and_idempotent(tmp_path: Path) -> None:
    store = JsonCheckpointStore(tmp_path)
    store.save(
        mode="demo",
        session_id="delete-me",
        state=_waiting_state(),
    )

    assert store.delete(mode="demo", session_id="delete-me") is True
    assert store.delete(mode="demo", session_id="delete-me") is False
