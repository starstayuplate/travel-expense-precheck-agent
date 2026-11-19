"""长期记忆只接受明确确认，并支持过期与删除。"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import ValidationError
import pytest

from app.models.long_term_memory import ConfirmedMemoryWrite
from app.services.long_term_memory import JsonLongTermMemoryStore


def _request(**updates: object) -> ConfirmedMemoryWrite:
    payload: dict[str, object] = {
        "owner_id": "learner-1",
        "category": "user_preference",
        "value": "希望使用新手理解版教学",
        "source_type": "user_confirmation",
        "source_session_id": "session-46",
        "confirmed": True,
        "ttl_seconds": 3600,
    }
    payload.update(updates)
    return ConfirmedMemoryWrite.model_validate(payload)


@pytest.mark.parametrize(
    "updates",
    [
        {"confirmed": False},
        {"source_type": "tool_observation"},
    ],
)
def test_unconfirmed_or_tool_derived_memory_is_rejected(
    updates: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        _request(**updates)


def test_memory_keeps_source_and_is_separated_by_owner(
    tmp_path: Path,
) -> None:
    store = JsonLongTermMemoryStore(tmp_path)
    saved = store.save_confirmed(_request())

    assert store.list_active(owner_id="learner-1") == [saved]
    assert store.list_active(owner_id="learner-2") == []
    assert saved.source_type == "user_confirmation"
    assert saved.source_session_id == "session-46"


def test_expired_memory_is_not_returned(tmp_path: Path) -> None:
    current = [datetime(2026, 10, 12, tzinfo=timezone.utc)]
    store = JsonLongTermMemoryStore(
        tmp_path,
        clock=lambda: current[0],
    )
    store.save_confirmed(_request(ttl_seconds=60))
    current[0] += timedelta(seconds=61)

    assert store.list_active(owner_id="learner-1") == []


def test_memory_can_be_explicitly_deleted(tmp_path: Path) -> None:
    store = JsonLongTermMemoryStore(tmp_path)
    saved = store.save_confirmed(_request())

    assert store.delete(
        owner_id=saved.owner_id,
        memory_id=saved.memory_id,
    ) is True
    assert store.delete(
        owner_id=saved.owner_id,
        memory_id=saved.memory_id,
    ) is False
