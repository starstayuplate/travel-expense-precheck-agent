"""明确确认、来源、过期与删除的长期记忆存储。"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
from uuid import uuid4

from pydantic import ValidationError

from app.models.long_term_memory import (
    ConfirmedMemoryWrite,
    LongTermMemoryRecord,
)


UtcClock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class LongTermMemoryError(RuntimeError):
    """长期记忆文件损坏。"""


class JsonLongTermMemoryStore:
    """长期记忆独立存放；不会自动进入一次任务的模型上下文。"""

    def __init__(
        self,
        root: Path,
        *,
        clock: UtcClock = utc_now,
    ) -> None:
        self._root = root.resolve()
        self._clock = clock

    def _owner_dir(self, owner_id: str) -> Path:
        if (
            len(owner_id) > 64
            or re.fullmatch(r"[A-Za-z0-9_-]+", owner_id) is None
        ):
            raise ValueError("长期记忆所有者ID非法")
        path = (self._root / owner_id).resolve()
        if path.parent != self._root:
            raise ValueError("长期记忆路径越界")
        return path

    def save_confirmed(
        self,
        request: ConfirmedMemoryWrite,
    ) -> LongTermMemoryRecord:
        now = self._clock()
        record = LongTermMemoryRecord(
            memory_id=uuid4().hex,
            owner_id=request.owner_id,
            category=request.category,
            value=request.value,
            source_type=request.source_type,
            source_session_id=request.source_session_id,
            created_at=now,
            expires_at=now + timedelta(seconds=request.ttl_seconds),
        )
        owner_dir = self._owner_dir(record.owner_id)
        owner_dir.mkdir(parents=True, exist_ok=True)
        path = owner_dir / f"{record.memory_id}.json"
        temporary = owner_dir / f".{record.memory_id}.tmp"
        try:
            temporary.write_text(
                record.model_dump_json(indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return record

    def list_active(self, *, owner_id: str) -> list[LongTermMemoryRecord]:
        owner_dir = self._owner_dir(owner_id)
        if not owner_dir.exists():
            return []
        active: list[LongTermMemoryRecord] = []
        for path in sorted(owner_dir.glob("*.json")):
            try:
                record = LongTermMemoryRecord.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except (OSError, ValidationError) as error:
                raise LongTermMemoryError("长期记忆文件损坏") from error
            if record.owner_id != owner_id:
                raise LongTermMemoryError("长期记忆所有者不一致")
            if record.expires_at <= self._clock():
                path.unlink(missing_ok=True)
                continue
            active.append(record)
        return active

    def delete(self, *, owner_id: str, memory_id: str) -> bool:
        if len(memory_id) != 32 or any(
            character not in "0123456789abcdef"
            for character in memory_id
        ):
            raise ValueError("长期记忆ID非法")
        path = self._owner_dir(owner_id) / f"{memory_id}.json"
        if not path.exists():
            return False
        path.unlink()
        return True
