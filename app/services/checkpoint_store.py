"""按模式与会话隔离的原子 JSON Checkpoint 存储。"""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import ValidationError

from app.models.agent_loop import AgentLoopState
from app.models.checkpoint import TaskCheckpoint


CheckpointMode = Literal["demo", "live"]
UtcClock = Callable[[], datetime]


class CheckpointError(RuntimeError):
    """Checkpoint损坏、版本不兼容或键不一致。"""


class CheckpointStore(Protocol):
    def save(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
        state: AgentLoopState,
    ) -> TaskCheckpoint: ...

    def load(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
    ) -> TaskCheckpoint | None: ...

    def delete(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
    ) -> bool: ...


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class JsonCheckpointStore:
    """小型教学实现：临时文件落盘后再原子替换正式文件。"""

    def __init__(
        self,
        root: Path,
        *,
        ttl_seconds: int = 86_400,
        clock: UtcClock = utc_now,
    ) -> None:
        if ttl_seconds < 60:
            raise ValueError("Checkpoint TTL不能小于60秒")
        self._root = root.resolve()
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    def _path(self, mode: CheckpointMode, session_id: str) -> Path:
        if mode not in {"demo", "live"}:
            raise ValueError("Checkpoint模式非法")
        if (
            len(session_id) > 64
            or re.fullmatch(r"[A-Za-z0-9_-]+", session_id) is None
        ):
            raise ValueError("Checkpoint会话ID非法")
        path = (self._root / f"{mode}--{session_id}.json").resolve()
        if path.parent != self._root:
            raise ValueError("Checkpoint路径越界")
        return path

    def save(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
        state: AgentLoopState,
    ) -> TaskCheckpoint:
        path = self._path(mode, session_id)
        now = self._clock()
        checkpoint = TaskCheckpoint(
            mode=mode,
            session_id=session_id,
            saved_at=now,
            expires_at=now + timedelta(seconds=self._ttl_seconds),
            state=state,
        )
        self._root.mkdir(parents=True, exist_ok=True)
        temporary = self._root / f".{path.name}.{uuid4().hex}.tmp"
        try:
            temporary.write_text(
                checkpoint.model_dump_json(indent=2),
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return checkpoint

    def load(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
    ) -> TaskCheckpoint | None:
        path = self._path(mode, session_id)
        if not path.exists():
            return None
        try:
            checkpoint = TaskCheckpoint.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, json.JSONDecodeError) as error:
            raise CheckpointError("Checkpoint文件损坏或版本不兼容") from error
        if checkpoint.mode != mode or checkpoint.session_id != session_id:
            raise CheckpointError("Checkpoint隔离键与文件名不一致")
        if checkpoint.expires_at <= self._clock():
            path.unlink(missing_ok=True)
            return None
        return checkpoint

    def delete(
        self,
        *,
        mode: CheckpointMode,
        session_id: str,
    ) -> bool:
        path = self._path(mode, session_id)
        if not path.exists():
            return False
        path.unlink()
        return True

    def purge_expired(self) -> int:
        if not self._root.exists():
            return 0
        removed = 0
        for path in self._root.glob("*.json"):
            try:
                checkpoint = TaskCheckpoint.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except (OSError, ValidationError, json.JSONDecodeError):
                continue
            if checkpoint.expires_at <= self._clock():
                path.unlink(missing_ok=True)
                removed += 1
        return removed
