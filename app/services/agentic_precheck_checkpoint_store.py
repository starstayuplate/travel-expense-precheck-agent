"""Atomic JSON checkpoints for the multi-work-item Precheck Agent."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from pydantic import ValidationError

from app.models.agentic_precheck_checkpoint import (
    AgenticPrecheckCheckpoint,
)
from app.models.agentic_precheck_state import AgenticPrecheckState


UtcClock = Callable[[], datetime]


class AgenticCheckpointError(RuntimeError):
    """A checkpoint is corrupt, incompatible, or under the wrong key."""


class StaleAgenticCheckpointError(AgenticCheckpointError):
    """An older or divergent state attempted to replace current state."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class JsonAgenticPrecheckCheckpointStore:
    """Persist one immutable snapshot with write-then-replace semantics."""

    def __init__(
        self,
        root: Path,
        *,
        ttl_seconds: int = 86_400,
        clock: UtcClock = utc_now,
    ) -> None:
        if ttl_seconds < 60:
            raise ValueError("Agent Checkpoint TTL不能小于60秒")
        self._root = root.resolve()
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    @staticmethod
    def _validate_key(value: str, *, label: str, max_length: int) -> None:
        if (
            not value
            or len(value) > max_length
            or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None
        ):
            raise ValueError(f"Agent Checkpoint{label}非法")

    def _path(self, session_id: str, task_id: str) -> Path:
        self._validate_key(session_id, label="会话ID", max_length=64)
        self._validate_key(task_id, label="任务ID", max_length=80)
        path = (self._root / f"{session_id}--{task_id}.json").resolve()
        if path.parent != self._root:
            raise ValueError("Agent Checkpoint路径越界")
        return path

    @staticmethod
    def _read(path: Path) -> AgenticPrecheckCheckpoint:
        try:
            return AgenticPrecheckCheckpoint.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, json.JSONDecodeError) as error:
            raise AgenticCheckpointError(
                "Agent Checkpoint文件损坏或版本不兼容"
            ) from error

    @staticmethod
    def _verify_key(
        checkpoint: AgenticPrecheckCheckpoint,
        *,
        session_id: str,
        task_id: str,
    ) -> None:
        if (
            checkpoint.session_id != session_id
            or checkpoint.task_id != task_id
        ):
            raise AgenticCheckpointError(
                "Agent Checkpoint隔离键与文件名不一致"
            )

    def save(
        self,
        *,
        session_id: str,
        state: AgenticPrecheckState,
    ) -> AgenticPrecheckCheckpoint:
        path = self._path(session_id, state.task_id)
        now = self._clock()

        if path.exists():
            existing = self._read(path)
            self._verify_key(
                existing,
                session_id=session_id,
                task_id=state.task_id,
            )
            if existing.expires_at > now:
                if existing.state.state_version > state.state_version:
                    raise StaleAgenticCheckpointError(
                        "禁止旧状态覆盖较新的Agent Checkpoint"
                    )
                if existing.state.state_version == state.state_version:
                    if existing.state != state:
                        raise StaleAgenticCheckpointError(
                            "相同状态版本出现分叉，拒绝覆盖"
                        )
                    return existing

        checkpoint = AgenticPrecheckCheckpoint(
            session_id=session_id,
            task_id=state.task_id,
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
        session_id: str,
        task_id: str,
    ) -> AgenticPrecheckCheckpoint | None:
        path = self._path(session_id, task_id)
        if not path.exists():
            return None
        checkpoint = self._read(path)
        self._verify_key(
            checkpoint,
            session_id=session_id,
            task_id=task_id,
        )
        if checkpoint.expires_at <= self._clock():
            path.unlink(missing_ok=True)
            return None
        return checkpoint

    def delete(self, *, session_id: str, task_id: str) -> bool:
        path = self._path(session_id, task_id)
        if not path.exists():
            return False
        path.unlink()
        return True
