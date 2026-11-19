"""Versioned checkpoint envelope for the multi-work-item Precheck Agent."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_state import AgenticPrecheckState


AGENTIC_PRECHECK_CHECKPOINT_SCHEMA_VERSION = (
    "precheck-agentic-precheck-1"
)


class AgenticPrecheckCheckpoint(BaseModel):
    """One immutable, expiring snapshot scoped to a session and task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-agentic-precheck-1"] = (
        AGENTIC_PRECHECK_CHECKPOINT_SCHEMA_VERSION
    )
    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    saved_at: datetime
    expires_at: datetime
    state: AgenticPrecheckState

    @model_validator(mode="after")
    def validate_envelope(self) -> Self:
        if (
            self.saved_at.tzinfo is None
            or self.saved_at.utcoffset() is None
            or self.expires_at.tzinfo is None
            or self.expires_at.utcoffset() is None
        ):
            raise ValueError("Agent Checkpoint时间必须包含时区")
        if self.expires_at <= self.saved_at:
            raise ValueError("Agent Checkpoint过期时间必须晚于保存时间")
        if self.state.task_id != self.task_id:
            raise ValueError("Agent Checkpoint任务ID与状态不一致")
        return self
