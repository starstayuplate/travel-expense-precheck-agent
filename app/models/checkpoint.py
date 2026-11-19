"""可持久化的未完成 Agent 任务快照。"""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agent_loop import AgentLoopState


CHECKPOINT_SCHEMA_VERSION = "1.0"


class TaskCheckpoint(BaseModel):
    """带版本、会话隔离键和过期时间的任务快照。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = CHECKPOINT_SCHEMA_VERSION
    mode: Literal["demo", "live"]
    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    saved_at: datetime
    expires_at: datetime
    state: AgentLoopState

    @model_validator(mode="after")
    def validate_checkpoint(self) -> Self:
        if self.saved_at.tzinfo is None or self.expires_at.tzinfo is None:
            raise ValueError("Checkpoint时间必须包含时区")
        if self.expires_at <= self.saved_at:
            raise ValueError("Checkpoint过期时间必须晚于保存时间")
        if self.state.stop_reason not in {None, "awaiting_user_input"}:
            raise ValueError("只允许保存尚未完成的任务")
        return self
