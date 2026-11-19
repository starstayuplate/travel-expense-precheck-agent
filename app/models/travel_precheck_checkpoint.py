"""Versioned checkpoint envelope for the Precheck travel precheck flow."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.travel_precheck_state import TravelPrecheckState


TRAVEL_PRECHECK_CHECKPOINT_SCHEMA_VERSION = "precheck-travel-precheck-1"


class TravelPrecheckCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["precheck-travel-precheck-1"] = (
        TRAVEL_PRECHECK_CHECKPOINT_SCHEMA_VERSION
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
    state: TravelPrecheckState

    @model_validator(mode="after")
    def validate_envelope(self) -> Self:
        if self.saved_at.tzinfo is None or self.expires_at.tzinfo is None:
            raise ValueError("Checkpoint时间必须包含时区")
        if self.expires_at <= self.saved_at:
            raise ValueError("Checkpoint过期时间必须晚于保存时间")
        if self.state.task_id != self.task_id:
            raise ValueError("Checkpoint任务ID与状态不一致")
        return self
