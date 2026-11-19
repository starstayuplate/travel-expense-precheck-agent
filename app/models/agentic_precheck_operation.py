"""Operation-status contracts for simulated package draft recovery."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_draft import AgenticDraftReceipt


AgenticDraftOperationState = Literal[
    "not_started",
    "in_progress",
    "completed",
    "unknown",
]


class AgenticDraftOperationStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str = Field(
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class AgenticDraftOperationStatusResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str
    status: AgenticDraftOperationState
    receipt: AgenticDraftReceipt | None = None
    checked_at: datetime

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.checked_at.tzinfo is None:
            raise ValueError("包级草稿状态查询时间必须包含时区")
        if self.status == "completed":
            if self.receipt is None:
                raise ValueError("已完成的包级草稿操作必须携带回执")
            if self.receipt.operation_id != self.operation_id:
                raise ValueError("包级草稿回执不属于所查询的操作")
        elif self.receipt is not None:
            raise ValueError("未完成的包级草稿操作不能携带回执")
        return self
