"""Precheck contracts for querying a simulated draft operation."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.precheck_draft import DraftReceipt


OperationState = Literal[
    "not_started",
    "in_progress",
    "completed",
    "unknown",
]


class OperationStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str = Field(
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class OperationStatusResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation_id: str
    status: OperationState
    receipt: DraftReceipt | None = None
    checked_at: datetime

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.checked_at.tzinfo is None:
            raise ValueError("操作状态查询时间必须包含时区")
        if self.status == "completed":
            if self.receipt is None:
                raise ValueError("已完成操作必须携带草稿凭据")
            if self.receipt.operation_id != self.operation_id:
                raise ValueError("草稿凭据不属于所查询的操作")
        elif self.receipt is not None:
            raise ValueError("未完成操作不能携带草稿凭据")
        return self
