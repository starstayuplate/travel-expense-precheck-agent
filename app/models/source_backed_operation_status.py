"""Operation-status contracts for recoverable source-backed draft writes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


OperationState = Literal[
    "unknown",
    "not_started",
    "in_progress",
    "completed",
    "failed",
]
OperationNextAction = Literal[
    "retry_same_operation_id",
    "wait_and_recheck",
    "use_existing_draft",
    "fix_prerequisite_then_retry",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedOperationStatusRequest(_FrozenModel):
    operation_id: str = Field(
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class SourceBackedDraftStatusReceipt(_FrozenModel):
    draft_id: str = Field(pattern=r"^source-draft-[0-9a-f]{20}$")
    task_id: str
    state_version: int = Field(ge=1)
    catalog_version: str
    total_claimed_amount_fen: int = Field(ge=0)
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    formal_submission_performed: Literal[False] = False
    payment_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_receipt(self) -> Self:
        if self.created_at.tzinfo is None:
            raise ValueError("草稿回执时间必须包含时区")
        if (
            self.total_confirmable_amount_fen + self.total_adjustment_amount_fen
            != self.total_claimed_amount_fen
        ):
            raise ValueError("草稿回执总金额不守恒")
        return self


class SourceBackedOperationStatusResult(_FrozenModel):
    operation_id: str
    status: OperationState
    safe_to_retry_same_operation_id: bool
    next_action: OperationNextAction
    payload_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    receipt: SourceBackedDraftStatusReceipt | None = None
    failure_code: Literal["prerequisite_error"] | None = None
    checked_at: datetime

    @model_validator(mode="after")
    def validate_state(self) -> Self:
        if self.checked_at.tzinfo is None:
            raise ValueError("操作状态查询时间必须包含时区")
        expected = {
            "unknown": (True, "retry_same_operation_id"),
            "not_started": (True, "retry_same_operation_id"),
            "in_progress": (False, "wait_and_recheck"),
            "completed": (False, "use_existing_draft"),
            "failed": (True, "fix_prerequisite_then_retry"),
        }[self.status]
        if (
            self.safe_to_retry_same_operation_id,
            self.next_action,
        ) != expected:
            raise ValueError("操作状态与建议动作不一致")
        if self.status == "unknown":
            if any((self.payload_hash, self.receipt, self.failure_code)):
                raise ValueError("未知操作不能携带内部记录")
            return self
        if self.payload_hash is None:
            raise ValueError("已登记操作必须返回payload_hash")
        if self.status == "completed":
            if self.receipt is None or self.failure_code is not None:
                raise ValueError("已完成操作必须且只能返回草稿回执")
            if self.receipt.payload_hash != self.payload_hash:
                raise ValueError("操作记录与草稿回执payload_hash不一致")
        elif self.receipt is not None:
            raise ValueError("未完成操作不能返回草稿回执")
        if (self.status == "failed") != (self.failure_code is not None):
            raise ValueError("只有失败操作才能携带失败代码")
        return self
