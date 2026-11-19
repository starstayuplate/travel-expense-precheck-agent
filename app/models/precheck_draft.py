"""Precheck contracts for an isolated, simulated precheck draft."""

from datetime import date, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import MaterialCheckResult
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
)


class ConfirmedTripFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    traveler_role: str = Field(min_length=1, max_length=100)
    destination: str = Field(min_length=1, max_length=100)
    funding_type: str = Field(min_length=1, max_length=100)
    trip_start: date
    trip_end: date
    purpose: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_dates(self) -> Self:
        if self.trip_end < self.trip_start:
            raise ValueError("行程结束日期不能早于开始日期")
        return self


class DraftCreateRequest(BaseModel):
    """All prerequisites are carried as validated structured results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    operation_id: str = Field(
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    state_version: int = Field(ge=1)
    confirmed_facts: ConfirmedTripFacts
    policy_rule_ids: tuple[str, ...] = Field(min_length=1)
    material_result: MaterialCheckResult
    calculation_result: ReimbursementCalculationResult
    adjustment_confirmed: bool = False

    @model_validator(mode="after")
    def validate_prerequisites(self) -> Self:
        if len(set(self.policy_rule_ids)) != len(self.policy_rule_ids):
            raise ValueError("草稿引用的规则ID不能重复")
        if self.material_result.task_id != self.task_id:
            raise ValueError("材料检查结果不属于当前任务")
        if self.calculation_result.task_id != self.task_id:
            raise ValueError("金额计算结果不属于当前任务")
        if self.material_result.status != "complete":
            raise ValueError("材料检查未完成，不能创建草稿")
        if (
            self.calculation_result.material_check_id
            != self.material_result.check_id
        ):
            raise ValueError("金额计算没有使用当前材料检查结果")
        if (
            self.calculation_result.adjustment_required
            and not self.adjustment_confirmed
        ):
            raise ValueError("存在拟核减金额，必须先取得用户确认")

        used_rule_ids = {
            rule_id
            for item in self.material_result.requirements
            for rule_id in item.source_rule_ids
        }
        used_rule_ids.update(
            line.rule_id for line in self.calculation_result.lines
        )
        if not used_rule_ids.issubset(set(self.policy_rule_ids)):
            raise ValueError("草稿没有完整记录上游使用的制度规则")
        return self


class DraftReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["draft_created"] = "draft_created"
    draft_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    task_id: str
    operation_id: str
    state_version: int = Field(ge=1)
    material_check_id: str
    calculation_id: str
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @model_validator(mode="after")
    def validate_created_at(self) -> Self:
        if self.created_at.tzinfo is None:
            raise ValueError("草稿创建时间必须包含时区")
        return self

