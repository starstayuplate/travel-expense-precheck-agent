"""Package-level contracts for the simulated PRECHECK-AGENT-01 draft."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import MaterialCheckResult
from app.models.precheck_draft import ConfirmedTripFacts
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
)


DraftResolutionReason = Literal[
    "suspected_duplicate",
    "missing_evidence",
    "policy_conflict",
    "adjustment_declined",
    "user_preference",
]


class AgenticDraftIncludedItem(BaseModel):
    """One safe work item included in the package draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    material_result: MaterialCheckResult
    calculation_result: ReimbursementCalculationResult

    @model_validator(mode="after")
    def validate_prerequisites(self) -> Self:
        if self.material_result.status != "complete":
            raise ValueError("纳入草稿的工作项必须完成材料检查")
        if (
            self.calculation_result.material_check_id
            != self.material_result.check_id
        ):
            raise ValueError("工作项金额计算没有引用对应材料检查结果")
        return self


class AgenticDraftDeferredItem(BaseModel):
    """One work item deliberately excluded from package totals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    disposition: Literal["deferred", "human_review"]
    resolution_reason: DraftResolutionReason


class AgenticAdjustmentConfirmationRecord(BaseModel):
    """A user confirmation tied to one exact calculation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    calculation_id: str = Field(min_length=1, max_length=80)
    adjustment_amount_fen: int = Field(gt=0)
    confirmed: Literal[True]
    confirmed_state_version: int = Field(ge=1)


class AgenticDraftCreateRequest(BaseModel):
    """A deterministic package payload; it has no submit or pay capability."""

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
    confirmed_trip_facts: ConfirmedTripFacts
    policy_rule_ids: tuple[str, ...] = Field(min_length=1)
    included_items: tuple[AgenticDraftIncludedItem, ...] = Field(
        min_length=1
    )
    deferred_items: tuple[AgenticDraftDeferredItem, ...] = ()
    adjustment_confirmations: tuple[
        AgenticAdjustmentConfirmationRecord, ...
    ] = ()
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_package(self) -> Self:
        if len(set(self.policy_rule_ids)) != len(self.policy_rule_ids):
            raise ValueError("包级草稿引用的制度规则ID不能重复")

        included_ids = [item.work_item_id for item in self.included_items]
        deferred_ids = [item.work_item_id for item in self.deferred_items]
        if len(set(included_ids)) != len(included_ids):
            raise ValueError("包级草稿纳入的工作项不能重复")
        if len(set(deferred_ids)) != len(deferred_ids):
            raise ValueError("包级草稿暂缓的工作项不能重复")
        if set(included_ids).intersection(deferred_ids):
            raise ValueError("同一工作项不能同时纳入草稿和暂缓")

        calculation_ids = [
            item.calculation_result.calculation_id
            for item in self.included_items
        ]
        if len(set(calculation_ids)) != len(calculation_ids):
            raise ValueError("包级草稿不能重复引用金额计算结果")

        for item in self.included_items:
            if (
                item.material_result.task_id != self.task_id
                or item.calculation_result.task_id != self.task_id
            ):
                raise ValueError("包级草稿工作项产物不属于当前任务")

        expected_confirmable = sum(
            item.calculation_result.total_confirmable_amount_fen
            for item in self.included_items
        )
        expected_adjustment = sum(
            item.calculation_result.total_adjustment_amount_fen
            for item in self.included_items
        )
        if self.total_confirmable_amount_fen != expected_confirmable:
            raise ValueError("包级草稿可确认总额与工作项不一致")
        if self.total_adjustment_amount_fen != expected_adjustment:
            raise ValueError("包级草稿拟核减总额与工作项不一致")

        confirmations = {
            item.work_item_id: item
            for item in self.adjustment_confirmations
        }
        if len(confirmations) != len(self.adjustment_confirmations):
            raise ValueError("同一工作项不能重复记录调减确认")
        if not set(confirmations).issubset(included_ids):
            raise ValueError("调减确认只能引用已纳入草稿的工作项")

        for item in self.included_items:
            calculation = item.calculation_result
            confirmation = confirmations.get(item.work_item_id)
            if calculation.adjustment_required:
                if confirmation is None:
                    raise ValueError("存在拟核减金额的工作项必须先取得确认")
                if (
                    confirmation.calculation_id != calculation.calculation_id
                    or confirmation.adjustment_amount_fen
                    != calculation.total_adjustment_amount_fen
                    or confirmation.confirmed_state_version
                    > self.state_version
                ):
                    raise ValueError("调减确认与当前工作项计算结果不一致")
            elif confirmation is not None:
                raise ValueError("没有拟核减金额的工作项不能附带调减确认")

        used_rule_ids = {
            rule_id
            for item in self.included_items
            for requirement in item.material_result.requirements
            for rule_id in requirement.source_rule_ids
        }
        used_rule_ids.update(
            line.rule_id
            for item in self.included_items
            for line in item.calculation_result.lines
        )
        if not used_rule_ids.issubset(self.policy_rule_ids):
            raise ValueError("包级草稿没有完整记录上游使用的制度规则")
        return self


class AgenticDraftReceipt(BaseModel):
    """Evidence that a simulated package draft was created."""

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
    included_work_item_ids: tuple[str, ...] = Field(min_length=1)
    deferred_work_item_ids: tuple[str, ...] = ()
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @model_validator(mode="after")
    def validate_receipt(self) -> Self:
        if self.created_at.tzinfo is None:
            raise ValueError("包级草稿创建时间必须包含时区")
        if len(set(self.included_work_item_ids)) != len(
            self.included_work_item_ids
        ):
            raise ValueError("包级草稿凭据的纳入工作项不能重复")
        if len(set(self.deferred_work_item_ids)) != len(
            self.deferred_work_item_ids
        ):
            raise ValueError("包级草稿凭据的暂缓工作项不能重复")
        if set(self.included_work_item_ids).intersection(
            self.deferred_work_item_ids
        ):
            raise ValueError("包级草稿凭据中的工作项状态不能冲突")
        return self
