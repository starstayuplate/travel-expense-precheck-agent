"""Contracts for a local, source-traceable travel precheck draft."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_material_check import (
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_reimbursement_calculation import (
    SourceBackedCalculationResult,
)


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AdjustmentConfirmation(_FrozenModel):
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    calculation_id: str = Field(pattern=r"^source-calculation-[0-9a-f]{20}$")
    proposed_adjustment_fen: int = Field(gt=0)
    accepted: Literal[True] = True
    confirmation_source: Literal["user"] = "user"


class SourceBackedDraftCreateRequest(_FrozenModel):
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
    application: SourceBackedPrecheckApplication
    material_results: tuple[SourceBackedMaterialCheckResult, ...] = Field(
        min_length=1,
        max_length=4,
    )
    calculation_results: tuple[SourceBackedCalculationResult, ...] = Field(
        min_length=1,
        max_length=4,
    )
    adjustment_confirmations: tuple[AdjustmentConfirmation, ...] = ()

    @model_validator(mode="after")
    def validate_prerequisites(self) -> Self:
        if self.task_id != self.application.task_id:
            raise ValueError("草稿task_id必须与申请一致")
        all_expected = {
            self.application.transport.work_item_id: "transport",
            self.application.lodging.work_item_id: "lodging",
            self.application.meals.work_item_id: "meals",
            self.application.local_transport.work_item_id: "local_transport",
        }
        submitted = set(self.application.effective_submitted_work_item_ids)
        expected = {
            work_item_id: category
            for work_item_id, category in all_expected.items()
            if work_item_id in submitted
        }
        materials = {item.work_item_id: item for item in self.material_results}
        calculations = {
            item.work_item_id: item for item in self.calculation_results
        }
        if set(materials) != set(expected):
            raise ValueError("草稿必须包含本次申报项各自唯一的材料检查结果")
        if set(calculations) != set(expected):
            raise ValueError("草稿必须包含本次申报项各自唯一的金额计算结果")

        claimed_amounts = {
            self.application.transport.work_item_id: (
                self.application.transport.claimed_amount_fen
            ),
            self.application.lodging.work_item_id: (
                self.application.lodging.claimed_amount_fen
            ),
            self.application.meals.work_item_id: (
                self.application.meals.claimed_amount_fen
            ),
            self.application.local_transport.work_item_id: (
                self.application.local_transport.claimed_amount_fen
            ),
        }
        application_material_ids = {
            work_item_id: {
                item.material_id
                for item in self.application.materials
                if item.work_item_id == work_item_id
            }
            for work_item_id in expected
        }
        for work_item_id, category in expected.items():
            material = materials[work_item_id]
            calculation = calculations[work_item_id]
            if material.task_id != self.task_id or calculation.task_id != self.task_id:
                raise ValueError("草稿上游结果必须属于当前任务")
            if material.category != category or calculation.category != category:
                raise ValueError("草稿上游结果类别与工作项不一致")
            if not material.materials_allow_draft_entry:
                raise ValueError("存在未通过材料检查的工作项，不能创建草稿")
            if calculation.status == "blocked":
                raise ValueError("存在未完成金额计算的工作项，不能创建草稿")
            if calculation.material_check_id != material.check_id:
                raise ValueError("金额计算没有使用当前工作项的材料检查结果")
            if calculation.claimed_amount_fen != claimed_amounts[work_item_id]:
                raise ValueError("金额计算的申报金额与当前申请不一致")
            if not set(material.checked_material_ids).issubset(
                application_material_ids[work_item_id]
            ):
                raise ValueError("材料检查结果引用了当前申请之外的材料")

        confirmations = {
            item.calculation_id: item for item in self.adjustment_confirmations
        }
        if len(confirmations) != len(self.adjustment_confirmations):
            raise ValueError("同一金额计算不能重复确认核减")
        adjustment_calculations = {
            item.calculation_id: item
            for item in self.calculation_results
            if item.status == "calculated_adjustment_proposed"
        }
        if set(confirmations) != set(adjustment_calculations):
            raise ValueError("所有且仅有拟核减计算必须取得用户确认")
        for calculation_id, confirmation in confirmations.items():
            calculation = adjustment_calculations[calculation_id]
            if confirmation.work_item_id != calculation.work_item_id:
                raise ValueError("核减确认引用了错误的工作项")
            if (
                confirmation.proposed_adjustment_fen
                != calculation.proposed_adjustment_fen
            ):
                raise ValueError("用户确认的核减金额与计算结果不一致")
        return self


class SourceBackedDraftLine(_FrozenModel):
    work_item_id: str
    category: ExpenseInputCategory
    material_check_id: str
    calculation_id: str
    claimed_amount_fen: int = Field(ge=0)
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(ge=0)
    adjustment_confirmed_by_user: bool
    applied_rule_ids: tuple[str, ...]
    checked_material_ids: tuple[str, ...]

    @model_validator(mode="after")
    def validate_amounts(self) -> Self:
        if self.confirmable_amount_fen + self.adjustment_amount_fen != self.claimed_amount_fen:
            raise ValueError("草稿工作项金额必须保持申报金额守恒")
        if self.adjustment_confirmed_by_user != (self.adjustment_amount_fen > 0):
            raise ValueError("草稿中的核减必须有且仅有用户确认")
        return self


class DraftRuleTrace(_FrozenModel):
    rule_id: str
    rule_version: str
    evidence_ids: tuple[str, ...] = Field(min_length=1)
    source_ids: tuple[str, ...] = Field(min_length=1)
    automatic_execution_allowed: Literal[True] = True


class SourceBackedPrecheckDraft(_FrozenModel):
    status: Literal["local_precheck_draft_created"] = (
        "local_precheck_draft_created"
    )
    draft_id: str = Field(pattern=r"^source-draft-[0-9a-f]{20}$")
    task_id: str
    operation_id: str
    state_version: int = Field(ge=1)
    catalog_version: str
    application_snapshot: SourceBackedPrecheckApplication
    lines: tuple[SourceBackedDraftLine, ...] = Field(min_length=1, max_length=4)
    rule_trace: tuple[DraftRuleTrace, ...] = Field(min_length=1)
    total_claimed_amount_fen: int = Field(ge=0)
    total_confirmable_amount_fen: int = Field(ge=0)
    total_adjustment_amount_fen: int = Field(ge=0)
    confirmed_adjustment_calculation_ids: tuple[str, ...] = ()
    payload_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime
    formal_submission_performed: Literal[False] = False
    payment_performed: Literal[False] = False

    @model_validator(mode="after")
    def validate_artifact(self) -> Self:
        if self.created_at.tzinfo is None:
            raise ValueError("草稿创建时间必须包含时区")
        line_ids = {item.work_item_id for item in self.lines}
        expected_ids = set(
            self.application_snapshot.effective_submitted_work_item_ids
        )
        if len(line_ids) != len(self.lines) or line_ids != expected_ids:
            raise ValueError("草稿必须且只能包含本次实际申报工作项")
        if self.total_claimed_amount_fen != sum(
            item.claimed_amount_fen for item in self.lines
        ):
            raise ValueError("草稿申报总额与工作项不一致")
        if self.total_confirmable_amount_fen != sum(
            item.confirmable_amount_fen for item in self.lines
        ):
            raise ValueError("草稿可确认总额与工作项不一致")
        if self.total_adjustment_amount_fen != sum(
            item.adjustment_amount_fen for item in self.lines
        ):
            raise ValueError("草稿核减总额与工作项不一致")
        if (
            self.total_confirmable_amount_fen + self.total_adjustment_amount_fen
            != self.total_claimed_amount_fen
        ):
            raise ValueError("草稿总金额不守恒")
        return self
