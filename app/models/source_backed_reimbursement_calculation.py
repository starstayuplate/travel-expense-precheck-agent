"""Auditable calculation contracts for the PRECHECK source-backed precheck."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_material_check import (
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupResult,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    SourceBackedPrecheckApplication,
)


CalculationStatus = Literal[
    "blocked",
    "calculated_no_adjustment",
    "calculated_adjustment_proposed",
]
CalculationBlockCode = Literal[
    "policy_evidence_unavailable",
    "required_rule_not_retrieved",
    "required_rule_not_executable",
    "materials_not_ready",
    "train_service_type_missing",
    "transport_class_not_allowed",
    "transport_paid_by_other_party",
    "transport_refund_or_change_needs_review",
    "declared_standard_exception_needs_review",
    "lodging_exception_needs_review",
    "meal_exception_needs_review",
    "local_transport_method_undecided",
    "covered_half_days_missing",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedCalculationRequest(_FrozenModel):
    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    application: SourceBackedPrecheckApplication
    policy_lookup_result: SourceBackedPolicyLookupResult
    material_check_result: SourceBackedMaterialCheckResult

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.task_id != self.application.task_id:
            raise ValueError("金额计算task_id必须与申请一致")
        if self.policy_lookup_result.task_id != self.task_id:
            raise ValueError("金额计算使用的制度检索结果必须属于当前任务")
        if self.material_check_result.task_id != self.task_id:
            raise ValueError("金额计算使用的材料检查结果必须属于当前任务")
        if self.material_check_result.work_item_id != self.work_item_id:
            raise ValueError("材料检查结果必须属于当前计算工作项")

        work_item_categories = {
            self.application.transport.work_item_id: "transport",
            self.application.lodging.work_item_id: "lodging",
            self.application.meals.work_item_id: "meals",
            self.application.local_transport.work_item_id: "local_transport",
        }
        category = work_item_categories.get(self.work_item_id)
        if category is None:
            raise ValueError("金额计算工作项必须属于当前申请")
        if self.material_check_result.category != category:
            raise ValueError("材料检查结果类别与计算工作项不一致")
        return self


class CalculationBlocker(_FrozenModel):
    code: CalculationBlockCode
    rule_id: str | None = None
    segment_id: str | None = None


class CalculationOperand(_FrozenModel):
    name: str = Field(min_length=1, max_length=80)
    value: int | str
    unit: Literal[
        "fen",
        "fen_per_person_day",
        "fen_per_regular_meal",
        "fen_per_half_day",
        "person",
        "day",
        "night",
        "meal",
        "half_day",
        "class_code",
    ]
    source: Literal["user_input", "structured_rule"]
    rule_id: str | None = None

    @model_validator(mode="after")
    def validate_rule_source(self) -> Self:
        if (self.source == "structured_rule") != (self.rule_id is not None):
            raise ValueError("结构化规则操作数必须且只能绑定rule_id")
        return self


class SourceBackedCalculationResult(_FrozenModel):
    calculation_id: str = Field(pattern=r"^source-calculation-[0-9a-f]{20}$")
    task_id: str
    work_item_id: str
    category: ExpenseInputCategory
    material_check_id: str = Field(
        pattern=r"^source-material-check-[0-9a-f]{20}$"
    )
    status: CalculationStatus
    claimed_amount_fen: int = Field(ge=0)
    required_rule_ids: tuple[str, ...] = ()
    executed_rule_ids: tuple[str, ...] = ()
    formula_code: str | None = None
    formula_expression: str | None = None
    operands: tuple[CalculationOperand, ...] = ()
    policy_limit_or_entitlement_fen: int | None = Field(default=None, ge=0)
    deduction_fen: int | None = Field(default=None, ge=0)
    proposed_confirmable_amount_fen: int | None = Field(default=None, ge=0)
    proposed_adjustment_fen: int | None = Field(default=None, ge=0)
    requires_user_confirmation: bool = False
    blockers: tuple[CalculationBlocker, ...] = ()

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if len(set(self.required_rule_ids)) != len(self.required_rule_ids):
            raise ValueError("计算所需规则不能重复")
        if len(set(self.executed_rule_ids)) != len(self.executed_rule_ids):
            raise ValueError("已执行规则不能重复")
        calculated_fields = (
            self.formula_code,
            self.formula_expression,
            self.proposed_confirmable_amount_fen,
            self.proposed_adjustment_fen,
        )
        if self.status == "blocked":
            if not self.blockers:
                raise ValueError("阻断结果必须说明原因")
            if self.executed_rule_ids or self.operands or any(
                item is not None for item in calculated_fields
            ):
                raise ValueError("阻断结果不能伪造已执行公式或计算金额")
            if self.requires_user_confirmation:
                raise ValueError("阻断结果不能请求确认核减")
            return self

        if self.blockers:
            raise ValueError("成功计算结果不能携带阻断原因")
        if set(self.required_rule_ids) != set(self.executed_rule_ids):
            raise ValueError("成功计算必须执行全部所需规则")
        if any(item is None for item in calculated_fields):
            raise ValueError("成功计算必须包含完整公式和金额")
        if self.proposed_confirmable_amount_fen > self.claimed_amount_fen:
            raise ValueError("建议确认金额不能超过申报金额")
        expected_adjustment = (
            self.claimed_amount_fen - self.proposed_confirmable_amount_fen
        )
        if self.proposed_adjustment_fen != expected_adjustment:
            raise ValueError("拟核减金额必须等于申报金额减建议确认金额")
        if self.status == "calculated_no_adjustment":
            if self.proposed_adjustment_fen != 0 or self.requires_user_confirmation:
                raise ValueError("无核减结果不能请求用户确认")
        if self.status == "calculated_adjustment_proposed":
            if self.proposed_adjustment_fen <= 0:
                raise ValueError("拟核减结果必须包含正数核减金额")
            if not self.requires_user_confirmation:
                raise ValueError("拟核减必须等待用户确认")
        return self
