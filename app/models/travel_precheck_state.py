"""Precheck checkpointable state for the travel precheck business flow."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import MaterialCheckResult
from app.models.operation_status import OperationStatusResult
from app.models.policy_lookup import PolicyLookupResult
from app.models.precheck_draft import ConfirmedTripFacts, DraftReceipt
from app.models.reimbursement_calculation import (
    ReimbursementCalculationResult,
)


PrecheckGoal = Literal[
    "policy_query",
    "material_precheck",
    "draft_precheck",
]
PrecheckPhase = Literal[
    "collecting_facts",
    "policy_lookup",
    "materials_check",
    "calculation",
    "awaiting_confirmation",
    "draft_creation",
    "operation_status_check",
    "completed",
    "stopped",
]
PrecheckBusinessOutcome = Literal[
    "policy_answered",
    "materials_complete",
    "materials_incomplete",
    "draft_created",
    "adjustment_declined",
    "needs_review",
    "failed",
]
PrecheckStopReason = Literal[
    "awaiting_user_input",
    "completed",
    "insufficient_evidence",
    "conflict_needs_review",
    "permission_denied",
    "tool_failed",
]
PendingUserField = Literal[
    "traveler_role",
    "destination",
    "funding_type",
    "trip_dates",
    "purpose",
    "adjustment_confirmation",
]


class TravelPrecheckState(BaseModel):
    """Program-owned state; an Agent may propose actions but not edit it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    goal: PrecheckGoal
    phase: PrecheckPhase
    state_version: int = Field(default=1, ge=1)
    confirmed_facts: ConfirmedTripFacts | None = None
    pending_user_fields: tuple[PendingUserField, ...] = ()
    policy_result: PolicyLookupResult | None = None
    material_result: MaterialCheckResult | None = None
    calculation_result: ReimbursementCalculationResult | None = None
    adjustment_confirmed: bool = False
    operation_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    operation_state_version: int | None = Field(default=None, ge=1)
    create_response_timed_out: bool = False
    draft_attempts: int = Field(default=0, ge=0, le=2)
    status_checks: int = Field(default=0, ge=0, le=2)
    operation_status_result: OperationStatusResult | None = None
    draft_receipt: DraftReceipt | None = None
    business_outcome: PrecheckBusinessOutcome | None = None
    stop_reason: PrecheckStopReason | None = None

    @model_validator(mode="after")
    def validate_task_artifacts(self) -> Self:
        artifacts = (
            self.policy_result,
            self.material_result,
            self.calculation_result,
            self.draft_receipt,
        )
        if any(
            artifact is not None and artifact.task_id != self.task_id
            for artifact in artifacts
        ):
            raise ValueError("任务产物必须属于当前任务")
        if (
            self.material_result is not None
            and self.calculation_result is not None
            and self.calculation_result.material_check_id
            != self.material_result.check_id
        ):
            raise ValueError("金额计算必须引用当前材料检查结果")
        if self.operation_status_result is not None:
            if self.operation_id is None:
                raise ValueError("操作状态必须关联程序生成的operation ID")
            if (
                self.operation_status_result.operation_id
                != self.operation_id
            ):
                raise ValueError("操作状态不属于当前operation ID")
        if (self.operation_id is None) != (
            self.operation_state_version is None
        ):
            raise ValueError("operation ID与操作状态版本必须同时存在")
        if (
            self.operation_state_version is not None
            and self.operation_state_version > self.state_version
        ):
            raise ValueError("操作状态版本不能超过当前任务状态版本")
        if self.draft_receipt is not None:
            if self.operation_id != self.draft_receipt.operation_id:
                raise ValueError("草稿凭据不属于当前operation ID")
            if (
                self.calculation_result is None
                or self.draft_receipt.calculation_id
                != self.calculation_result.calculation_id
            ):
                raise ValueError("草稿凭据必须引用当前金额计算结果")
        return self

    @model_validator(mode="after")
    def validate_waiting_and_terminal_state(self) -> Self:
        if len(set(self.pending_user_fields)) != len(
            self.pending_user_fields
        ):
            raise ValueError("待用户补充字段不能重复")

        if self.phase == "collecting_facts":
            if not self.pending_user_fields:
                raise ValueError("收集事实阶段必须标明待补充字段")
            if self.stop_reason != "awaiting_user_input":
                raise ValueError("收集事实阶段必须等待用户输入")
        elif self.phase == "awaiting_confirmation":
            if self.pending_user_fields != ("adjustment_confirmation",):
                raise ValueError("金额确认阶段只能等待调减确认")
            if self.stop_reason != "awaiting_user_input":
                raise ValueError("金额确认阶段必须等待用户输入")
        elif self.pending_user_fields:
            raise ValueError("当前阶段不能保留待用户补充字段")

        active_phases = {
            "policy_lookup",
            "materials_check",
            "calculation",
            "draft_creation",
            "operation_status_check",
        }
        if self.phase in active_phases and self.stop_reason is not None:
            raise ValueError("执行中的任务不能设置停止原因")
        if self.phase == "completed":
            if self.stop_reason != "completed":
                raise ValueError("完成阶段必须使用completed停止原因")
            if self.business_outcome not in {
                "policy_answered",
                "materials_complete",
                "materials_incomplete",
                "draft_created",
                "adjustment_declined",
            }:
                raise ValueError("完成阶段必须有明确业务结果")
        elif self.phase == "stopped":
            if self.stop_reason in {None, "awaiting_user_input", "completed"}:
                raise ValueError("停止阶段必须说明失败或人工复核原因")
            if self.business_outcome not in {"needs_review", "failed"}:
                raise ValueError("停止阶段的业务结果不合法")
        elif self.business_outcome is not None:
            raise ValueError("非终态不能提前写入业务结果")
        return self

    @model_validator(mode="after")
    def validate_business_prerequisites(self) -> Self:
        if (
            self.goal in {"material_precheck", "draft_precheck"}
            and self.phase != "collecting_facts"
            and self.confirmed_facts is None
        ):
            raise ValueError("材料或草稿预审必须先确认差旅事实")

        post_policy_phases = {
            "materials_check",
            "calculation",
            "awaiting_confirmation",
            "draft_creation",
            "operation_status_check",
        }
        if self.phase in post_policy_phases:
            if (
                self.policy_result is None
                or self.policy_result.execution_status != "verified"
            ):
                raise ValueError("进入业务执行前必须取得已核验制度规则")
            if not self.policy_result.material_rules:
                raise ValueError("材料检查必须取得已核验材料规则")

        post_material_phases = {
            "calculation",
            "awaiting_confirmation",
            "draft_creation",
            "operation_status_check",
        }
        if self.phase in post_material_phases:
            if (
                self.material_result is None
                or self.material_result.status != "complete"
            ):
                raise ValueError("金额和草稿步骤要求材料检查完整")
            if not self.policy_result.numeric_rules:
                raise ValueError("金额计算必须取得已核验数字规则")

        post_calculation_phases = {
            "awaiting_confirmation",
            "draft_creation",
            "operation_status_check",
        }
        if self.phase in post_calculation_phases:
            if self.calculation_result is None:
                raise ValueError("创建草稿前必须完成金额计算")

        if self.phase == "awaiting_confirmation":
            if (
                not self.calculation_result.adjustment_required
                or self.adjustment_confirmed
            ):
                raise ValueError("仅未确认的金额调减可以等待用户确认")

        if self.phase in {"draft_creation", "operation_status_check"}:
            if (
                self.calculation_result.adjustment_required
                and not self.adjustment_confirmed
            ):
                raise ValueError("金额调减未确认，不能进入草稿操作")
            if self.operation_id is None:
                raise ValueError("草稿操作必须使用程序生成的operation ID")

        if self.phase == "operation_status_check":
            if not self.create_response_timed_out:
                raise ValueError("只有创建响应超时后才能回查状态")
            if self.draft_receipt is not None:
                raise ValueError("已有草稿凭据时不应继续回查")

        if self.create_response_timed_out and self.operation_id is None:
            raise ValueError("创建响应超时必须保留operation ID")
        return self

    @model_validator(mode="after")
    def validate_completed_outcome(self) -> Self:
        if self.phase != "completed":
            return self
        allowed_by_goal = {
            "policy_query": {"policy_answered"},
            "material_precheck": {
                "materials_complete",
                "materials_incomplete",
            },
            "draft_precheck": {
                "materials_incomplete",
                "draft_created",
                "adjustment_declined",
            },
        }
        if self.business_outcome not in allowed_by_goal[self.goal]:
            raise ValueError("业务结果与用户目标不一致")
        if (
            self.business_outcome == "draft_created"
            and self.draft_receipt is None
        ):
            raise ValueError("草稿创建完成必须保留草稿凭据")
        return self
