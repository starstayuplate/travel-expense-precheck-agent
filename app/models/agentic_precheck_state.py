"""Multi-work-item state contracts for the PRECHECK-AGENT-01 precheck."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.agentic_precheck_draft import AgenticDraftReceipt
from app.models.material_check import MaterialCheckResult
from app.models.policy_lookup import PolicyLookupResult
from app.models.reimbursement_calculation import (
    ExpenseCategory,
    ReimbursementCalculationResult,
)


WorkItemPolicyStatus = Literal[
    "not_started",
    "verified",
    "needs_review",
    "failed",
]
WorkItemMaterialStatus = Literal[
    "not_started",
    "complete",
    "incomplete",
    "needs_review",
]
WorkItemCalculationStatus = Literal["not_started", "completed"]
WorkItemAdjustmentStatus = Literal[
    "not_applicable",
    "pending_confirmation",
    "confirmed",
    "declined",
]
WorkItemDisposition = Literal[
    "active",
    "ready_for_draft",
    "deferred",
    "human_review",
    "included_in_draft",
]
WorkItemPendingFact = Literal[
    "designated_hotel_proof",
    "organizer_provided_meals",
]
WorkItemRiskFlag = Literal["suspected_duplicate"]
WorkItemResolutionReason = Literal[
    "suspected_duplicate",
    "missing_evidence",
    "policy_conflict",
    "adjustment_declined",
    "user_preference",
]
AgenticTaskStatus = Literal[
    "active",
    "awaiting_user_input",
    "draft_creation",
    "operation_status_check",
    "completed",
    "stopped",
]
AgenticBusinessOutcome = Literal[
    "draft_created",
    "no_eligible_items",
    "needs_review",
    "failed",
]
AgenticStopReason = Literal[
    "awaiting_user_input",
    "completed",
    "permission_denied",
    "tool_failed",
    "no_legal_actions",
    "conflict_needs_review",
]


class AgenticTaskPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    minimize_user_interruptions: bool = True
    allow_defer_nonblocking_items: bool = True
    forbid_auto_approve_risky_items: bool = True


class ResolvedWorkItemFact(BaseModel):
    """One user-confirmed fact stored on its scoped work item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: WorkItemPendingFact
    value: bool | int

    @model_validator(mode="after")
    def validate_typed_value(self) -> Self:
        if self.field == "designated_hotel_proof":
            if type(self.value) is not bool:
                raise ValueError("指定酒店证明事实必须是布尔值")
        elif type(self.value) is not int or not 0 <= self.value <= 366:
            raise ValueError("主办方承担餐食数量必须是0到366的整数")
        return self


class UserFactResponseItem(BaseModel):
    """A typed answer for one field in the pending combined request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    field: WorkItemPendingFact
    value: bool | int

    @model_validator(mode="after")
    def validate_typed_value(self) -> Self:
        ResolvedWorkItemFact(field=self.field, value=self.value)
        return self


class PendingUserFactResponse(BaseModel):
    """The complete response to one program-created combined request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    items: tuple[UserFactResponseItem, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_items(self) -> Self:
        keys = [(item.work_item_id, item.field) for item in self.items]
        if len(set(keys)) != len(keys):
            raise ValueError("同一工作项事实不能重复回答")
        return self


class CompletedAdjustmentConfirmation(BaseModel):
    """An accepted adjustment tied to one exact calculation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    calculation_id: str = Field(min_length=1, max_length=80)
    adjustment_amount_fen: int = Field(gt=0)
    confirmed_state_version: int = Field(ge=1)


class PrecheckWorkItemState(BaseModel):
    """Independent progress and governed artifacts for one expense item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    expense_category: ExpenseCategory
    policy_status: WorkItemPolicyStatus = "not_started"
    policy_result: PolicyLookupResult | None = None
    material_status: WorkItemMaterialStatus = "not_started"
    material_result: MaterialCheckResult | None = None
    calculation_status: WorkItemCalculationStatus = "not_started"
    calculation_result: ReimbursementCalculationResult | None = None
    pending_fact_fields: tuple[WorkItemPendingFact, ...] = ()
    resolved_facts: tuple[ResolvedWorkItemFact, ...] = ()
    risk_flags: tuple[WorkItemRiskFlag, ...] = ()
    adjustment_status: WorkItemAdjustmentStatus = "not_applicable"
    adjustment_confirmation: CompletedAdjustmentConfirmation | None = None
    disposition: WorkItemDisposition = "active"
    resolution_reason: WorkItemResolutionReason | None = None
    last_changed_version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_unique_codes(self) -> Self:
        if len(set(self.pending_fact_fields)) != len(
            self.pending_fact_fields
        ):
            raise ValueError("工作项待补充事实不能重复")
        if len(set(self.risk_flags)) != len(self.risk_flags):
            raise ValueError("工作项风险标记不能重复")
        resolved_fields = [fact.field for fact in self.resolved_facts]
        if len(set(resolved_fields)) != len(resolved_fields):
            raise ValueError("工作项已确认事实不能重复")
        if set(resolved_fields).intersection(self.pending_fact_fields):
            raise ValueError("同一事实不能同时处于待补充和已确认状态")

        allowed_fields = {
            "lodging": {"designated_hotel_proof"},
            "meals": {"organizer_provided_meals"},
        }.get(self.expense_category, set())
        if not set((*self.pending_fact_fields, *resolved_fields)).issubset(
            allowed_fields
        ):
            raise ValueError("工作项事实字段与费用类别不一致")
        return self

    @model_validator(mode="after")
    def validate_policy_state(self) -> Self:
        if self.policy_status == "not_started":
            if self.policy_result is not None:
                raise ValueError("制度尚未查询时不能保存制度结果")
        else:
            if self.policy_result is None:
                raise ValueError("制度状态必须有对应制度结果")
            expected = {
                "verified": "verified",
                "needs_review": "conflict_needs_review",
                "failed": "insufficient_evidence",
            }[self.policy_status]
            if self.policy_result.execution_status != expected:
                raise ValueError("工作项制度状态与制度结果不一致")

        if self.policy_status != "verified" and (
            self.material_status != "not_started"
            or self.material_result is not None
            or self.calculation_status != "not_started"
            or self.calculation_result is not None
        ):
            raise ValueError("未取得已核验制度规则时不能检查或计算")
        if (
            self.policy_status == "needs_review"
            and self.disposition != "human_review"
        ):
            raise ValueError("制度冲突工作项必须转人工复核")
        return self

    @model_validator(mode="after")
    def validate_material_and_calculation_state(self) -> Self:
        if self.material_status == "not_started":
            if self.material_result is not None:
                raise ValueError("材料尚未检查时不能保存材料结果")
        else:
            if self.material_result is None:
                raise ValueError("材料状态必须有对应材料检查结果")
            if self.material_result.status != self.material_status:
                raise ValueError("工作项材料状态与材料结果不一致")

        if self.calculation_status == "not_started":
            if self.calculation_result is not None:
                raise ValueError("金额尚未计算时不能保存计算结果")
        else:
            if self.calculation_result is None:
                raise ValueError("金额完成状态必须有计算结果")
            if self.material_status != "complete":
                raise ValueError("材料未完成时不能计算金额")
            if (
                self.material_result is None
                or self.calculation_result.material_check_id
                != self.material_result.check_id
            ):
                raise ValueError("计算结果必须引用当前材料检查结果")
        return self

    @model_validator(mode="after")
    def validate_adjustment_and_disposition(self) -> Self:
        if self.calculation_result is None:
            if self.adjustment_status != "not_applicable":
                raise ValueError("没有计算结果时不能设置调减状态")
            if self.adjustment_confirmation is not None:
                raise ValueError("没有计算结果时不能保存调减确认")
        elif self.calculation_result.adjustment_required:
            if self.adjustment_status not in {
                "pending_confirmation",
                "confirmed",
                "declined",
            }:
                raise ValueError("存在拟核减金额时必须记录确认状态")
            if self.adjustment_status == "confirmed":
                confirmation = self.adjustment_confirmation
                if confirmation is None:
                    raise ValueError("已确认调减必须保存确认记录")
                if (
                    confirmation.calculation_id
                    != self.calculation_result.calculation_id
                    or confirmation.adjustment_amount_fen
                    != self.calculation_result.total_adjustment_amount_fen
                ):
                    raise ValueError("调减确认记录与金额计算结果不一致")
            elif self.adjustment_confirmation is not None:
                raise ValueError("调减尚未确认时不能保存确认记录")
        elif (
            self.adjustment_status != "not_applicable"
            or self.adjustment_confirmation is not None
        ):
            raise ValueError("无需调减时不能设置确认状态")

        resolved = self.disposition in {"deferred", "human_review"}
        if resolved != (self.resolution_reason is not None):
            raise ValueError("暂缓或人工复核状态必须且只能包含处置原因")
        if resolved and self.pending_fact_fields:
            raise ValueError("已处置工作项不能继续保留待补充事实")
        if self.adjustment_status == "declined" and (
            self.disposition != "deferred"
            or self.resolution_reason != "adjustment_declined"
        ):
            raise ValueError("拒绝调减的工作项必须按对应原因暂缓")

        if self.disposition in {"ready_for_draft", "included_in_draft"}:
            if self.risk_flags:
                raise ValueError("仍有风险标记的工作项不能进入草稿")
            if (
                self.calculation_status != "completed"
                or self.material_status != "complete"
            ):
                raise ValueError("进入草稿的工作项必须完成材料和金额步骤")
            if self.adjustment_status not in {
                "not_applicable",
                "confirmed",
            }:
                raise ValueError("调减未确认的工作项不能进入草稿")
        return self


class PendingFactRequestItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    field: WorkItemPendingFact


class PendingUserFactRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    items: tuple[PendingFactRequestItem, ...] = Field(min_length=1)
    created_state_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_unique_items(self) -> Self:
        keys = [(item.work_item_id, item.field) for item in self.items]
        if len(set(keys)) != len(keys):
            raise ValueError("同一工作项事实不能重复询问")
        return self


class PendingAdjustmentConfirmation(BaseModel):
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
    claimed_amount_fen: int = Field(ge=0)
    confirmable_amount_fen: int = Field(ge=0)
    adjustment_amount_fen: int = Field(gt=0)
    created_state_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_amounts(self) -> Self:
        if (
            self.claimed_amount_fen - self.confirmable_amount_fen
            != self.adjustment_amount_fen
        ):
            raise ValueError("调减确认金额不一致")
        return self


class AdjustmentConfirmationResponse(BaseModel):
    """The user's explicit answer to the current adjustment request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    accepted: bool


class AgenticPrecheckState(BaseModel):
    """Program-owned package state; there is no single tool phase."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    state_version: int = Field(default=1, ge=1)
    status: AgenticTaskStatus = "active"
    preferences: AgenticTaskPreferences = AgenticTaskPreferences()
    work_items: tuple[PrecheckWorkItemState, ...] = Field(min_length=1)
    pending_user_request: PendingUserFactRequest | None = None
    pending_adjustment_confirmation: (
        PendingAdjustmentConfirmation | None
    ) = None
    draft_operation_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    draft_operation_state_version: int | None = Field(default=None, ge=1)
    draft_receipt: AgenticDraftReceipt | None = None
    business_outcome: AgenticBusinessOutcome | None = None
    stop_reason: AgenticStopReason | None = None

    @model_validator(mode="after")
    def validate_work_items(self) -> Self:
        ids = [item.work_item_id for item in self.work_items]
        if len(set(ids)) != len(ids):
            raise ValueError("费用工作项ID不能重复")
        if any(
            item.last_changed_version > self.state_version
            for item in self.work_items
        ):
            raise ValueError("工作项版本不能超过任务状态版本")
        if any(
            item.adjustment_confirmation is not None
            and item.adjustment_confirmation.confirmed_state_version
            > self.state_version
            for item in self.work_items
        ):
            raise ValueError("调减确认版本不能超过任务状态版本")
        for item in self.work_items:
            artifacts = (
                item.policy_result,
                item.material_result,
                item.calculation_result,
            )
            if any(
                artifact is not None and artifact.task_id != self.task_id
                for artifact in artifacts
            ):
                raise ValueError("工作项产物必须属于当前任务")
        return self

    @model_validator(mode="after")
    def validate_pending_user_state(self) -> Self:
        pending_count = sum(
            request is not None
            for request in (
                self.pending_user_request,
                self.pending_adjustment_confirmation,
            )
        )
        if self.status == "awaiting_user_input":
            if pending_count != 1:
                raise ValueError("等待用户阶段必须且只能有一个待处理请求")
            if self.stop_reason != "awaiting_user_input":
                raise ValueError("等待用户阶段必须使用对应停止原因")
        elif pending_count:
            raise ValueError("非等待用户阶段不能保留待处理请求")

        items_by_id = {item.work_item_id: item for item in self.work_items}
        if self.pending_user_request is not None:
            if (
                self.pending_user_request.created_state_version
                > self.state_version
            ):
                raise ValueError("用户请求版本不能超过任务状态版本")
            for request_item in self.pending_user_request.items:
                item = items_by_id.get(request_item.work_item_id)
                if item is None:
                    raise ValueError("用户请求引用了未知工作项")
                if request_item.field not in item.pending_fact_fields:
                    raise ValueError("用户请求字段不属于工作项待补充事实")

        if self.pending_adjustment_confirmation is not None:
            request = self.pending_adjustment_confirmation
            item = items_by_id.get(request.work_item_id)
            if item is None:
                raise ValueError("调减确认引用了未知工作项")
            if item.adjustment_status != "pending_confirmation":
                raise ValueError("调减确认必须对应等待确认的工作项")
            if request.created_state_version > self.state_version:
                raise ValueError("调减确认版本不能超过任务状态版本")
            calculation = item.calculation_result
            if calculation is None or (
                request.claimed_amount_fen
                != calculation.total_claimed_amount_fen
                or request.confirmable_amount_fen
                != calculation.total_confirmable_amount_fen
                or request.adjustment_amount_fen
                != calculation.total_adjustment_amount_fen
            ):
                raise ValueError("调减确认请求与工作项计算结果不一致")

        pending_adjustment_ids = {
            item.work_item_id
            for item in self.work_items
            if item.adjustment_status == "pending_confirmation"
        }
        requested_adjustment_ids = (
            {self.pending_adjustment_confirmation.work_item_id}
            if self.pending_adjustment_confirmation is not None
            else set()
        )
        if pending_adjustment_ids != requested_adjustment_ids:
            raise ValueError("待确认调减工作项必须且只能对应当前确认请求")
        return self

    @model_validator(mode="after")
    def validate_draft_operation_state(self) -> Self:
        operation_values = (
            self.draft_operation_id,
            self.draft_operation_state_version,
        )
        if (operation_values[0] is None) != (operation_values[1] is None):
            raise ValueError("草稿operation ID和固定状态版本必须同时存在")
        if (
            self.draft_operation_state_version is not None
            and self.draft_operation_state_version > self.state_version
        ):
            raise ValueError("草稿固定状态版本不能超过任务状态版本")
        if self.status in {"draft_creation", "operation_status_check"} and (
            self.draft_operation_id is None
        ):
            raise ValueError("草稿创建或回查阶段必须固定operation ID")
        if self.status in {"active", "awaiting_user_input"} and (
            self.draft_operation_id is not None
        ):
            raise ValueError("草稿操作开始前不能提前保存operation ID")
        if self.status != "completed" and self.draft_receipt is not None:
            raise ValueError("任务完成前不能保存草稿回执")
        if self.status == "completed":
            if (
                self.business_outcome == "draft_created"
                and self.draft_operation_id is None
            ):
                raise ValueError("草稿创建完成状态必须保留operation ID")
            if self.business_outcome == "draft_created":
                receipt = self.draft_receipt
                if receipt is None:
                    raise ValueError("草稿创建完成状态必须保存草稿回执")
                if (
                    receipt.task_id != self.task_id
                    or receipt.operation_id != self.draft_operation_id
                    or receipt.state_version
                    != self.draft_operation_state_version
                ):
                    raise ValueError("草稿回执与任务固定操作不一致")
                included_ids = tuple(
                    sorted(
                        item.work_item_id
                        for item in self.work_items
                        if item.disposition == "included_in_draft"
                    )
                )
                deferred_ids = tuple(
                    sorted(
                        item.work_item_id
                        for item in self.work_items
                        if item.disposition in {"deferred", "human_review"}
                    )
                )
                if (
                    receipt.included_work_item_ids != included_ids
                    or receipt.deferred_work_item_ids != deferred_ids
                ):
                    raise ValueError("草稿回执与最终工作项处置不一致")
            if (
                self.business_outcome == "no_eligible_items"
                and (
                    self.draft_operation_id is not None
                    or self.draft_receipt is not None
                )
            ):
                raise ValueError("无可处理项结果不能包含草稿operation ID")
        return self

    @model_validator(mode="after")
    def validate_task_terminal_state(self) -> Self:
        if self.status in {
            "active",
            "draft_creation",
            "operation_status_check",
        }:
            if self.business_outcome is not None or self.stop_reason is not None:
                raise ValueError("活动任务不能提前设置业务结果或停止原因")
        elif self.status == "awaiting_user_input":
            if self.business_outcome is not None:
                raise ValueError("等待用户时不能提前设置业务结果")
        elif self.status == "completed":
            if self.stop_reason != "completed":
                raise ValueError("完成任务必须使用completed停止原因")
            if self.business_outcome not in {
                "draft_created",
                "no_eligible_items",
            }:
                raise ValueError("完成任务必须有成功或无可处理项结果")
        else:
            if self.stop_reason in {None, "awaiting_user_input", "completed"}:
                raise ValueError("停止任务必须说明失败或人工复核原因")
            if self.business_outcome not in {"needs_review", "failed"}:
                raise ValueError("停止任务业务结果不合法")
        return self
