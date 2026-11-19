"""Program-owned state for the source-backed V2 precheck Agent."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_material_check import (
    SourceBackedMaterialCheckResult,
)
from app.models.source_backed_operation_status import (
    SourceBackedDraftStatusReceipt,
    SourceBackedOperationStatusResult,
)
from app.models.source_backed_agent_action import UserInputKind
from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupResult,
)
from app.models.source_backed_precheck_draft import (
    AdjustmentConfirmation,
    SourceBackedPrecheckDraft,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    SourceBackedPrecheckApplication,
)
from app.models.source_backed_reimbursement_calculation import (
    SourceBackedCalculationResult,
)


SourceBackedAgentStatus = Literal[
    "active",
    "awaiting_user_input",
    "draft_creation",
    "operation_status_check",
    "completed",
    "human_review",
    "stopped",
]
SourceBackedWorkItemDisposition = Literal[
    "active",
    "ready_for_draft",
    "human_review",
    "included_in_draft",
]
SourceBackedAdjustmentStatus = Literal[
    "not_applicable",
    "not_required",
    "pending_confirmation",
    "accepted",
    "declined",
]
MaterialGapStrategy = Literal[
    "request_supplement",
    "route_to_review",
]
SourceBackedAgentErrorCode = Literal[
    "draft_prerequisite_error",
    "draft_operation_conflict",
]


def derive_source_backed_package_status(
    dispositions: Iterable[SourceBackedWorkItemDisposition],
) -> Literal["active", "human_review"]:
    """Close the package only after every item has reached a safe disposition."""

    values = tuple(dispositions)
    resolved = {"ready_for_draft", "human_review", "included_in_draft"}
    if (
        values
        and "human_review" in values
        and all(value in resolved for value in values)
    ):
        return "human_review"
    return "active"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedPendingUserRequest(_FrozenModel):
    request_id: str = Field(pattern=r"^source-user-[0-9a-f]{20}$")
    candidate_id: str = Field(pattern=r"^source-cand-[0-9a-f]{24}$")
    input_kind: UserInputKind
    target_work_item_ids: tuple[str, ...] = Field(min_length=1)
    created_state_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_targets(self) -> Self:
        if len(set(self.target_work_item_ids)) != len(self.target_work_item_ids):
            raise ValueError("待用户请求的工作项不能重复")
        return self


class SourceBackedWorkItemState(_FrozenModel):
    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    category: ExpenseInputCategory
    material_policy_result: SourceBackedPolicyLookupResult | None = None
    material_result: SourceBackedMaterialCheckResult | None = None
    calculation_policy_result: SourceBackedPolicyLookupResult | None = None
    calculation_result: SourceBackedCalculationResult | None = None
    adjustment_status: SourceBackedAdjustmentStatus = "not_applicable"
    adjustment_confirmation: AdjustmentConfirmation | None = None
    disposition: SourceBackedWorkItemDisposition = "active"
    last_changed_version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_artifact_chain(self) -> Self:
        if self.material_result is not None:
            if self.material_policy_result is None:
                raise ValueError("材料检查结果必须绑定材料制度检索结果")
            if self.material_result.work_item_id != self.work_item_id:
                raise ValueError("材料检查结果引用了错误的工作项")
            if self.material_result.category != self.category:
                raise ValueError("材料检查结果类别与工作项不一致")
        if self.calculation_policy_result is not None and self.material_result is None:
            raise ValueError("材料检查前不能查询金额计算规则")
        if self.calculation_result is not None:
            if self.calculation_policy_result is None or self.material_result is None:
                raise ValueError("金额计算必须绑定制度检索和材料检查结果")
            if self.calculation_result.work_item_id != self.work_item_id:
                raise ValueError("金额计算结果引用了错误的工作项")
            if self.calculation_result.category != self.category:
                raise ValueError("金额计算结果类别与工作项不一致")
            if self.calculation_result.material_check_id != self.material_result.check_id:
                raise ValueError("金额计算没有使用当前材料检查结果")
        return self

    @model_validator(mode="after")
    def validate_adjustment_and_disposition(self) -> Self:
        calculation = self.calculation_result
        if calculation is None or calculation.status == "blocked":
            if self.adjustment_status != "not_applicable":
                raise ValueError("没有成功计算时不能记录核减确认状态")
            if self.adjustment_confirmation is not None:
                raise ValueError("没有成功计算时不能保存核减确认")
        elif calculation.status == "calculated_no_adjustment":
            if self.adjustment_status != "not_required":
                raise ValueError("无核减计算必须标记为not_required")
            if self.adjustment_confirmation is not None:
                raise ValueError("无核减计算不能保存用户确认")
        else:
            if self.adjustment_status not in {
                "pending_confirmation",
                "accepted",
                "declined",
            }:
                raise ValueError("拟核减计算必须记录用户处理状态")
            if self.adjustment_status == "accepted":
                confirmation = self.adjustment_confirmation
                if confirmation is None:
                    raise ValueError("接受核减必须保存用户确认")
                if (
                    confirmation.work_item_id != self.work_item_id
                    or confirmation.calculation_id != calculation.calculation_id
                    or confirmation.proposed_adjustment_fen
                    != calculation.proposed_adjustment_fen
                ):
                    raise ValueError("核减确认与当前金额计算不一致")
            elif self.adjustment_confirmation is not None:
                raise ValueError("核减未接受时不能保存接受确认")

        if self.disposition in {"ready_for_draft", "included_in_draft"}:
            if calculation is None or calculation.status == "blocked":
                raise ValueError("未完成金额计算的工作项不能进入草稿")
            if self.adjustment_status not in {"not_required", "accepted"}:
                raise ValueError("核减未确认的工作项不能进入草稿")
            if self.material_result is None or not self.material_result.materials_allow_draft_entry:
                raise ValueError("材料未通过的工作项不能进入草稿")
        return self


class SourceBackedAgentState(_FrozenModel):
    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    state_version: int = Field(default=1, ge=1)
    status: SourceBackedAgentStatus = "active"
    material_gap_strategy: MaterialGapStrategy = "request_supplement"
    application: SourceBackedPrecheckApplication
    work_items: tuple[SourceBackedWorkItemState, ...] = Field(
        min_length=1,
        max_length=4,
    )
    pending_user_request: SourceBackedPendingUserRequest | None = None
    draft_operation_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    draft: SourceBackedPrecheckDraft | None = None
    draft_receipt: SourceBackedDraftStatusReceipt | None = None
    operation_status_result: SourceBackedOperationStatusResult | None = None
    last_error_code: SourceBackedAgentErrorCode | None = None

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.task_id != self.application.task_id:
            raise ValueError("Agent状态task_id必须与申请一致")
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
        actual = {item.work_item_id: item.category for item in self.work_items}
        if actual != expected:
            raise ValueError("Agent状态必须与本次实际申报工作项完全一致")
        if any(
            item.last_changed_version > self.state_version
            for item in self.work_items
        ):
            raise ValueError("工作项版本不能超过任务状态版本")
        for item in self.work_items:
            for artifact in (
                item.material_policy_result,
                item.material_result,
                item.calculation_policy_result,
                item.calculation_result,
            ):
                if artifact is not None and artifact.task_id != self.task_id:
                    raise ValueError("工作项产物必须属于当前任务")
        return self

    @model_validator(mode="after")
    def validate_draft_state(self) -> Self:
        if self.status == "awaiting_user_input":
            if self.pending_user_request is None:
                raise ValueError("等待用户输入时必须保存请求")
            if (
                self.pending_user_request.created_state_version
                != self.state_version
            ):
                raise ValueError("待用户请求必须由当前状态版本创建")
            known_ids = {item.work_item_id for item in self.work_items}
            if not set(
                self.pending_user_request.target_work_item_ids
            ).issubset(known_ids):
                raise ValueError("待用户请求引用了未知工作项")
        elif self.pending_user_request is not None:
            raise ValueError("非等待阶段不能保留待用户请求")
        if self.draft is not None:
            if self.draft.task_id != self.task_id:
                raise ValueError("草稿必须属于当前任务")
            if self.draft_operation_id != self.draft.operation_id:
                raise ValueError("草稿与状态中的operation_id不一致")
        if self.draft_receipt is not None:
            if self.draft_operation_id is None:
                raise ValueError("草稿回执必须绑定operation_id")
            if self.draft_receipt.task_id != self.task_id:
                raise ValueError("草稿回执必须属于当前任务")
            if self.draft_receipt.state_version > self.state_version:
                raise ValueError("草稿回执版本不能超过当前状态版本")
            if self.draft is not None and (
                self.draft_receipt.draft_id != self.draft.draft_id
                or self.draft_receipt.payload_hash != self.draft.payload_hash
            ):
                raise ValueError("完整草稿与精简回执不一致")
        if self.operation_status_result is not None:
            if self.draft_operation_id != self.operation_status_result.operation_id:
                raise ValueError("状态回查结果与草稿operation_id不一致")
        if self.status == "operation_status_check" and self.draft_operation_id is None:
            raise ValueError("操作状态回查阶段必须保存operation_id")
        if self.status == "completed":
            if self.draft_receipt is None:
                raise ValueError("完成状态必须保存本地预审草稿回执")
            if any(
                item.disposition != "included_in_draft"
                for item in self.work_items
            ):
                raise ValueError("完成状态的全部申报工作项必须均已纳入草稿")
        if (self.status == "stopped") != (self.last_error_code is not None):
            raise ValueError("只有异常停止状态才能保存错误代码")
        return self


def initialize_source_backed_agent_state(
    application: SourceBackedPrecheckApplication,
) -> SourceBackedAgentState:
    """Create initial state for only the work items submitted this time."""

    categories = {
        application.transport.work_item_id: "transport",
        application.lodging.work_item_id: "lodging",
        application.meals.work_item_id: "meals",
        application.local_transport.work_item_id: "local_transport",
    }

    return SourceBackedAgentState(
        task_id=application.task_id,
        application=application,
        work_items=tuple(
            SourceBackedWorkItemState(
                work_item_id=work_item_id,
                category=categories[work_item_id],
            )
            for work_item_id in application.effective_submitted_work_item_ids
        ),
    )
