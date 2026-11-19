"""Host-enumerated action contracts for the source-backed V2 Agent."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


SourceBackedActionType = Literal[
    "lookup_policy",
    "check_materials",
    "calculate_reimbursement",
    "request_user_input",
    "request_human_review",
    "create_draft",
    "get_operation_status",
]
PolicyPurpose = Literal["material_requirements", "calculation_rules"]
UserInputKind = Literal[
    "missing_structured_fact",
    "material_supplement",
    "adjustment_confirmation",
]
SourceBackedSelectionReason = Literal[
    "advance_unblocked_item",
    "resolve_required_fact",
    "minimize_user_interruptions",
    "resolve_governance_block",
    "complete_package_draft",
    "recover_ambiguous_write",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedCandidateAction(_FrozenModel):
    candidate_id: str = Field(pattern=r"^source-cand-[0-9a-f]{24}$")
    task_id: str
    state_version: int = Field(ge=1)
    action_type: SourceBackedActionType
    target_work_item_ids: tuple[str, ...] = ()
    policy_purpose: PolicyPurpose | None = None
    requested_rule_ids: tuple[str, ...] = ()
    user_input_kind: UserInputKind | None = None
    allowed_reason_codes: tuple[SourceBackedSelectionReason, ...] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if len(set(self.target_work_item_ids)) != len(self.target_work_item_ids):
            raise ValueError("候选动作目标工作项不能重复")
        if len(set(self.requested_rule_ids)) != len(self.requested_rule_ids):
            raise ValueError("候选动作请求规则不能重复")
        if len(set(self.allowed_reason_codes)) != len(self.allowed_reason_codes):
            raise ValueError("候选动作理由不能重复")

        if self.action_type == "lookup_policy":
            if (
                len(self.target_work_item_ids) != 1
                or self.policy_purpose is None
                or not self.requested_rule_ids
                or self.user_input_kind is not None
            ):
                raise ValueError("制度检索候选必须指定单个工作项、用途和规则")
        else:
            if self.policy_purpose is not None or self.requested_rule_ids:
                raise ValueError("只有制度检索候选才能携带规则请求")

        if self.action_type == "request_user_input":
            if not self.target_work_item_ids or self.user_input_kind is None:
                raise ValueError("用户输入候选必须指定工作项和输入类型")
        elif self.user_input_kind is not None:
            raise ValueError("只有用户输入候选才能指定输入类型")

        if self.action_type in {
            "check_materials",
            "calculate_reimbursement",
            "request_human_review",
        } and len(self.target_work_item_ids) != 1:
            raise ValueError("该候选动作必须且只能指定一个工作项")
        if self.action_type in {"create_draft", "request_user_input"}:
            if not self.target_work_item_ids:
                raise ValueError("该候选动作必须包含目标工作项")
        if self.action_type == "get_operation_status" and self.target_work_item_ids:
            raise ValueError("操作状态回查不能由Agent指定工作项目标")
        return self


class SourceBackedCandidateSet(_FrozenModel):
    task_id: str
    state_version: int = Field(ge=1)
    candidates: tuple[SourceBackedCandidateAction, ...] = ()

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        if len({item.candidate_id for item in self.candidates}) != len(
            self.candidates
        ):
            raise ValueError("候选动作ID不能重复")
        if any(
            item.task_id != self.task_id
            or item.state_version != self.state_version
            for item in self.candidates
        ):
            raise ValueError("候选动作必须属于同一状态快照")
        return self


class SourceBackedCandidateSelection(_FrozenModel):
    candidate_id: str = Field(pattern=r"^source-cand-[0-9a-f]{24}$")
    observed_state_version: int = Field(ge=1)
    reason_code: SourceBackedSelectionReason
