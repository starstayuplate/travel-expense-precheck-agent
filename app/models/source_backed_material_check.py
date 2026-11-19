"""Dynamic material-check contracts for PRECHECK-AGENT-02."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_policy_lookup import (
    SourceBackedPolicyLookupResult,
)
from app.models.source_backed_material_review import (
    SourceBackedMaterialReviewResult,
)
from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    MaterialRiskFlag,
    MaterialType,
    SourceBackedPrecheckApplication,
)


MaterialRuleEvaluationStatus = Literal[
    "not_applicable",
    "satisfied",
    "missing",
    "needs_user_input",
]
MaterialStructuralStatus = Literal[
    "not_checked",
    "complete",
    "incomplete",
    "needs_input",
    "needs_review",
]
MaterialDecisionStatus = Literal[
    "material_ready",
    "blocked_missing_materials",
    "user_input_required",
    "human_review_required",
    "policy_blocked",
]
MaterialIssueCode = Literal[
    "policy_evidence_unavailable",
    "no_matched_material_rule",
    "matched_rule_not_material_rule",
    "missing_required_material",
    "missing_required_key_field",
    "user_explanation_required",
    "reported_material_risk",
    "invoice_verification_pending",
    "invoice_verification_failed",
    "same_day_same_plate_risk",
    "consecutive_ticket_number_risk",
    "rule_not_currently_executable",
    "semantic_review_needs_review",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceBackedMaterialCheckRequest(_FrozenModel):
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

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if self.task_id != self.application.task_id:
            raise ValueError("材料检查task_id必须与申请一致")
        work_item_ids = {
            self.application.transport.work_item_id,
            self.application.lodging.work_item_id,
            self.application.meals.work_item_id,
            self.application.local_transport.work_item_id,
        }
        if self.work_item_id not in work_item_ids:
            raise ValueError("材料检查工作项必须属于当前申请")
        return self


class MaterialRuleEvaluation(_FrozenModel):
    rule_id: str
    rule_version: str
    category: ExpenseInputCategory
    trigger: str
    triggered: bool
    status: MaterialRuleEvaluationStatus
    source_execution_allowed: bool
    evidence_ids: tuple[str, ...] = Field(min_length=1)
    provided_material_ids: tuple[str, ...] = ()
    missing_material_types: tuple[MaterialType, ...] = ()
    missing_key_fields: tuple[str, ...] = ()
    explanation_present: bool = False

    @model_validator(mode="after")
    def validate_evaluation(self) -> Self:
        if not self.triggered and self.status != "not_applicable":
            raise ValueError("未触发规则必须标记为not_applicable")
        if self.status == "not_applicable" and self.triggered:
            raise ValueError("已触发规则不能标记为not_applicable")
        if self.status == "missing" and not (
            self.missing_material_types or self.missing_key_fields
        ):
            raise ValueError("missing规则必须列出缺失材料或字段")
        if self.status == "needs_user_input" and self.explanation_present:
            raise ValueError("已有说明时不能继续标记为needs_user_input")
        return self


class MaterialCheckIssue(_FrozenModel):
    code: MaterialIssueCode
    severity: Literal["blocking", "user_input", "human_review"]
    rule_id: str | None = None
    material_ids: tuple[str, ...] = ()
    risk_flags: tuple[MaterialRiskFlag, ...] = ()


class SourceBackedMaterialCheckResult(_FrozenModel):
    check_id: str = Field(pattern=r"^source-material-check-[0-9a-f]{20}$")
    task_id: str
    work_item_id: str
    category: ExpenseInputCategory
    structural_status: MaterialStructuralStatus
    decision_status: MaterialDecisionStatus
    materials_allow_draft_entry: bool
    policy_lookup_status: str
    evaluated_rule_ids: tuple[str, ...] = ()
    evaluations: tuple[MaterialRuleEvaluation, ...] = ()
    issues: tuple[MaterialCheckIssue, ...] = ()
    checked_material_ids: tuple[str, ...] = ()
    unexpected_material_ids: tuple[str, ...] = ()
    semantic_review: SourceBackedMaterialReviewResult | None = None

    @property
    def allows_provisional_calculation(self) -> bool:
        """Allow a non-binding amount estimate while authenticity awaits review."""

        if self.materials_allow_draft_entry:
            return True
        if self.structural_status != "needs_review" or not self.issues:
            return False
        for issue in self.issues:
            if issue.code in {
                "invoice_verification_pending",
                "invoice_verification_failed",
                "semantic_review_needs_review",
            }:
                continue
            if issue.code == "reported_material_risk" and set(
                issue.risk_flags
            ).issubset({"inconsistent_amount", "user_declared_fact"}):
                continue
            return False
        return True

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        if self.materials_allow_draft_entry != (
            self.decision_status == "material_ready"
        ):
            raise ValueError("只有material_ready才能进入草稿")
        if self.decision_status == "policy_blocked":
            if self.structural_status != "not_checked":
                raise ValueError("制度证据受阻时不得伪造材料检查结论")
            if self.evaluations:
                raise ValueError("制度证据受阻时不能返回规则检查结果")
        if self.decision_status == "blocked_missing_materials":
            if self.structural_status != "incomplete":
                raise ValueError("材料缺失结论必须对应incomplete")
        if self.decision_status == "user_input_required":
            if self.structural_status != "needs_input":
                raise ValueError("用户补充结论必须对应needs_input")
        if self.decision_status == "material_ready":
            if self.structural_status != "complete" or self.issues:
                raise ValueError("material_ready必须结构完整且无问题")
            if (
                self.semantic_review is not None
                and self.semantic_review.outcome == "needs_review"
            ):
                raise ValueError("语义审查待复核时不能进入草稿")
        if self.semantic_review is not None:
            if self.semantic_review.task_id != self.task_id:
                raise ValueError("语义审查task_id与材料检查不一致")
            if self.semantic_review.work_item_id != self.work_item_id:
                raise ValueError("语义审查工作项与材料检查不一致")
        return self
