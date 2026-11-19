"""Precheck contracts that separate RAG explanations from executable rules."""

from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import VerifiedMaterialRule
from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult
from app.models.reimbursement_calculation import (
    ExpenseCategory,
    VerifiedNumericRule,
)


ExecutionStatus = Literal[
    "not_requested",
    "verified",
    "insufficient_evidence",
    "conflict_needs_review",
]


class ReviewedPolicyCatalog(BaseModel):
    """Rules reviewed outside the Agent and linked to exact citations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    material_rules: tuple[VerifiedMaterialRule, ...] = ()
    numeric_rules: tuple[VerifiedNumericRule, ...] = ()

    @model_validator(mode="after")
    def validate_unique_rule_ids(self) -> Self:
        rule_ids = [rule.rule_id for rule in self.material_rules]
        rule_ids.extend(rule.rule_id for rule in self.numeric_rules)
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("已审核规则目录中的规则ID不能重复")
        return self


class PolicyLookupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    rag_result: RagToolResult
    metadata_records: tuple[RagDocumentMetadataRecord, ...]
    semantically_supported_citations: tuple[Citation, ...] = ()
    as_of: date
    require_material_rules: bool = False
    required_expense_categories: tuple[ExpenseCategory, ...] = ()

    @model_validator(mode="after")
    def validate_requested_categories(self) -> Self:
        if len(set(self.required_expense_categories)) != len(
            self.required_expense_categories
        ):
            raise ValueError("请求的费用类型不能重复")
        return self

    @property
    def execution_rules_requested(self) -> bool:
        return bool(
            self.require_material_rules
            or self.required_expense_categories
        )


class PolicyLookupResult(BaseModel):
    """Natural-language output and executable output remain separate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    explanation_status: Literal["answered", "refused", "conflict"]
    answer_for_user: str | None = None
    detail_for_user: str | None = None
    raw_citations: tuple[Citation, ...] = ()
    supporting_citations: tuple[Citation, ...] = ()
    execution_status: ExecutionStatus
    material_rules: tuple[VerifiedMaterialRule, ...] = ()
    numeric_rules: tuple[VerifiedNumericRule, ...] = ()

    @model_validator(mode="after")
    def validate_execution_boundary(self) -> Self:
        has_rules = bool(self.material_rules or self.numeric_rules)
        if self.execution_status == "verified" and not has_rules:
            raise ValueError("verified结果必须包含可执行规则")
        if self.execution_status != "verified" and has_rules:
            raise ValueError("未核验结果不能携带可执行规则")
        return self
