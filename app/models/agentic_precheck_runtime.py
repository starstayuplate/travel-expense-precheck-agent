"""Program-owned scoped inputs for PRECHECK-AGENT-01 tool execution."""

from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.material_check import ProvidedMaterial
from app.models.policy_lookup import ReviewedPolicyCatalog
from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult
from app.models.reimbursement_calculation import (
    ExpenseCategory,
    ExpenseClaimLine,
)


class AgenticWorkItemCaseData(BaseModel):
    """Trusted inputs scoped to exactly one expense work item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_item_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    expense_category: ExpenseCategory
    rag_result: RagToolResult
    metadata_records: tuple[RagDocumentMetadataRecord, ...]
    semantically_supported_citations: tuple[Citation, ...] = ()
    reviewed_catalog: ReviewedPolicyCatalog
    provided_materials: tuple[ProvidedMaterial, ...] = ()
    claim_lines: tuple[ExpenseClaimLine, ...] = ()

    @model_validator(mode="after")
    def validate_scoped_inputs(self) -> Self:
        material_ids = [item.material_id for item in self.provided_materials]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("工作项材料ID不能重复")
        claim_ids = [item.claim_id for item in self.claim_lines]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("工作项申报明细ID不能重复")
        if any(
            line.category != self.expense_category
            for line in self.claim_lines
        ):
            raise ValueError("工作项申报明细类别必须与工作项一致")
        if any(
            rule.category != self.expense_category
            for rule in self.reviewed_catalog.numeric_rules
        ):
            raise ValueError("工作项数字规则类别必须与工作项一致")
        return self


class AgenticPrecheckCaseData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    as_of: date
    work_items: tuple[AgenticWorkItemCaseData, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_work_items(self) -> Self:
        ids = [item.work_item_id for item in self.work_items]
        if len(set(ids)) != len(ids):
            raise ValueError("运行数据中的工作项ID不能重复")
        return self
