"""Program-supplied case data for one-step Precheck tool execution."""

from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from app.models.material_check import ProvidedMaterial
from app.models.policy_lookup import ReviewedPolicyCatalog
from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult
from app.models.reimbursement_calculation import ExpenseClaimLine


class PrecheckCaseData(BaseModel):
    """Structured data owned by the host program, never by an Agent action."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rag_result: RagToolResult
    metadata_records: tuple[RagDocumentMetadataRecord, ...]
    semantically_supported_citations: tuple[Citation, ...] = ()
    as_of: date
    reviewed_catalog: ReviewedPolicyCatalog
    provided_materials: tuple[ProvidedMaterial, ...] = ()
    claim_lines: tuple[ExpenseClaimLine, ...] = ()

    @model_validator(mode="after")
    def validate_unique_input_ids(self) -> Self:
        material_ids = [item.material_id for item in self.provided_materials]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("案件材料ID不能重复")
        claim_ids = [item.claim_id for item in self.claim_lines]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("案件申报明细ID不能重复")
        return self
