"""Bounded semantic material-review contracts for the source-backed Agent."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    MaterialType,
)


MaterialReviewMode = Literal["deterministic_structured", "model"]
MaterialReviewStatus = Literal[
    "supported",
    "conflict",
    "uncertain",
]
MaterialReviewOutcome = Literal[
    "supported",
    "needs_review",
    "not_applicable",
]
MaterialConditionKind = Literal[
    "required_material",
    "required_any_material",
    "required_key_field",
    "user_explanation",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MaterialReviewEvidence(_FrozenModel):
    """One host-owned material excerpt exposed to the reviewer."""

    material_id: str
    material_type: MaterialType
    evidence_text: str = Field(min_length=1, max_length=8000)


class MaterialReviewCondition(_FrozenModel):
    """One normalized policy condition the reviewer is allowed to assess."""

    condition_id: str = Field(
        min_length=1,
        max_length=120,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    rule_id: str
    kind: MaterialConditionKind
    expected_value: str = Field(min_length=1, max_length=160)
    allowed_material_types: tuple[MaterialType, ...] = ()
    policy_excerpt: str = Field(min_length=1, max_length=1200)


class SourceBackedMaterialReviewRequest(_FrozenModel):
    """Trusted, bounded input assembled by the host for one work item."""

    task_id: str
    work_item_id: str
    category: ExpenseInputCategory
    conditions: tuple[MaterialReviewCondition, ...] = ()
    materials: tuple[MaterialReviewEvidence, ...] = ()

    @model_validator(mode="after")
    def validate_unique_ids(self) -> Self:
        condition_ids = [item.condition_id for item in self.conditions]
        material_ids = [item.material_id for item in self.materials]
        if len(set(condition_ids)) != len(condition_ids):
            raise ValueError("材料审查条件ID不能重复")
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("材料审查材料ID不能重复")
        return self


class MaterialReviewFinding(_FrozenModel):
    """A constrained reviewer assertion; never a payment or approval decision."""

    condition_id: str
    rule_id: str
    status: MaterialReviewStatus
    material_id: str | None = None
    evidence_quote: str | None = Field(default=None, max_length=320)
    rationale: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_supported_evidence(self) -> Self:
        if self.status == "supported" and (
            self.material_id is None or self.evidence_quote is None
        ):
            raise ValueError("支持结论必须绑定材料和原文引文")
        if (self.material_id is None) != (self.evidence_quote is None):
            raise ValueError("材料ID与证据引文必须同时出现或同时为空")
        return self


class MaterialReviewProposal(_FrozenModel):
    """The only payload a model is allowed to propose."""

    findings: tuple[MaterialReviewFinding, ...]


class SourceBackedMaterialReviewResult(_FrozenModel):
    review_id: str = Field(pattern=r"^source-material-review-[0-9a-f]{20}$")
    task_id: str
    work_item_id: str
    category: ExpenseInputCategory
    mode: MaterialReviewMode
    outcome: MaterialReviewOutcome
    findings: tuple[MaterialReviewFinding, ...] = ()

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.outcome == "not_applicable" and self.findings:
            raise ValueError("无适用条件时不能返回审查发现")
        if self.outcome == "supported" and (
            not self.findings
            or any(item.status != "supported" for item in self.findings)
        ):
            raise ValueError("supported结果必须包含且只包含支持结论")
        if self.outcome == "needs_review" and not any(
            item.status != "supported" for item in self.findings
        ):
            raise ValueError("needs_review必须包含冲突或不确定结论")
        return self
