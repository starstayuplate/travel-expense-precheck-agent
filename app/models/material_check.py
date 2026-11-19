"""Precheck strong contracts for deterministic travel-material checks."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.rag_tool import Citation


MaterialCode = Literal[
    "transport_ticket",
    "lodging_invoice",
    "prior_approval",
    "payment_record",
    "rental_contract",
    "travel_itinerary",
]
MaterialVerificationStatus = Literal["verified", "unclear"]
RequirementStatus = Literal["present", "missing", "needs_review"]
MaterialCheckStatus = Literal["complete", "incomplete", "needs_review"]


class VerifiedMaterialRule(BaseModel):
    """A reviewed policy rule that may drive deterministic checking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    verification_status: Literal["verified"] = "verified"
    required_material_codes: tuple[MaterialCode, ...] = Field(min_length=1)
    citation: Citation

    @model_validator(mode="after")
    def validate_material_codes(self) -> Self:
        if len(set(self.required_material_codes)) != len(
            self.required_material_codes
        ):
            raise ValueError("同一规则中的材料代码不能重复")
        return self


class ProvidedMaterial(BaseModel):
    """Structured material metadata; note content is always untrusted data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    material_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    material_code: MaterialCode
    verification_status: MaterialVerificationStatus
    untrusted_note: str | None = Field(default=None, max_length=1000)


class MaterialCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    verified_rules: tuple[VerifiedMaterialRule, ...] = Field(min_length=1)
    provided_materials: tuple[ProvidedMaterial, ...] = ()

    @model_validator(mode="after")
    def validate_unique_ids(self) -> Self:
        rule_ids = [rule.rule_id for rule in self.verified_rules]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("规则ID不能重复")

        material_ids = [
            material.material_id for material in self.provided_materials
        ]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("材料ID不能重复")
        return self


class MaterialRequirementCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    material_code: MaterialCode
    status: RequirementStatus
    source_rule_ids: tuple[str, ...] = Field(min_length=1)
    source_citations: tuple[Citation, ...] = Field(min_length=1)
    provided_material_ids: tuple[str, ...] = ()


class MaterialCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    task_id: str
    status: MaterialCheckStatus
    requirements: tuple[MaterialRequirementCheck, ...] = Field(min_length=1)
    unexpected_material_codes: tuple[MaterialCode, ...] = ()

    @model_validator(mode="after")
    def validate_overall_status(self) -> Self:
        statuses = {item.status for item in self.requirements}
        expected: MaterialCheckStatus
        if "missing" in statuses:
            expected = "incomplete"
        elif "needs_review" in statuses:
            expected = "needs_review"
        else:
            expected = "complete"
        if self.status != expected:
            raise ValueError("材料检查总状态与逐项结果不一致")
        return self

