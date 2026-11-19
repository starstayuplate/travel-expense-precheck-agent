"""Reviewed structured-rule contracts for PRECHECK-AGENT-02.

The catalog deliberately separates two questions:

1. Was a source passage translated into structured data and reviewed?
2. Is the underlying source currently applicable enough for automatic execution?

The frozen SYSU snapshot answers the first question, but its public guidance pages
have unknown effective dates.  A reviewed translation therefore remains blocked
from automatic execution until current applicability is independently verified.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.source_backed_precheck_input import (
    ExpenseInputCategory,
    FundingType,
    MaterialType,
    TravelerCategory,
)


SourceId = Annotated[str, Field(pattern=r"^SYSU-\d{3}$")]
BlockId = Annotated[str, Field(pattern=r"^(B|P)\d{3}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
RuleId = Annotated[
    str,
    Field(min_length=1, max_length=120, pattern=r"^[A-Z0-9_-]+$"),
]
AmountFen = Annotated[int, Field(ge=0, le=1_000_000_000_000)]

SourcePolicyStatus = Literal[
    "declared_active",
    "public_as_fetched",
    "public_guidance_as_fetched_effective_date_unknown",
    "historical_2022_not_current",
    "historical_guidance_before_2025_change",
    "special_scope_verify_applicability",
]
TranslationReviewStatus = Literal[
    "approved_structured_translation",
    "needs_revision",
    "rejected",
]
CurrentApplicabilityStatus = Literal[
    "verified_active",
    "validity_unknown",
    "historical",
    "special_scope_needs_review",
]


class _FrozenCatalogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CatalogSourceRecord(_FrozenCatalogModel):
    source_id: SourceId
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    policy_status: SourcePolicyStatus
    published_date: date | None = None
    effective_date: date | None = None
    input_sha256: Sha256


class EvidenceFragment(_FrozenCatalogModel):
    """An exact source block plus the index chunk that exposes it to RAG."""

    evidence_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^SYSU-\d{3}:(B|P)\d{3}$",
    )
    source_id: SourceId
    block_id: BlockId
    chunk_id: str = Field(min_length=1, max_length=160)
    source_text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if self.evidence_id != f"{self.source_id}:{self.block_id}":
            raise ValueError("证据ID必须由来源ID和块号组成")
        return self


class RuleReviewRecord(_FrozenCatalogModel):
    translation_status: TranslationReviewStatus
    current_applicability_status: CurrentApplicabilityStatus
    reviewed_on: date
    reviewer_role: Literal["project_rule_reviewer"] = "project_rule_reviewer"
    review_note: str = Field(min_length=1, max_length=500)

    @property
    def permits_automatic_execution(self) -> bool:
        return (
            self.translation_status == "approved_structured_translation"
            and self.current_applicability_status == "verified_active"
        )


class TransportClassAllowance(_FrozenCatalogModel):
    air: tuple[str, ...]
    high_speed_or_intercity_train: tuple[str, ...]
    d_train: tuple[str, ...]
    z_or_t_train: tuple[str, ...]
    k_train: tuple[str, ...]
    ship: tuple[str, ...]

    @model_validator(mode="after")
    def validate_non_empty_allowances(self) -> Self:
        if any(not values for values in self.__dict__.values()):
            raise ValueError("交通席别规则的每种交通工具都必须有允许值")
        return self


class _ReviewedRule(_FrozenCatalogModel):
    rule_id: RuleId
    rule_version: str = Field(min_length=1, max_length=40)
    evidence_ids: tuple[str, ...] = Field(min_length=1)
    review: RuleReviewRecord

    @model_validator(mode="after")
    def validate_unique_evidence_ids(self) -> Self:
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("同一规则不能重复引用同一证据")
        return self


class TransportClassRule(_ReviewedRule):
    rule_type: Literal["transport_class"] = "transport_class"
    funding_type: FundingType
    traveler_category: TravelerCategory
    allowed_classes: TransportClassAllowance


class TransportActualExpenseRule(_ReviewedRule):
    rule_type: Literal["transport_actual_expense"] = "transport_actual_expense"
    transport_modes: tuple[Literal["bus", "other"], ...] = Field(min_length=1)
    service_classes: tuple[str, ...] = ()
    requires_ticket: Literal[True] = True


class LodgingRateByTraveler(_FrozenCatalogModel):
    academician_or_management_grade_2_plus: AmountFen
    professional_grade_4_plus_or_management_grade_3_4: AmountFen
    other: AmountFen

    def amount_for(self, traveler_category: TravelerCategory) -> int:
        return getattr(self, traveler_category)


class LodgingLimitRule(_ReviewedRule):
    rule_type: Literal["lodging_limit"] = "lodging_limit"
    funding_type: FundingType
    destination_scope: Literal["named_cities", "other_cities"]
    named_cities: tuple[str, ...] = ()
    excluded_cities: tuple[str, ...] = ()
    rates_fen_per_person_day: LodgingRateByTraveler

    @model_validator(mode="after")
    def validate_city_scope(self) -> Self:
        if self.destination_scope == "named_cities":
            if not self.named_cities or self.excluded_cities:
                raise ValueError("指定城市规则必须填写named_cities且不能填写excluded_cities")
        elif self.named_cities or not self.excluded_cities:
            raise ValueError("其他城市规则必须填写excluded_cities且不能填写named_cities")
        return self


class AllowanceTableRule(_ReviewedRule):
    rule_type: Literal["allowance_table"] = "allowance_table"
    category: Literal["meals", "local_transport"]
    calculation_code: Literal[
        "meal_daily_allowance_by_destination",
        "meal_deduction_per_covered_regular_meal",
        "local_transport_daily_allowance",
        "local_transport_deduction_per_covered_half_day",
    ]
    amount_fen: AmountFen | None = None
    special_destination_provinces: tuple[str, ...] = ()
    special_amount_fen: AmountFen | None = None
    unit: Literal[
        "per_person_day",
        "per_covered_regular_meal",
        "per_covered_half_day",
    ]
    excluded_meal_types: tuple[Literal["breakfast"], ...] = ()
    reception_work_meal_may_be_exempt: bool = False

    @model_validator(mode="after")
    def validate_amount_shape(self) -> Self:
        if self.amount_fen is None:
            raise ValueError("补助或核减规则必须提供基础金额")
        uses_destination_table = (
            self.calculation_code == "meal_daily_allowance_by_destination"
        )
        if uses_destination_table:
            if not self.special_destination_provinces:
                raise ValueError("分地区伙食补助规则必须提供特殊地区")
            if self.special_amount_fen is None:
                raise ValueError("分地区伙食补助规则必须提供特殊地区金额")
        elif self.special_destination_provinces or self.special_amount_fen is not None:
            raise ValueError("非分地区规则不能携带特殊地区金额")
        return self


class BehaviorRule(_ReviewedRule):
    rule_type: Literal["behavior"] = "behavior"
    behavior_code: Literal[
        "natural_days_are_inclusive",
        "lodging_breakfast_does_not_reduce_meal_allowance",
        "local_transport_methods_are_mutually_exclusive",
        "conference_meals_paid_by_organizer_limit_allowance_to_transit",
    ]


MaterialTrigger = Literal[
    "always",
    "lodging_invoice_missing_required_fields",
    "local_transport_actual_expense",
    "ride_hailing_actual_expense",
    "taxi_sequence_or_same_day_same_plate_risk",
    "conference_or_training_fee_claimed",
    "special_approval_or_exception_claimed",
]


class MaterialRequirementRule(_ReviewedRule):
    rule_type: Literal["material_requirement"] = "material_requirement"
    category: ExpenseInputCategory
    trigger: MaterialTrigger
    required_all: tuple[MaterialType, ...] = ()
    required_any: tuple[MaterialType, ...] = ()
    required_key_fields: tuple[str, ...] = ()
    requires_user_explanation: bool = False

    @model_validator(mode="after")
    def validate_requirement(self) -> Self:
        if not (
            self.required_all
            or self.required_any
            or self.required_key_fields
            or self.requires_user_explanation
        ):
            raise ValueError("材料规则必须至少声明一项要求")
        if len(set(self.required_all)) != len(self.required_all):
            raise ValueError("required_all不能包含重复材料")
        if len(set(self.required_any)) != len(self.required_any):
            raise ValueError("required_any不能包含重复材料")
        return self


ReviewedRule = (
    TransportClassRule
    | TransportActualExpenseRule
    | LodgingLimitRule
    | AllowanceTableRule
    | BehaviorRule
    | MaterialRequirementRule
)


class SourceBackedRuleCatalog(_FrozenCatalogModel):
    catalog_version: Literal["precheck-source-backed-rule-catalog-v1"]
    contract_version: Literal["precheck-source-backed-precheck-v1"]
    corpus_version: Literal["travel-policy-corpus"]
    collected_at_utc: datetime
    allowed_source_ids: tuple[SourceId, ...] = Field(min_length=1)
    sources: tuple[CatalogSourceRecord, ...] = Field(min_length=1)
    evidence_fragments: tuple[EvidenceFragment, ...] = Field(min_length=1)
    transport_class_rules: tuple[TransportClassRule, ...] = ()
    transport_actual_expense_rules: tuple[TransportActualExpenseRule, ...] = ()
    lodging_limit_rules: tuple[LodgingLimitRule, ...] = ()
    allowance_rules: tuple[AllowanceTableRule, ...] = ()
    behavior_rules: tuple[BehaviorRule, ...] = ()
    material_rules: tuple[MaterialRequirementRule, ...] = ()

    @property
    def rules(self) -> tuple[ReviewedRule, ...]:
        return (
            *self.transport_class_rules,
            *self.transport_actual_expense_rules,
            *self.lodging_limit_rules,
            *self.allowance_rules,
            *self.behavior_rules,
            *self.material_rules,
        )

    def rule_by_id(self, rule_id: str) -> ReviewedRule:
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        raise KeyError(rule_id)

    def automatic_execution_allowed(self, rule_id: str) -> bool:
        """Return true only when review and every bound source are active."""

        rule = self.rule_by_id(rule_id)
        if not rule.review.permits_automatic_execution:
            return False
        evidence_by_id = {
            item.evidence_id: item for item in self.evidence_fragments
        }
        source_by_id = {item.source_id: item for item in self.sources}
        return all(
            source_by_id[evidence_by_id[evidence_id].source_id].policy_status
            == "declared_active"
            for evidence_id in rule.evidence_ids
        )

    def source_ids_for_rules(
        self,
        rule_ids: tuple[str, ...],
    ) -> tuple[SourceId, ...]:
        """Return the smallest governed document scope for these rules.

        Policy retrieval is routed from the selected business rules to their
        bound source fragments. Falling back to the full corpus would let
        unrelated policies compete in a narrowly scoped precheck.
        """

        evidence_by_id = {
            item.evidence_id: item for item in self.evidence_fragments
        }
        selected_source_ids = {
            evidence_by_id[evidence_id].source_id
            for rule_id in rule_ids
            for evidence_id in self.rule_by_id(rule_id).evidence_ids
        }
        return tuple(
            source_id
            for source_id in self.allowed_source_ids
            if source_id in selected_source_ids
        )

    @model_validator(mode="after")
    def validate_catalog_graph(self) -> Self:
        if self.collected_at_utc.tzinfo is None:
            raise ValueError("语料采集时间必须包含时区")
        if len(set(self.allowed_source_ids)) != len(self.allowed_source_ids):
            raise ValueError("允许来源ID不能重复")

        source_ids = [item.source_id for item in self.sources]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("来源目录中的来源ID不能重复")
        if not set(source_ids).issubset(set(self.allowed_source_ids)):
            raise ValueError("来源目录包含允许范围之外的来源")

        evidence_ids = [item.evidence_id for item in self.evidence_fragments]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("证据片段ID不能重复")
        if any(
            item.source_id not in set(source_ids)
            for item in self.evidence_fragments
        ):
            raise ValueError("证据片段引用了未登记的来源")

        rule_ids = [rule.rule_id for rule in self.rules]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("规则ID不能重复")
        known_evidence_ids = set(evidence_ids)
        if any(
            evidence_id not in known_evidence_ids
            for rule in self.rules
            for evidence_id in rule.evidence_ids
        ):
            raise ValueError("规则引用了不存在的证据片段")

        evidence_by_id = {
            item.evidence_id: item for item in self.evidence_fragments
        }
        source_by_id = {item.source_id: item for item in self.sources}
        for rule in self.rules:
            if not rule.review.permits_automatic_execution:
                continue
            source_statuses = {
                source_by_id[evidence_by_id[item].source_id].policy_status
                for item in rule.evidence_ids
            }
            if source_statuses != {"declared_active"}:
                raise ValueError(
                    "只有全部绑定来源均为declared_active的规则才能允许自动执行"
                )
        return self
