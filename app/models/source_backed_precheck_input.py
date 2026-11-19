"""Strict user-input contract for the PRECHECK-AGENT-02 travel precheck."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


AmountFen = Annotated[int, Field(ge=0, le=1_000_000_000_000)]
WorkItemId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]
TravelerCategory = Literal[
    "academician_or_management_grade_2_plus",
    "professional_grade_4_plus_or_management_grade_3_4",
    "other",
]
FundingType = Literal["competitive_research", "other"]
TripScenario = Literal[
    "ordinary_business",
    "conference",
    "training",
    "fieldwork",
    "other",
]
ExpenseInputCategory = Literal[
    "transport",
    "lodging",
    "meals",
    "local_transport",
]
MaterialType = Literal[
    "transport_ticket",
    "boarding_or_travel_receipt",
    "lodging_invoice",
    "lodging_itemized_bill",
    "lodging_order",
    "travel_itinerary",
    "conference_or_training_notice",
    "designated_hotel_proof",
    "prior_approval",
    "local_transport_ticket",
    "meal_receipt",
    "payment_record",
    "other",
]
MaterialRiskFlag = Literal[
    "suspected_duplicate",
    "missing_required_field",
    "inconsistent_amount",
    "unreadable",
    "possible_alteration",
    "user_declared_fact",
    "other",
]


class _FrozenInputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TravelerInput(_FrozenInputModel):
    traveler_category: TravelerCategory
    funding_type: FundingType


class TripInput(_FrozenInputModel):
    destination_province: str = Field(min_length=1, max_length=40)
    destination_city: str = Field(min_length=1, max_length=40)
    trip_start: date
    trip_end: date
    purpose: str = Field(min_length=1, max_length=500)
    scenario: TripScenario
    organizer_or_other_party_bears_costs: bool = False
    cost_coverage_note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_dates_and_coverage(self) -> Self:
        if self.trip_end < self.trip_start:
            raise ValueError("行程结束日期不能早于出发日期")
        if (
            not self.organizer_or_other_party_bears_costs
            and self.cost_coverage_note is not None
        ):
            raise ValueError("没有他方承担费用时不能填写承担说明")
        return self

    @property
    def natural_days(self) -> int:
        return (self.trip_end - self.trip_start).days + 1


class TransportSegmentInput(_FrozenInputModel):
    segment_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    transport_mode: Literal["train", "air", "ship", "bus", "other"]
    train_service_type: Literal[
        "high_speed_or_intercity_train",
        "d_train",
        "z_or_t_train",
        "k_train",
    ] | None = None
    service_class: str = Field(min_length=1, max_length=80)
    origin: str = Field(min_length=1, max_length=80)
    destination: str = Field(min_length=1, max_length=80)
    travel_date: date
    claimed_amount_fen: AmountFen
    ticket_type: Literal[
        "electronic_ticket",
        "paper_ticket",
        "itinerary_receipt",
        "other",
    ]
    ticket_provided: bool
    had_refund_or_change: bool = False
    exceeds_declared_standard: bool = False
    paid_by_other_party: bool = False

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        if self.origin == self.destination:
            raise ValueError("城市间交通起点和终点不能相同")
        if self.transport_mode != "train" and self.train_service_type is not None:
            raise ValueError("只有列车行程段才能填写列车类型")
        return self


class TransportExpenseInput(_FrozenInputModel):
    work_item_id: WorkItemId
    category: Literal["transport"] = "transport"
    segments: tuple[TransportSegmentInput, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_segments(self) -> Self:
        segment_ids = [item.segment_id for item in self.segments]
        if len(set(segment_ids)) != len(segment_ids):
            raise ValueError("城市间交通行程段ID不能重复")
        return self

    @property
    def claimed_amount_fen(self) -> int:
        return sum(item.claimed_amount_fen for item in self.segments)


class LodgingInvoiceFields(_FrozenInputModel):
    dates_present: bool
    occupant_count_present: bool
    unit_price_present: bool


class LodgingExpenseInput(_FrozenInputModel):
    work_item_id: WorkItemId
    category: Literal["lodging"] = "lodging"
    city: str = Field(min_length=1, max_length=40)
    check_in: date
    check_out: date
    nights: int = Field(ge=1, le=366)
    room_count: int = Field(ge=1, le=100)
    occupant_count: int = Field(ge=1, le=100)
    claimed_amount_fen: AmountFen
    invoice_provided: bool
    invoice_fields: LodgingInvoiceFields | None = None
    itemized_bill_or_order_provided: bool
    designated_hotel_exception_claimed: bool = False
    designated_hotel_proof_provided: bool = False

    @model_validator(mode="after")
    def validate_lodging_details(self) -> Self:
        actual_nights = (self.check_out - self.check_in).days
        if actual_nights <= 0:
            raise ValueError("住宿离店日期必须晚于入住日期")
        if self.nights != actual_nights:
            raise ValueError("住宿晚数必须与入住和离店日期一致")
        if self.invoice_provided != (self.invoice_fields is not None):
            raise ValueError("住宿发票状态与发票关键字段不一致")
        if (
            not self.designated_hotel_exception_claimed
            and self.designated_hotel_proof_provided
        ):
            raise ValueError("未主张指定酒店例外时不能提交对应证明")
        return self


class ProvidedMealInput(_FrozenInputModel):
    meal_date: date
    meal_type: Literal["breakfast", "lunch", "dinner"]
    provider: Literal["organizer", "lodging", "conference", "other_party"]
    reception_work_meal_exception_claimed: bool = False


class MealExpenseInput(_FrozenInputModel):
    work_item_id: WorkItemId
    category: Literal["meals"] = "meals"
    natural_days: int = Field(ge=1, le=366)
    traveler_count: int = Field(default=1, ge=1, le=100)
    covered_regular_meal_person_count: int = Field(default=0, ge=0, le=73_200)
    claimed_amount_fen: AmountFen
    provided_meals: tuple[ProvidedMealInput, ...] = ()

    @model_validator(mode="after")
    def validate_unique_meals(self) -> Self:
        keys = [(item.meal_date, item.meal_type) for item in self.provided_meals]
        if len(set(keys)) != len(keys):
            raise ValueError("同一日期和餐次不能重复记录")
        if self.covered_regular_meal_person_count > (
            self.natural_days * self.traveler_count * 2
        ):
            raise ValueError("他方承担正餐人次不能超过自然日、人数对应的午晚餐总人次")
        return self


class LocalTransportReceiptInput(_FrozenInputModel):
    receipt_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    transport_mode: Literal[
        "taxi",
        "ride_hailing",
        "metro",
        "bus",
        "other",
    ]
    travel_date: date
    amount_fen: AmountFen
    license_plate: str | None = Field(default=None, max_length=40)
    ticket_number: str | None = Field(default=None, max_length=80)


class LocalTransportExpenseInput(_FrozenInputModel):
    work_item_id: WorkItemId
    category: Literal["local_transport"] = "local_transport"
    reimbursement_method: Literal[
        "daily_allowance",
        "actual_expense",
        "undecided",
    ]
    claimed_amount_fen: AmountFen
    covered_by_other_party_half_days: int | None = Field(
        default=None,
        ge=0,
        le=732,
    )
    receipts: tuple[LocalTransportReceiptInput, ...] = ()
    user_reported_risk_flags: tuple[MaterialRiskFlag, ...] = ()

    @model_validator(mode="after")
    def validate_receipts(self) -> Self:
        receipt_ids = [item.receipt_id for item in self.receipts]
        if len(set(receipt_ids)) != len(receipt_ids):
            raise ValueError("市内交通票据ID不能重复")
        if len(set(self.user_reported_risk_flags)) != len(
            self.user_reported_risk_flags
        ):
            raise ValueError("市内交通风险标记不能重复")
        receipt_total = sum(item.amount_fen for item in self.receipts)
        if self.reimbursement_method == "actual_expense":
            if not self.receipts:
                raise ValueError("市内交通凭票实报必须填写票据")
            if receipt_total != self.claimed_amount_fen:
                raise ValueError("市内交通申报金额必须等于票据金额合计")
        elif self.receipts:
            raise ValueError("非凭票实报方式不能填写市内交通票据")
        return self


class MaterialKeyField(_FrozenInputModel):
    name: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[a-z][a-z0-9_]*$",
    )
    value: str | int | bool | date


class TravelMaterialInput(_FrozenInputModel):
    material_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.-]+$",
    )
    work_item_id: WorkItemId
    material_type: MaterialType
    present: bool
    key_fields: tuple[MaterialKeyField, ...] = ()
    extracted_text: str | None = Field(default=None, max_length=8000)
    user_note: str | None = Field(default=None, max_length=1000)
    preprocessing_risk_flags: tuple[MaterialRiskFlag, ...] = ()
    declaration_source: Literal[
        "user_declared",
        "document_ingestion",
    ] = "user_declared"
    ingestion_id: str | None = Field(
        default=None,
        pattern=r"^material-ingestion-[0-9a-f]{24}$",
    )
    original_filename: str | None = Field(default=None, max_length=180)
    media_type: Literal[
        "application/pdf",
        "image/jpeg",
        "image/png",
        "image/webp",
    ] | None = None
    content_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    extraction_method: Literal[
        "pdf_text",
        "local_ocr",
        "pdf_text_and_local_ocr",
    ] | None = None
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    invoice_verification_status: Literal[
        "not_applicable",
        "not_configured",
        "insufficient_fields",
        "verified",
        "not_verified",
        "inconclusive",
    ] | None = None
    invoice_verification_provider: str | None = Field(
        default=None,
        max_length=120,
    )
    invoice_verification_reference: str | None = Field(
        default=None,
        max_length=200,
    )

    @model_validator(mode="after")
    def validate_material(self) -> Self:
        field_names = [item.name for item in self.key_fields]
        if len(set(field_names)) != len(field_names):
            raise ValueError("同一材料的关键字段名不能重复")
        if len(set(self.preprocessing_risk_flags)) != len(
            self.preprocessing_risk_flags
        ):
            raise ValueError("同一材料的风险标记不能重复")
        if not self.present and (
            self.key_fields or self.extracted_text is not None
        ):
            raise ValueError("不存在的材料不能包含关键字段或提取文本")
        document_fields = (
            self.ingestion_id,
            self.original_filename,
            self.media_type,
            self.content_sha256,
            self.extraction_method,
            self.invoice_verification_status,
        )
        if self.declaration_source == "document_ingestion" and any(
            item is None for item in document_fields
        ):
            raise ValueError("上传材料必须携带完整的服务端解析溯源信息")
        if self.declaration_source == "user_declared" and any(
            item is not None for item in document_fields
        ):
            raise ValueError("用户自报材料不能伪造服务端解析溯源信息")
        if self.invoice_verification_status == "verified" and (
            not self.invoice_verification_provider
            or not self.invoice_verification_reference
        ):
            raise ValueError("发票验真通过必须记录服务方和查验流水")
        return self


class SourceBackedPrecheckApplication(_FrozenInputModel):
    """One complete, structured application supplied by the user."""

    contract_version: Literal["precheck-source-backed-precheck-v1"] = (
        "precheck-source-backed-precheck-v1"
    )
    task_id: WorkItemId
    submitted_work_item_ids: tuple[WorkItemId, ...] = ()
    as_of: date
    contains_real_personal_data: Literal[False] = False
    traveler: TravelerInput
    trip: TripInput
    transport: TransportExpenseInput
    lodging: LodgingExpenseInput
    meals: MealExpenseInput
    local_transport: LocalTransportExpenseInput
    materials: tuple[TravelMaterialInput, ...] = ()

    @property
    def effective_submitted_work_item_ids(self) -> tuple[WorkItemId, ...]:
        """Return explicitly submitted items, or all items for legacy callers."""

        all_ids = (
            self.transport.work_item_id,
            self.lodging.work_item_id,
            self.meals.work_item_id,
            self.local_transport.work_item_id,
        )
        return self.submitted_work_item_ids or all_ids

    @model_validator(mode="after")
    def validate_complete_application(self) -> Self:
        work_items = (
            self.transport,
            self.lodging,
            self.meals,
            self.local_transport,
        )
        work_item_ids = [item.work_item_id for item in work_items]
        if len(set(work_item_ids)) != len(work_item_ids):
            raise ValueError("四类费用工作项ID不能重复")
        if len(set(self.submitted_work_item_ids)) != len(
            self.submitted_work_item_ids
        ):
            raise ValueError("本次申报工作项不能重复")
        if self.submitted_work_item_ids and not set(
            self.submitted_work_item_ids
        ).issubset(work_item_ids):
            raise ValueError("本次申报工作项必须来自申请中的费用工作项")

        submitted_ids = set(self.effective_submitted_work_item_ids)
        if self.lodging.work_item_id in submitted_ids:
            if self.lodging.city != self.trip.destination_city:
                raise ValueError("住宿城市必须与本次目的地城市一致")
            if not (
                self.trip.trip_start <= self.lodging.check_in
                < self.lodging.check_out <= self.trip.trip_end
            ):
                raise ValueError("住宿日期必须位于本次行程范围内")
        if (
            self.meals.work_item_id in submitted_ids
            and self.meals.natural_days != self.trip.natural_days
        ):
            raise ValueError("伙食自然天数必须与行程日期一致")
        covered_half_days = self.local_transport.covered_by_other_party_half_days
        if (
            self.local_transport.work_item_id in submitted_ids
            and covered_half_days is not None
        ):
            if self.local_transport.reimbursement_method != "daily_allowance":
                raise ValueError("他方保障半天数只适用于市内交通按天包干")
            if covered_half_days > self.trip.natural_days * 2:
                raise ValueError("他方保障半天数不能超过本次行程总半天数")

        if self.transport.work_item_id in submitted_ids:
            for segment in self.transport.segments:
                if not self.trip.trip_start <= segment.travel_date <= self.trip.trip_end:
                    raise ValueError("城市间交通日期必须位于本次行程范围内")
        if self.meals.work_item_id in submitted_ids:
            for meal in self.meals.provided_meals:
                if not self.trip.trip_start <= meal.meal_date <= self.trip.trip_end:
                    raise ValueError("已承担餐食日期必须位于本次行程范围内")
        if self.local_transport.work_item_id in submitted_ids:
            for receipt in self.local_transport.receipts:
                if not self.trip.trip_start <= receipt.travel_date <= self.trip.trip_end:
                    raise ValueError("市内交通日期必须位于本次行程范围内")

        material_ids = [item.material_id for item in self.materials]
        if len(set(material_ids)) != len(material_ids):
            raise ValueError("材料ID不能重复")
        known_work_item_ids = set(work_item_ids)
        if any(
            item.work_item_id not in known_work_item_ids
            for item in self.materials
        ):
            raise ValueError("材料必须引用本申请中的费用工作项")
        return self
