"""Contracts for uploading and inspecting real reimbursement documents."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.source_backed_precheck_input import TravelMaterialInput, WorkItemId


ClassifiableMaterialType = Literal[
    "transport_ticket",
    "boarding_or_travel_receipt",
    "lodging_invoice",
    "lodging_itemized_bill",
    "travel_itinerary",
    "local_transport_ticket",
    "meal_receipt",
]
DetectedMaterialType = ClassifiableMaterialType | Literal[
    "generic_transport_invoice",
    "vehicle_rental_invoice",
    "ride_hailing_itinerary",
    "out_of_scope",
    "unknown",
]
ExpenseCategory = Literal["transport", "lodging", "meals"]
MaterialClassificationChoice = Literal[
    "intercity_transport",
    "local_transport",
    "intercity_rental",
    "local_rental",
    "lodging",
    "meals",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InvoiceVerificationResult(_FrozenModel):
    status: Literal[
        "not_applicable",
        "not_configured",
        "insufficient_fields",
        "verified",
        "not_verified",
        "inconclusive",
    ]
    provider: str | None = Field(default=None, max_length=120)
    reference: str | None = Field(default=None, max_length=200)
    message: str = Field(min_length=1, max_length=500)
    official_manual_check_url: str | None = None


class MaterialDocumentInspection(_FrozenModel):
    ingestion_id: str = Field(
        pattern=r"^material-ingestion-[0-9a-f]{24}$"
    )
    original_filename: str = Field(min_length=1, max_length=180)
    media_type: Literal[
        "application/pdf",
        "image/jpeg",
        "image/png",
        "image/webp",
    ]
    size_bytes: int = Field(gt=0, le=12 * 1024 * 1024)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1, le=8)
    extraction_method: Literal[
        "pdf_text",
        "local_ocr",
        "pdf_text_and_local_ocr",
    ]
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    extracted_text_preview: str = Field(max_length=1000)
    invoice_verification: InvoiceVerificationResult
    material: TravelMaterialInput


class MaterialClassificationProposal(_FrozenModel):
    """Constrained output accepted from an optional model fallback."""

    material_type: ClassifiableMaterialType | Literal["out_of_scope"]
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1, max_length=500)


class MaterialAutoClassification(_FrozenModel):
    detected_material_type: DetectedMaterialType
    display_name: str = Field(min_length=1, max_length=80)
    expense_category: ExpenseCategory | Literal["unknown"]
    category_display_name: str = Field(min_length=1, max_length=40)
    eligible_for_precheck: bool
    suggested_work_item_id: WorkItemId | None = None
    confidence: float = Field(ge=0, le=1)
    classification_method: Literal[
        "ocr_rules",
        "model_fallback",
        "unclassified",
    ]
    requires_confirmation: bool
    rationale: str = Field(min_length=1, max_length=500)
    model_name: str | None = Field(default=None, max_length=128)


class AutoMaterialDocumentInspection(_FrozenModel):
    classification: MaterialAutoClassification
    inspection: MaterialDocumentInspection | None = None


class MaterialClassificationConfirmationRequest(_FrozenModel):
    ingestion_id: str = Field(
        pattern=r"^material-ingestion-[0-9a-f]{24}$"
    )
    choice: MaterialClassificationChoice


class InvoiceVerificationCandidate(_FrozenModel):
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    invoice_code: str | None = Field(default=None, max_length=32)
    invoice_number: str | None = Field(default=None, max_length=32)
    issue_date: str | None = Field(default=None, max_length=20)
    amount_fen: int | None = Field(default=None, ge=0)
