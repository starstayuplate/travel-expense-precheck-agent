"""Real document ingestion: type checks, PDF extraction, OCR and verification."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from threading import RLock
from typing import Any
from uuid import uuid4

import httpx
from pydantic import HttpUrl, TypeAdapter, ValidationError

from app.models.material_ingestion import (
    AutoMaterialDocumentInspection,
    InvoiceVerificationCandidate,
    InvoiceVerificationResult,
    MaterialAutoClassification,
    MaterialClassificationChoice,
    MaterialClassificationProposal,
    MaterialDocumentInspection,
)
from app.models.source_backed_precheck_input import (
    MaterialKeyField,
    MaterialRiskFlag,
    MaterialType,
    SourceBackedPrecheckApplication,
    TravelMaterialInput,
    WorkItemId,
)


OFFICIAL_INVOICE_CHECK_URL = "https://inv-veri.chinatax.gov.cn/"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PDF_PAGES = 8
MAX_IMAGE_PIXELS = 25_000_000

_MATERIAL_TYPE_LABELS: dict[str, str] = {
    "transport_ticket": "铁路车票",
    "boarding_or_travel_receipt": "其他城际交通行程凭证",
    "lodging_invoice": "住宿发票",
    "lodging_itemized_bill": "住宿清单/订单",
    "travel_itinerary": "行程/供餐证明",
    "local_transport_ticket": "市内交通票据",
    "meal_receipt": "餐费发票",
    "generic_transport_invoice": "交通发票（子规则待确认）",
    "vehicle_rental_invoice": "租车发票（待确认行程范围）",
    "ride_hailing_itinerary": "网约车行程单",
    "out_of_scope": "当前差旅制度范围外",
    "generic_invoice": "发票",
    "unknown": "待确认材料",
}

_EXPENSE_CATEGORY_BY_MATERIAL: dict[str, str] = {
    "transport_ticket": "transport",
    "boarding_or_travel_receipt": "transport",
    "local_transport_ticket": "transport",
    "lodging_invoice": "lodging",
    "lodging_itemized_bill": "lodging",
    "travel_itinerary": "meals",
    "meal_receipt": "meals",
    "ride_hailing_itinerary": "transport",
}

_EXPENSE_CATEGORY_LABELS: dict[str, str] = {
    "transport": "交通",
    "lodging": "住宿",
    "meals": "餐费",
    "unknown": "未归类",
}

_AUTO_WORK_ITEMS: dict[str, WorkItemId] = {
    "transport_ticket": "ITEM-RAIL-01",
    "boarding_or_travel_receipt": "ITEM-RAIL-01",
    "lodging_invoice": "ITEM-HOTEL-01",
    "lodging_itemized_bill": "ITEM-HOTEL-01",
    "travel_itinerary": "ITEM-MEAL-01",
    "meal_receipt": "ITEM-MEAL-01",
    "local_transport_ticket": "ITEM-TAXI-01",
    "ride_hailing_itinerary": "ITEM-TAXI-01",
}


class MaterialIngestionError(ValueError):
    """The uploaded document is invalid or cannot be safely parsed."""


class MaterialIngestionUnavailable(RuntimeError):
    """A configured OCR or verification dependency is unavailable."""


InvoiceVerifier = Callable[
    [InvoiceVerificationCandidate],
    Awaitable[InvoiceVerificationResult],
]
OcrRunner = Callable[[bytes], tuple[str, float | None]]
MaterialClassifier = Callable[[str], Awaitable[MaterialClassificationProposal]]


@dataclass(frozen=True)
class _Extraction:
    text: str
    method: str
    page_count: int
    ocr_confidence: float | None


class UnconfiguredInvoiceVerifier:
    async def __call__(
        self,
        candidate: InvoiceVerificationCandidate,
    ) -> InvoiceVerificationResult:
        if not (
            candidate.invoice_number
            and candidate.issue_date
            and candidate.amount_fen is not None
        ):
            return InvoiceVerificationResult(
                status="insufficient_fields",
                message="OCR未提取到查验所需的发票号码、开票日期和金额，请人工核对原件。",
                official_manual_check_url=OFFICIAL_INVOICE_CHECK_URL,
            )
        return InvoiceVerificationResult(
            status="not_configured",
            message="已提取验真字段，但尚未配置获授权的外部发票验真服务。",
            official_manual_check_url=OFFICIAL_INVOICE_CHECK_URL,
        )


class HttpInvoiceVerifier:
    """Adapter for an authorized organization-specific invoice-check service."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str | None,
        timeout_seconds: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        try:
            self._endpoint = str(TypeAdapter(HttpUrl).validate_python(endpoint))
        except ValidationError as error:
            raise MaterialIngestionError("发票验真服务地址非法") from error
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._transport = transport

    async def __call__(
        self,
        candidate: InvoiceVerificationCandidate,
    ) -> InvoiceVerificationResult:
        if not (
            candidate.invoice_number
            and candidate.issue_date
            and candidate.amount_fen is not None
        ):
            return InvoiceVerificationResult(
                status="insufficient_fields",
                provider=self._endpoint,
                message="OCR字段不足，未向外部验真服务提交。",
                official_manual_check_url=OFFICIAL_INVOICE_CHECK_URL,
            )
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    self._endpoint,
                    headers=headers,
                    json=candidate.model_dump(mode="json"),
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise MaterialIngestionUnavailable(
                "外部发票验真服务暂时不可用"
            ) from error
        status = payload.get("status")
        if status not in {"verified", "not_verified", "inconclusive"}:
            raise MaterialIngestionUnavailable("外部发票验真结果不符合数据契约")
        return InvoiceVerificationResult(
            status=status,
            provider=payload.get("provider") or self._endpoint,
            reference=payload.get("reference"),
            message=payload.get("message") or "外部验真服务已返回结果。",
            official_manual_check_url=OFFICIAL_INVOICE_CHECK_URL,
        )


class InMemoryMaterialIngestionService:
    """Bounded, process-local upload registry used to prevent client forgery."""

    def __init__(
        self,
        *,
        ocr: OcrRunner | None = None,
        invoice_verifier: InvoiceVerifier | None = None,
        material_classifier: MaterialClassifier | None = None,
        material_classifier_model: str | None = None,
        max_documents: int = 128,
    ) -> None:
        if max_documents < 1:
            raise ValueError("材料登记表至少保留一个文档")
        self._ocr = ocr or _rapid_ocr
        self._invoice_verifier = invoice_verifier or UnconfiguredInvoiceVerifier()
        self._material_classifier = material_classifier
        self._material_classifier_model = material_classifier_model
        self._max_documents = max_documents
        self._documents: OrderedDict[str, MaterialDocumentInspection] = OrderedDict()
        self._lock = RLock()

    async def inspect(
        self,
        *,
        filename: str,
        declared_media_type: str | None,
        content: bytes,
        work_item_id: WorkItemId,
        material_type: MaterialType,
    ) -> MaterialDocumentInspection:
        safe_name, media_type, extraction = self._prepare_document(
            filename=filename,
            declared_media_type=declared_media_type,
            content=content,
        )
        _validate_material_type_match(
            text=extraction.text,
            declared_material_type=material_type,
        )
        return await self._register_inspection(
            safe_name=safe_name,
            media_type=media_type,
            content=content,
            extraction=extraction,
            work_item_id=work_item_id,
            material_type=material_type,
        )

    async def auto_inspect(
        self,
        *,
        filename: str,
        declared_media_type: str | None,
        content: bytes,
    ) -> AutoMaterialDocumentInspection:
        """Extract, classify and bind an attachment without a user-selected slot."""

        safe_name, media_type, extraction = self._prepare_document(
            filename=filename,
            declared_media_type=declared_media_type,
            content=content,
        )
        classification = await self._auto_classify(extraction.text)
        if classification.requires_confirmation:
            pending = await self._register_inspection(
                safe_name=safe_name,
                media_type=media_type,
                content=content,
                extraction=extraction,
                work_item_id="PENDING-CLASSIFICATION",
                material_type="other",
            )
            return AutoMaterialDocumentInspection(
                classification=classification,
                inspection=pending,
            )
        if not classification.eligible_for_precheck:
            return AutoMaterialDocumentInspection(
                classification=classification,
                inspection=None,
            )
        material_type = (
            "travel_itinerary"
            if classification.detected_material_type == "ride_hailing_itinerary"
            else classification.detected_material_type
        )
        assert material_type != "unknown"
        assert classification.suggested_work_item_id is not None
        inspection = await self._register_inspection(
            safe_name=safe_name,
            media_type=media_type,
            content=content,
            extraction=extraction,
            work_item_id=classification.suggested_work_item_id,
            material_type=material_type,
        )
        return AutoMaterialDocumentInspection(
            classification=classification,
            inspection=inspection,
        )

    async def confirm_classification(
        self,
        *,
        ingestion_id: str,
        choice: MaterialClassificationChoice,
    ) -> MaterialDocumentInspection:
        """Rebind an already parsed document without uploading it again."""

        with self._lock:
            pending = self._documents.get(ingestion_id)
        if pending is None:
            raise MaterialIngestionError("待确认材料不存在或已过期，请重新上传")
        if pending.material.work_item_id != "PENDING-CLASSIFICATION":
            raise MaterialIngestionError("该材料已经完成费用分类")

        extracted_text = pending.material.extracted_text or ""
        detected = _detect_obvious_material_type(extracted_text)
        rental_choices = {"intercity_rental", "local_rental"}
        if detected == "vehicle_rental_invoice" and choice not in rental_choices:
            raise MaterialIngestionError("租车发票必须确认属于跨城租车或同城租车")
        if detected == "generic_transport_invoice" and choice not in {
            "intercity_transport",
            "local_transport",
        }:
            raise MaterialIngestionError("交通发票必须确认属于城市间交通或市内交通")

        target_by_choice: dict[
            MaterialClassificationChoice,
            tuple[WorkItemId, MaterialType],
        ] = {
            "intercity_transport": (
                "ITEM-RAIL-01",
                "boarding_or_travel_receipt",
            ),
            "local_transport": (
                "ITEM-TAXI-01",
                "local_transport_ticket",
            ),
            "intercity_rental": (
                "ITEM-RAIL-01",
                "boarding_or_travel_receipt",
            ),
            "local_rental": (
                "ITEM-TAXI-01",
                "local_transport_ticket",
            ),
            "lodging": ("ITEM-HOTEL-01", "lodging_invoice"),
            "meals": ("ITEM-MEAL-01", "meal_receipt"),
        }
        work_item_id, material_type = target_by_choice[choice]
        key_fields = list(_extract_key_fields(extracted_text, material_type))
        if choice in rental_choices:
            key_fields.extend(
                (
                    MaterialKeyField(
                        name="transport_expense_kind",
                        value="vehicle_rental",
                    ),
                    MaterialKeyField(
                        name="route_scope",
                        value=(
                            "intercity"
                            if choice == "intercity_rental"
                            else "local"
                        ),
                    ),
                )
            )
        deduplicated_fields = tuple(
            {item.name: item for item in key_fields}.values()
        )
        risk_flags = list(
            _risk_flags(extracted_text, deduplicated_fields, material_type)
        )
        if "user_declared_fact" not in risk_flags:
            risk_flags.append("user_declared_fact")
        verification = await self._verify_invoice(
            material_type=material_type,
            digest=pending.content_sha256,
            key_fields=deduplicated_fields,
        )
        choice_labels = {
            "intercity_transport": "用户确认为城市间交通",
            "local_transport": "用户确认为市内交通",
            "intercity_rental": "用户确认为跨城租车（非租车自驾）",
            "local_rental": "用户确认为同城租车（非租车自驾）",
            "lodging": "用户确认为住宿费用",
            "meals": "用户确认为餐费",
        }
        material = TravelMaterialInput.model_validate(
            {
                **pending.material.model_dump(mode="python"),
                "work_item_id": work_item_id,
                "material_type": material_type,
                "key_fields": [
                    item.model_dump(mode="python")
                    for item in deduplicated_fields
                ],
                "user_note": (
                    f"{choice_labels[choice]}；复用原附件解析结果，"
                    "分类事实需由人工审批人复核。"
                ),
                "preprocessing_risk_flags": risk_flags,
                "invoice_verification_status": verification.status,
                "invoice_verification_provider": verification.provider,
                "invoice_verification_reference": verification.reference,
            }
        )
        confirmed = MaterialDocumentInspection.model_validate(
            {
                **pending.model_dump(mode="python"),
                "invoice_verification": verification.model_dump(
                    mode="python"
                ),
                "material": material.model_dump(mode="python"),
            }
        )
        with self._lock:
            current = self._documents.get(ingestion_id)
            if current is None:
                raise MaterialIngestionError("待确认材料已过期，请重新上传")
            if current.material.work_item_id != "PENDING-CLASSIFICATION":
                raise MaterialIngestionError("该材料已经完成费用分类")
            self._documents[ingestion_id] = confirmed
            self._documents.move_to_end(ingestion_id)
        return confirmed

    def _prepare_document(
        self,
        *,
        filename: str,
        declared_media_type: str | None,
        content: bytes,
    ) -> tuple[str, str, _Extraction]:
        safe_name = Path(filename).name.strip()
        if not safe_name:
            raise MaterialIngestionError("上传文件必须包含文件名")
        if not content:
            raise MaterialIngestionError("上传文件不能为空")
        if len(content) > MAX_UPLOAD_BYTES:
            raise MaterialIngestionError("单个附件不能超过12MB")
        media_type = _detect_media_type(content)
        if declared_media_type and declared_media_type not in {
            media_type,
            "application/octet-stream",
        }:
            raise MaterialIngestionError("文件内容与声明的媒体类型不一致")
        extraction = _extract_document(content, media_type, self._ocr)
        return safe_name, media_type, extraction

    async def _register_inspection(
        self,
        *,
        safe_name: str,
        media_type: str,
        content: bytes,
        extraction: _Extraction,
        work_item_id: WorkItemId,
        material_type: MaterialType,
    ) -> MaterialDocumentInspection:
        digest = sha256(content).hexdigest()
        key_fields = _extract_key_fields(extraction.text, material_type)
        risk_flags = _risk_flags(extraction.text, key_fields, material_type)
        verification = await self._verify_invoice(
            material_type=material_type,
            digest=digest,
            key_fields=key_fields,
        )
        ingestion_id = f"material-ingestion-{uuid4().hex[:24]}"
        material = TravelMaterialInput(
            material_id=f"DOC-{uuid4().hex[:20]}",
            work_item_id=work_item_id,
            material_type=material_type,
            present=True,
            key_fields=key_fields,
            extracted_text=extraction.text[:8000],
            preprocessing_risk_flags=risk_flags,
            declaration_source="document_ingestion",
            ingestion_id=ingestion_id,
            original_filename=safe_name[:180],
            media_type=media_type,
            content_sha256=digest,
            extraction_method=extraction.method,
            ocr_confidence=extraction.ocr_confidence,
            invoice_verification_status=verification.status,
            invoice_verification_provider=verification.provider,
            invoice_verification_reference=verification.reference,
        )
        inspection = MaterialDocumentInspection(
            ingestion_id=ingestion_id,
            original_filename=safe_name[:180],
            media_type=media_type,
            size_bytes=len(content),
            content_sha256=digest,
            page_count=extraction.page_count,
            extraction_method=extraction.method,
            ocr_confidence=extraction.ocr_confidence,
            extracted_text_preview=extraction.text[:1000],
            invoice_verification=verification,
            material=material,
        )
        with self._lock:
            self._documents[ingestion_id] = inspection
            self._documents.move_to_end(ingestion_id)
            while len(self._documents) > self._max_documents:
                self._documents.popitem(last=False)
        return inspection

    async def _auto_classify(self, text: str) -> MaterialAutoClassification:
        detected = _detect_obvious_material_type(text)
        if detected is not None and detected != "generic_invoice":
            if detected == "vehicle_rental_invoice":
                return MaterialAutoClassification(
                    detected_material_type=detected,
                    display_name=_MATERIAL_TYPE_LABELS[detected],
                    expense_category="transport",
                    category_display_name=_EXPENSE_CATEGORY_LABELS[
                        "transport"
                    ],
                    eligible_for_precheck=False,
                    confidence=0.98,
                    classification_method="ocr_rules",
                    requires_confirmation=True,
                    rationale=(
                        "已识别为租车费用；票面没有完整行程范围，"
                        "请确认属于跨城租车还是同城租车。"
                    ),
                )
            if detected == "generic_transport_invoice":
                return MaterialAutoClassification(
                    detected_material_type=detected,
                    display_name=_MATERIAL_TYPE_LABELS[detected],
                    expense_category="transport",
                    category_display_name=_EXPENSE_CATEGORY_LABELS["transport"],
                    eligible_for_precheck=False,
                    confidence=0.90,
                    classification_method="ocr_rules",
                    requires_confirmation=True,
                    rationale="已确认属于交通费用，但票面不足以确定城市间交通或市内交通制度子规则。",
                )
            if detected == "out_of_scope":
                return MaterialAutoClassification(
                    detected_material_type=detected,
                    display_name=_MATERIAL_TYPE_LABELS[detected],
                    expense_category="unknown",
                    category_display_name=_EXPENSE_CATEGORY_LABELS["unknown"],
                    eligible_for_precheck=False,
                    confidence=0.98,
                    classification_method="ocr_rules",
                    requires_confirmation=False,
                    rationale="票面项目属于当前差旅制度范围外，未进入报销预审。",
                )
            expense_category = _EXPENSE_CATEGORY_BY_MATERIAL[detected]
            return MaterialAutoClassification(
                detected_material_type=detected,
                display_name=_MATERIAL_TYPE_LABELS[detected],
                expense_category=expense_category,
                category_display_name=_EXPENSE_CATEGORY_LABELS[expense_category],
                eligible_for_precheck=True,
                suggested_work_item_id=_AUTO_WORK_ITEMS[detected],
                confidence=0.98,
                classification_method="ocr_rules",
                requires_confirmation=False,
                rationale="OCR文本包含该票据类型的多个明确字段，已按受控分类规则归类。",
            )

        if self._material_classifier is not None:
            try:
                proposal = await self._material_classifier(text)
            except Exception:
                proposal = None
            if proposal is not None and proposal.confidence >= 0.78:
                material_type = proposal.material_type
                if material_type == "out_of_scope":
                    return MaterialAutoClassification(
                        detected_material_type=material_type,
                        display_name=_MATERIAL_TYPE_LABELS[material_type],
                        expense_category="unknown",
                        category_display_name=_EXPENSE_CATEGORY_LABELS["unknown"],
                        eligible_for_precheck=False,
                        confidence=proposal.confidence,
                        classification_method="model_fallback",
                        requires_confirmation=False,
                        rationale=proposal.rationale,
                        model_name=self._material_classifier_model,
                    )
                expense_category = _EXPENSE_CATEGORY_BY_MATERIAL[material_type]
                return MaterialAutoClassification(
                    detected_material_type=material_type,
                    display_name=_MATERIAL_TYPE_LABELS[material_type],
                    expense_category=expense_category,
                    category_display_name=_EXPENSE_CATEGORY_LABELS[expense_category],
                    eligible_for_precheck=True,
                    suggested_work_item_id=_AUTO_WORK_ITEMS[material_type],
                    confidence=proposal.confidence,
                    classification_method="model_fallback",
                    requires_confirmation=False,
                    rationale=proposal.rationale,
                    model_name=self._material_classifier_model,
                )

        rationale = (
            "已识别为发票，但OCR文本不足以判断它属于交通、住宿还是餐费。"
            if detected == "generic_invoice"
            else "OCR文本缺少足够的票据类别特征。"
        )
        if self._material_classifier is not None:
            rationale += " 模型分类未返回足够置信度的结果，请人工指定类别。"
        else:
            rationale += " 当前未配置模型分类回退，请人工指定类别。"
        return MaterialAutoClassification(
            detected_material_type="unknown",
            display_name=_MATERIAL_TYPE_LABELS["unknown"],
            expense_category="unknown",
            category_display_name=_EXPENSE_CATEGORY_LABELS["unknown"],
            eligible_for_precheck=False,
            confidence=0.0,
            classification_method="unclassified",
            requires_confirmation=True,
            rationale=rationale,
        )

    def bind_application(
        self,
        application: SourceBackedPrecheckApplication,
    ) -> SourceBackedPrecheckApplication:
        """Replace client copies with host-owned records from this process."""

        bound: list[TravelMaterialInput] = []
        seen_document_hashes: set[str] = set()
        with self._lock:
            for material in application.materials:
                if material.declaration_source == "user_declared":
                    bound.append(material)
                    continue
                assert material.ingestion_id is not None
                inspection = self._documents.get(material.ingestion_id)
                if inspection is None:
                    raise MaterialIngestionError("上传材料不存在或已过期，请重新上传")
                registered = inspection.material
                if (
                    registered.work_item_id != material.work_item_id
                    or registered.material_type != material.material_type
                ):
                    raise MaterialIngestionError("上传材料与当前费用项绑定不一致")
                assert registered.content_sha256 is not None
                if registered.content_sha256 in seen_document_hashes:
                    raise MaterialIngestionError(
                        "检测到重复上传的同一附件，请删除重复项后再启动预审"
                    )
                seen_document_hashes.add(registered.content_sha256)
                bound.append(registered)
                self._documents.move_to_end(material.ingestion_id)
        return SourceBackedPrecheckApplication.model_validate(
            {
                **application.model_dump(mode="python"),
                "materials": [item.model_dump(mode="python") for item in bound],
            }
        )

    async def _verify_invoice(
        self,
        *,
        material_type: MaterialType,
        digest: str,
        key_fields: tuple[MaterialKeyField, ...],
    ) -> InvoiceVerificationResult:
        values = {item.name: item.value for item in key_fields}
        if material_type not in {"lodging_invoice", "meal_receipt"} and (
            "invoice_number" not in values
        ):
            return InvoiceVerificationResult(
                status="not_applicable",
                message="该材料未识别为增值税电子发票，不执行发票验真。",
            )
        return await self._invoice_verifier(
            InvoiceVerificationCandidate(
                content_sha256=digest,
                invoice_code=_as_string(values.get("invoice_code")),
                invoice_number=_as_string(values.get("invoice_number")),
                issue_date=_as_string(values.get("issue_date")),
                amount_fen=_as_int(
                    values.get("invoice_amount_fen")
                    or values.get("document_amount_fen")
                ),
            )
        )


def _detect_media_type(content: bytes) -> str:
    if content.startswith(b"%PDF-"):
        return "application/pdf"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    raise MaterialIngestionError("仅支持PDF、JPEG、PNG或WebP附件")


def _validate_material_type_match(
    *,
    text: str,
    declared_material_type: MaterialType,
) -> None:
    """Reject only obvious slot mismatches; ambiguous documents continue."""

    detected = _detect_obvious_material_type(text)
    if detected is None:
        return
    compatible = detected == declared_material_type or (
        declared_material_type == "lodging_invoice"
        and detected == "generic_invoice"
    ) or (
        detected == "generic_transport_invoice"
        and declared_material_type in {
            "boarding_or_travel_receipt",
            "local_transport_ticket",
        }
    ) or (
        detected == "vehicle_rental_invoice"
        and declared_material_type in {
            "boarding_or_travel_receipt",
            "local_transport_ticket",
        }
    ) or (
        detected == "ride_hailing_itinerary"
        and declared_material_type == "travel_itinerary"
    )
    if compatible:
        return

    detected_label = _MATERIAL_TYPE_LABELS[detected]
    expected_label = _MATERIAL_TYPE_LABELS.get(
        declared_material_type,
        declared_material_type,
    )
    if detected == "meal_receipt":
        hint = "当前餐费项要求行程/供餐证明，不使用餐费发票作为该槽位材料。"
    elif detected == "generic_invoice":
        hint = "请确认发票所属费用项后上传到相应位置。"
    else:
        hint = f"请上传到“{detected_label}”位置。"
    raise MaterialIngestionError(
        f"附件内容疑似“{detected_label}”，与当前上传位置“{expected_label}”不一致。{hint}"
    )


def _detect_obvious_material_type(text: str) -> str | None:
    """Classify only documents with strong, human-readable lexical signals."""

    compact = re.sub(r"\s+", "", text).lower()
    if not compact:
        return None

    invoice_markers = (
        "增值税电子发票",
        "电子发票",
        "发票号码",
        "发票代码",
        "价税合计",
        "开票日期",
    )
    is_invoice = sum(marker in compact for marker in invoice_markers) >= 2

    rail_markers = (
        "铁路电子客票",
        "电子客票",
        "二等座",
        "一等座",
        "商务座",
        "席别",
        "车次",
        "检票口",
    )
    if "铁路电子客票" in compact or sum(
        marker in compact for marker in rail_markers
    ) >= 2:
        return "transport_ticket"

    intercity_markers = (
        "航空运输电子客票行程单",
        "登机牌",
        "航班号",
        "登机口",
        "客票号",
        "汽车客票",
        "客运发票",
        "大巴",
    )
    rental_markers = (
        "租车费",
        "车辆租赁",
        "汽车租赁",
        "包车费",
        "包车服务",
    )
    if is_invoice and any(marker in compact for marker in rental_markers):
        return "vehicle_rental_invoice"
    if any(marker in compact for marker in intercity_markers) or sum(
        marker in compact for marker in ("航班", "始发地", "目的地", "票价")
    ) >= 3:
        return "boarding_or_travel_receipt"

    ride_hailing_itinerary_markers = (
        "网约车行程单",
        "滴滴出行行程单",
        "行程明细",
    )
    if any(marker in compact for marker in ride_hailing_itinerary_markers) and any(
        marker in compact for marker in ("起点", "终点", "上车", "下车")
    ):
        return "ride_hailing_itinerary"

    local_markers = (
        "市内交通",
        "网约车",
        "出租车",
        "出租汽车",
        "巡游车",
        "滴滴",
    )
    if any(marker in compact for marker in local_markers) or all(
        marker in compact for marker in ("起点", "终点", "实付")
    ):
        return "local_transport_ticket"

    if any(
        marker in compact
        for marker in ("旅客运输服务", "客运服务", "交通运输服务")
    ):
        return "generic_transport_invoice"

    meal_markers = (
        "餐费",
        "餐饮",
        "餐饮服务",
        "用餐",
        "餐馆",
        "菜品",
        "快餐",
        "肯德基",
    )
    if is_invoice and any(marker in compact for marker in meal_markers):
        return "meal_receipt"

    lodging_markers = ("住宿", "酒店", "入住", "离店", "房费")
    if is_invoice and any(marker in compact for marker in lodging_markers):
        return "lodging_invoice"

    lodging_detail_markers = (
        "住宿明细",
        "入住日期",
        "离店日期",
        "房间",
        "房价",
        "每晚",
    )
    if sum(marker in compact for marker in lodging_detail_markers) >= 2:
        return "lodging_itemized_bill"

    itinerary_markers = (
        "行程与供餐",
        "出差日期",
        "供餐情况",
        "主办方提供",
        "自然日",
        "行程目的",
    )
    if sum(marker in compact for marker in itinerary_markers) >= 2:
        return "travel_itinerary"

    out_of_scope_markers = (
        "绿植",
        "园艺",
        "游戏奖品",
        "玩具",
        "皮划艇",
        "团建费用",
        "娱乐服务",
        "横幅",
        "水桶",
        "抽纸",
        "茶盘",
        "日用品",
        "日用杂品",
        "办公用品",
        "体育用品",
        "工艺品",
        "塑料制品",
        "纸制品",
        "印刷品",
        "软饮料",
        "水果",
        "糖果类食品",
        "果类加工品",
        "焙烤食品",
        "广告制作",
        "汽油",
        "柴油",
        "加油",
        "燃油",
    )
    if is_invoice and any(marker in compact for marker in out_of_scope_markers):
        return "out_of_scope"

    if is_invoice:
        return "generic_invoice"
    return None


def _extract_document(
    content: bytes,
    media_type: str,
    ocr: OcrRunner,
) -> _Extraction:
    if media_type != "application/pdf":
        _validate_image(content)
        text, confidence = ocr(content)
        if not text.strip():
            raise MaterialIngestionError("OCR未识别出可用文字，请上传更清晰的图片")
        return _Extraction(text=text[:8000], method="local_ocr", page_count=1, ocr_confidence=confidence)

    try:
        import pymupdf as fitz

        document = fitz.open(stream=content, filetype="pdf")
    except Exception as error:
        raise MaterialIngestionError("PDF文件损坏或无法解析") from error
    try:
        if document.page_count < 1 or document.page_count > MAX_PDF_PAGES:
            raise MaterialIngestionError("PDF页数必须在1至8页之间")
        chunks: list[str] = []
        scores: list[float] = []
        used_text = False
        used_ocr = False
        for index, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if len(page_text) >= 20:
                used_text = True
            else:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                page_text, score = ocr(pixmap.tobytes("png"))
                used_ocr = True
                if score is not None:
                    scores.append(score)
            if page_text.strip():
                chunks.append(f"[第{index}页]\n{page_text.strip()}")
        combined = "\n".join(chunks).strip()
        if not combined:
            raise MaterialIngestionError("PDF中没有可提取或识别的文字")
        method = (
            "pdf_text_and_local_ocr"
            if used_text and used_ocr
            else "local_ocr"
            if used_ocr
            else "pdf_text"
        )
        return _Extraction(
            text=combined[:8000],
            method=method,
            page_count=document.page_count,
            ocr_confidence=(sum(scores) / len(scores) if scores else None),
        )
    finally:
        document.close()


def _validate_image(content: bytes) -> None:
    try:
        from PIL import Image

        with Image.open(BytesIO(content)) as image:
            width, height = image.size
            if width < 20 or height < 20 or width * height > MAX_IMAGE_PIXELS:
                raise MaterialIngestionError("图片尺寸不在允许范围内")
            image.verify()
    except MaterialIngestionError:
        raise
    except Exception as error:
        raise MaterialIngestionError("图片损坏或无法解码") from error


@lru_cache(maxsize=1)
def _ocr_engine() -> Any:
    try:
        from rapidocr import RapidOCR

        return RapidOCR()
    except Exception as error:
        raise MaterialIngestionUnavailable("本地OCR引擎无法初始化") from error


def _rapid_ocr(content: bytes) -> tuple[str, float | None]:
    try:
        result = _ocr_engine()(content)
        texts = [str(item).strip() for item in (result.txts or ()) if str(item).strip()]
        scores = [float(item) for item in (result.scores or ())]
    except MaterialIngestionUnavailable:
        raise
    except Exception as error:
        raise MaterialIngestionUnavailable("本地OCR执行失败") from error
    return "\n".join(texts), (sum(scores) / len(scores) if scores else None)


def _normalize_date_text(value: str) -> str:
    parts = [int(item) for item in re.findall(r"\d+", value)]
    if len(parts) != 3:
        raise ValueError("日期格式无法识别")
    return date(parts[0], parts[1], parts[2]).isoformat()


def _extract_key_fields(
    text: str,
    material_type: MaterialType,
) -> tuple[MaterialKeyField, ...]:
    compact = re.sub(r"\s+", "", text)
    fields: list[MaterialKeyField] = []
    amount_fen = _extract_primary_amount_fen(compact, material_type)
    if amount_fen is not None:
        amount_name = {
            "transport_ticket": "ticket_amount_fen",
            "lodging_invoice": "invoice_amount_fen",
            "meal_receipt": "invoice_amount_fen",
            "local_transport_ticket": "ticket_amount_fen",
        }.get(material_type, "document_amount_fen")
        fields.append(MaterialKeyField(name=amount_name, value=amount_fen))

    date_pattern = r"20\d{2}[年./-]\d{1,2}[月./-]\d{1,2}日?"
    dates = re.findall(date_pattern, compact)
    normalized_dates = tuple(dict.fromkeys(_normalize_date_text(item) for item in dates))
    if dates:
        fields.append(MaterialKeyField(name="issue_date", value=normalized_dates[0]))
        if material_type not in {"lodging_invoice", "lodging_itemized_bill"}:
            fields.append(MaterialKeyField(name="dates_or_time", value=True))
    invoice_number_match = re.search(
        r"发票号码[:：]?([0-9A-Za-z]{8,24})",
        compact,
    )
    if invoice_number_match:
        fields.append(MaterialKeyField(name="invoice_number", value=invoice_number_match.group(1)))
    invoice_code_match = re.search(r"发票代码[:：]?([0-9]{10,12})", compact)
    if invoice_code_match:
        fields.append(MaterialKeyField(name="invoice_code", value=invoice_code_match.group(1)))
    if material_type == "local_transport_ticket" and any(
        marker in compact for marker in ("滴滴", "网约车", "网络预约出租汽车")
    ):
        fields.append(
            MaterialKeyField(name="transport_expense_kind", value="ride_hailing")
        )
    if material_type == "travel_itinerary":
        if len(normalized_dates) >= 2:
            trip_start, trip_end = normalized_dates[0], normalized_dates[-1]
            if trip_end >= trip_start:
                fields.extend(
                    (
                        MaterialKeyField(name="trip_start", value=trip_start),
                        MaterialKeyField(name="trip_end", value=trip_end),
                        MaterialKeyField(
                            name="natural_days",
                            value=(
                                date.fromisoformat(trip_end)
                                - date.fromisoformat(trip_start)
                            ).days
                            + 1,
                        ),
                    )
                )
        province_match = re.search(
            r"(?:目的省份|目的地|出差地)[:：]?([\u4e00-\u9fff]{2,12}(?:省|自治区))",
            compact,
        )
        traveler_count_match = re.search(
            r"(?:出差人数|报销人数|人数)[:：]?(\d{1,3})",
            compact,
        )
        covered_meal_match = re.search(
            r"(?:他方承担正餐人次|供餐人次|午晚餐人次)[:：]?(\d{1,5})",
            compact,
        )
        if province_match:
            fields.append(
                MaterialKeyField(
                    name="destination_province",
                    value=province_match.group(1),
                )
            )
        if traveler_count_match:
            fields.append(
                MaterialKeyField(
                    name="traveler_count",
                    value=int(traveler_count_match.group(1)),
                )
            )
        if covered_meal_match:
            fields.append(
                MaterialKeyField(
                    name="covered_regular_meal_person_count",
                    value=int(covered_meal_match.group(1)),
                )
            )
    if material_type in {"lodging_invoice", "lodging_itemized_bill"}:
        check_in_match = re.search(
            rf"(?:入住日期|入住时间|入住|到店日期|到店)[:：]?({date_pattern})",
            compact,
        )
        check_out_match = re.search(
            rf"(?:离店日期|离店时间|离店|退房日期|退房)[:：]?({date_pattern})",
            compact,
        )
        check_in = (
            _normalize_date_text(check_in_match.group(1))
            if check_in_match
            else None
        )
        check_out = (
            _normalize_date_text(check_out_match.group(1))
            if check_out_match
            else None
        )
        if (
            material_type == "lodging_itemized_bill"
            and (check_in is None or check_out is None)
            and len(normalized_dates) >= 2
        ):
            check_in, check_out = normalized_dates[0], normalized_dates[1]
        if check_in and check_out and check_out > check_in:
            fields.extend(
                (
                    MaterialKeyField(name="dates_or_time", value=True),
                    MaterialKeyField(name="check_in", value=check_in),
                    MaterialKeyField(name="check_out", value=check_out),
                )
            )
            fields.append(
                MaterialKeyField(
                    name="nights",
                    value=(date.fromisoformat(check_out) - date.fromisoformat(check_in)).days,
                )
            )
        nights_match = re.search(r"(\d{1,3})(?:晚|夜)", compact)
        if nights_match:
            fields.append(MaterialKeyField(name="nights", value=int(nights_match.group(1))))
        occupant_match = re.search(
            r"(?:入住人数|住宿人数|旅客人数|人数)[:：]?(\d{1,3})",
            compact,
        )
        room_match = re.search(
            r"(?:房间数|房数|间数)[:：]?(\d{1,3})",
            compact,
        ) or re.search(r"(\d{1,3})间", compact)
        if occupant_match:
            fields.append(MaterialKeyField(name="occupant_count", value=int(occupant_match.group(1))))
        if room_match:
            fields.append(MaterialKeyField(name="room_count", value=int(room_match.group(1))))
        if re.search(r"(?:房间|房数|间数|入住人|住宿人|旅客)", compact):
            fields.append(MaterialKeyField(name="occupant_or_room_count", value=True))
        unit_price_match = re.search(
            r"(?:每晚单价|房价|单价)[:：]?[￥¥]?([0-9]+(?:\.[0-9]{1,2})?)",
            compact,
        )
        if unit_price_match:
            fields.append(
                MaterialKeyField(
                    name="unit_price_fen",
                    value=round(float(unit_price_match.group(1)) * 100),
                )
            )
        if unit_price_match or re.search(r"(?:元/间|元/天)", compact):
            fields.append(MaterialKeyField(name="unit_price", value=True))
        city_match = re.search(
            r"(?:住宿城市|酒店城市|酒店地址|地址)[:：]?[^省市]{0,20}?([\u4e00-\u9fff]{2,8}市)",
            compact,
        )
        if city_match:
            fields.append(MaterialKeyField(name="lodging_city", value=city_match.group(1)))
    deduplicated = {item.name: item for item in fields}
    return tuple(deduplicated.values())


def _extract_primary_amount_fen(
    compact: str,
    material_type: MaterialType,
) -> int | None:
    """Prefer the payable total over tax or net amounts on invoices.

    PDF text is commonly returned in drawing order instead of visual order.
    Therefore the grand total can appear before the net and tax columns, and
    selecting the last currency value would incorrectly select the tax.
    """

    number = r"([0-9]+(?:\.[0-9]{1,2})?)"
    currency = r"[￥¥]"
    if "价税合计" in compact:
        total_region = compact.split("价税合计", 1)[1][:800]
        small_total = re.search(
            rf"(?:小写|小写金额)[^0-9]{{0,40}}[￥¥]?"
            rf"([0-9]{{1,12}}(?:\.[0-9]{{1,2}})?)(?![0-9])",
            total_region,
        )
        if small_total:
            return round(float(small_total.group(1)) * 100)
        currency_totals = re.findall(rf"{currency}{number}", total_region)
        if currency_totals:
            return round(max(float(item) for item in currency_totals) * 100)
        direct_total = re.search(
            rf"价税合计[:：]?{number}",
            compact,
        )
        if direct_total:
            return round(float(direct_total.group(1)) * 100)

    # OCR may damage only the "价税合计" heading while retaining the
    # parenthesized small-form total, for example "徐税合计(大写)…(小写)¥81.38".
    # The small-form field is still a stronger payable-total signal than net
    # amount or tax columns.
    standalone_small_total = re.search(
        rf"(?:小写|小写金额)[^0-9]{{0,40}}[￥¥]?{number}",
        compact,
    )
    if standalone_small_total:
        return round(float(standalone_small_total.group(1)) * 100)

    preferred_labels = (
        ("票价", "实付", "价税合计", "合计", "金额")
        if material_type in {
            "transport_ticket",
            "boarding_or_travel_receipt",
            "local_transport_ticket",
            "generic_transport_invoice",
        }
        else ("实付", "价税合计", "小写", "合计", "金额")
    )
    for label in preferred_labels:
        match = re.search(rf"{label}[:：]?{currency}?{number}", compact)
        if match:
            return round(float(match.group(1)) * 100)

    currency_amounts = re.findall(rf"{currency}{number}", compact)
    if len(currency_amounts) == 1:
        return round(float(currency_amounts[0]) * 100)
    return None


def _risk_flags(
    text: str,
    fields: tuple[MaterialKeyField, ...],
    material_type: MaterialType,
) -> tuple[MaterialRiskFlag, ...]:
    flags: list[MaterialRiskFlag] = []
    if len(text.strip()) < 20:
        flags.append("unreadable")
    names = {item.name for item in fields}
    required_amount = material_type in {
        "transport_ticket",
        "lodging_invoice",
        "meal_receipt",
        "local_transport_ticket",
    }
    if required_amount and not any(name.endswith("amount_fen") for name in names):
        flags.append("missing_required_field")
    return tuple(flags)


def _as_string(value: object) -> str | None:
    return str(value) if value is not None else None


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def build_invoice_verifier(
    environment: Mapping[str, str],
) -> InvoiceVerifier:
    endpoint = environment.get("AGENT_INVOICE_VERIFICATION_URL", "").strip()
    if not endpoint:
        return UnconfiguredInvoiceVerifier()
    raw_timeout = environment.get("AGENT_INVOICE_VERIFICATION_TIMEOUT_SECONDS", "20")
    try:
        timeout = float(raw_timeout)
    except ValueError as error:
        raise MaterialIngestionError("发票验真超时配置非法") from error
    if timeout <= 0 or timeout > 120:
        raise MaterialIngestionError("发票验真超时配置非法")
    return HttpInvoiceVerifier(
        endpoint=endpoint,
        api_key=environment.get("AGENT_INVOICE_VERIFICATION_API_KEY") or None,
        timeout_seconds=timeout,
    )


@lru_cache(maxsize=1)
def get_material_ingestion_service() -> InMemoryMaterialIngestionService:
    from os import environ

    classifier = None
    classifier_model = None
    try:
        from app.models.decision_config import load_decision_model_settings
        from app.services.openai_material_classifier import OpenAIMaterialClassifier

        settings = load_decision_model_settings(environ)
        if settings.configured:
            from openai import AsyncOpenAI

            options: dict[str, object] = {
                "api_key": settings.api_key.get_secret_value(),
                "timeout": settings.timeout_seconds,
            }
            if settings.base_url is not None:
                options["base_url"] = str(settings.base_url)
            classifier_model = settings.material_review_model
            classifier = OpenAIMaterialClassifier(
                client=AsyncOpenAI(**options),
                model=classifier_model,
                reasoning_effort=settings.reasoning_effort,
            )
    except Exception:
        # OCR and manual classification remain usable when optional model
        # configuration or client setup is unavailable.
        classifier = None
        classifier_model = None

    return InMemoryMaterialIngestionService(
        invoice_verifier=build_invoice_verifier(environ),
        material_classifier=classifier,
        material_classifier_model=classifier_model,
    )
