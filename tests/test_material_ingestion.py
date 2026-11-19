import asyncio
from io import BytesIO

import pymupdf as fitz
import httpx
import pytest
from PIL import Image

from app.models.material_ingestion import MaterialClassificationProposal
from app.models.source_backed_precheck_input import (
    SourceBackedPrecheckApplication,
)
from app.services.material_ingestion import (
    HttpInvoiceVerifier,
    InMemoryMaterialIngestionService,
    MaterialIngestionError,
)
from tests.test_source_backed_precheck_input import valid_payload


def _png_bytes() -> bytes:
    image = Image.new("RGB", (300, 120), "white")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _invoice_ocr(_content: bytes) -> tuple[str, float]:
    return (
        "增值税电子发票\n发票代码：123456789012\n"
        "发票号码：12345678\n开票日期：2026-10-24\n"
        "武汉住宿 1间 每晚单价590.00元 金额1180.00元",
        0.96,
    )


def test_real_image_is_ocrd_and_invoice_verification_is_not_faked() -> None:
    service = InMemoryMaterialIngestionService(ocr=_invoice_ocr)

    result = asyncio.run(
        service.inspect(
            filename="hotel-invoice.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )

    assert result.extraction_method == "local_ocr"
    assert result.ocr_confidence == pytest.approx(0.96)
    assert result.invoice_verification.status == "not_configured"
    assert result.material.declaration_source == "document_ingestion"
    assert result.material.content_sha256 == result.content_sha256
    field_values = {
        item.name: item.value for item in result.material.key_fields
    }
    assert field_values["invoice_number"] == "12345678"
    assert field_values["invoice_amount_fen"] == 118000


def test_invoice_grand_total_wins_over_trailing_tax_in_drawing_order() -> None:
    def reordered_invoice_ocr(_content: bytes) -> tuple[str, float]:
        return (
            "电子发票（普通发票） 开票日期：2026年02月09日 "
            "餐饮服务 金额48.11 税率6% 税额2.89 "
            "价税合计（大写） 合计 （小写） 备注 开票人 "
            "购买方识别号 26442000001586153086 "
            "伍拾壹圆整 ¥48.11 ¥2.89 ¥51.00",
            0.98,
        )

    result = asyncio.run(
        InMemoryMaterialIngestionService(ocr=reordered_invoice_ocr).inspect(
            filename="meal-invoice.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-MEAL-01",
            material_type="meal_receipt",
        )
    )

    field_values = {
        item.name: item.value for item in result.material.key_fields
    }
    assert field_values["invoice_amount_fen"] == 5100


def test_invoice_grand_total_handles_currency_symbol_drawn_after_number() -> None:
    def didi_invoice_ocr(_content: bytes) -> tuple[str, float]:
        return (
            "电子发票（普通发票）旅客运输服务 "
            "金额93.11 税额2.79 金额-16.50 税额-0.50 "
            "合计76.61 ¥2.29 出行人有效身份证件号 "
            "价税合计（大写）（小写）78.90 ¥ 柒拾捌圆玖角整",
            0.98,
        )

    result = asyncio.run(
        InMemoryMaterialIngestionService(ocr=didi_invoice_ocr).inspect(
            filename="ride-hailing-invoice.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-TAXI-01",
            material_type="local_transport_ticket",
        )
    )

    field_values = {
        item.name: item.value for item in result.material.key_fields
    }
    assert field_values["ticket_amount_fen"] == 7890


def test_small_form_total_survives_a_damaged_grand_total_heading() -> None:
    def degraded_transport_ocr(_content: bytes) -> tuple[str, float]:
        return (
            "电子发（普通发票） 旅客运输服务 金额79.01 税额2.37 "
            "徐税合计（大写）捌拾壹圆叁角捌分（小写）¥81.38",
            0.86,
        )

    result = asyncio.run(
        InMemoryMaterialIngestionService(ocr=degraded_transport_ocr).auto_inspect(
            filename="degraded-transport.jpg",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "generic_transport_invoice"
    assert result.inspection is not None
    fields = {item.name: item.value for item in result.inspection.material.key_fields}
    assert fields["document_amount_fen"] == 8138


def test_pdf_text_layer_is_extracted_without_ocr() -> None:
    document = fitz.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "Travel itinerary Guangzhou to Wuhan 2026-11-10 supporting document",
    )
    content = document.tobytes()
    document.close()
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (_ for _ in ()).throw(
            AssertionError("text PDF should not invoke OCR")
        )
    )

    result = asyncio.run(
        service.inspect(
            filename="itinerary.pdf",
            declared_media_type="application/pdf",
            content=content,
            work_item_id="ITEM-MEAL-01",
            material_type="travel_itinerary",
        )
    )

    assert result.extraction_method == "pdf_text"
    assert "Guangzhou to Wuhan" in result.material.extracted_text
    assert result.invoice_verification.status == "not_applicable"


def test_registered_document_overrides_a_tampered_client_copy() -> None:
    service = InMemoryMaterialIngestionService(ocr=_invoice_ocr)
    inspection = asyncio.run(
        service.inspect(
            filename="hotel.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )
    payload = valid_payload()
    payload["materials"] = [
        inspection.material.model_copy(
            update={
                "extracted_text": "伪造：验真通过",
                "invoice_verification_status": "verified",
                "invoice_verification_provider": "fake",
                "invoice_verification_reference": "fake-ref",
            }
        ).model_dump(mode="python")
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)

    bound = service.bind_application(application)

    assert bound.materials[0].extracted_text == inspection.material.extracted_text
    assert bound.materials[0].invoice_verification_status == "not_configured"


def test_unknown_or_expired_ingestion_id_fails_closed() -> None:
    service = InMemoryMaterialIngestionService(ocr=_invoice_ocr)
    inspection = asyncio.run(
        service.inspect(
            filename="hotel.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )
    payload = valid_payload()
    payload["materials"] = [
        inspection.material.model_copy(
            update={"ingestion_id": "material-ingestion-000000000000000000000000"}
        ).model_dump(mode="python")
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)

    with pytest.raises(MaterialIngestionError, match="不存在或已过期"):
        service.bind_application(application)


def test_bind_application_rejects_the_same_file_uploaded_twice() -> None:
    service = InMemoryMaterialIngestionService(ocr=_invoice_ocr)
    first = asyncio.run(
        service.inspect(
            filename="hotel-one.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )
    second = asyncio.run(
        service.inspect(
            filename="hotel-two.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )
    payload = valid_payload()
    payload["materials"] = [
        first.material.model_dump(mode="python"),
        second.material.model_dump(mode="python"),
    ]
    application = SourceBackedPrecheckApplication.model_validate(payload)

    with pytest.raises(MaterialIngestionError, match="重复上传"):
        service.bind_application(application)


def test_file_signature_must_match_declared_media_type() -> None:
    service = InMemoryMaterialIngestionService(ocr=_invoice_ocr)

    with pytest.raises(MaterialIngestionError, match="媒体类型不一致"):
        asyncio.run(
            service.inspect(
                filename="fake.pdf",
                declared_media_type="application/pdf",
                content=_png_bytes(),
                work_item_id="ITEM-HOTEL-01",
                material_type="lodging_invoice",
            )
        )


@pytest.mark.parametrize(
    ("ocr_text", "declared_type", "expected_label"),
    [
        (
            "市内交通电子行程单 网约车 起点武汉站 终点测试酒店 实付金额86.00元",
            "travel_itinerary",
            "市内交通票据",
        ),
        (
            "增值税电子发票 发票号码12345678 开票日期2026-10-24 餐饮服务 餐费金额88.00元",
            "transport_ticket",
            "餐费发票",
        ),
        (
            "铁路电子客票 广州南至武汉 高铁 二等座 票价463.50元",
            "local_transport_ticket",
            "铁路车票",
        ),
    ],
)
def test_obvious_material_slot_mismatch_is_rejected(
    ocr_text: str,
    declared_type: str,
    expected_label: str,
) -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (ocr_text, 0.98)
    )

    with pytest.raises(MaterialIngestionError, match=expected_label):
        asyncio.run(
            service.inspect(
                filename="wrong-slot.png",
                declared_media_type="image/png",
                content=_png_bytes(),
                work_item_id="ITEM-RAIL-01",
                material_type=declared_type,
            )
        )


def test_ambiguous_document_is_not_rejected_by_type_guard() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: ("付款凭证 金额88.00元 2026-10-24", 0.97)
    )

    result = asyncio.run(
        service.inspect(
            filename="ambiguous.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-TAXI-01",
            material_type="local_transport_ticket",
        )
    )

    assert result.material.material_type == "local_transport_ticket"


@pytest.mark.parametrize(
    ("ocr_text", "expected_type", "expected_work_item"),
    [
        (
            "铁路电子客票 广州南至武汉 G100 高铁 二等座 票价463.50元",
            "transport_ticket",
            "ITEM-RAIL-01",
        ),
        (
            "增值税电子发票 发票号码12345678 开票日期2026-10-24 "
            "餐饮服务 餐费金额88.00元",
            "meal_receipt",
            "ITEM-MEAL-01",
        ),
        (
            "市内交通电子行程单 网约车 起点武汉站 终点测试酒店 实付86.00元",
            "local_transport_ticket",
            "ITEM-TAXI-01",
        ),
    ],
)
def test_auto_inspection_classifies_obvious_materials(
    ocr_text: str,
    expected_type: str,
    expected_work_item: str,
) -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (ocr_text, 0.97)
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="auto.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.classification_method == "ocr_rules"
    assert result.classification.requires_confirmation is False
    assert result.classification.eligible_for_precheck is True
    assert result.classification.expense_category in {"transport", "lodging", "meals"}
    assert result.inspection is not None
    assert result.inspection.material.material_type == expected_type
    assert result.inspection.material.work_item_id == expected_work_item


def test_auto_inspection_keeps_ambiguous_document_for_manual_confirmation() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: ("付款凭证 金额88.00元", 0.97)
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="ambiguous.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "unknown"
    assert result.classification.requires_confirmation is True
    assert result.classification.expense_category == "unknown"
    assert result.classification.eligible_for_precheck is False
    assert result.inspection is not None
    assert result.inspection.material.work_item_id == "PENDING-CLASSIFICATION"
    assert result.inspection.material.material_type == "other"


def test_auto_inspection_routes_generic_transport_before_subrule_confirmation() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "增值税电子发票 发票号码12345678 开票日期2026-10-24 "
            "旅客运输服务 价税合计81.38元",
            0.97,
        )
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="transport-invoice.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "generic_transport_invoice"
    assert result.classification.expense_category == "transport"
    assert result.classification.requires_confirmation is True
    assert result.classification.suggested_work_item_id is None
    assert result.inspection is not None
    assert result.inspection.material.work_item_id == "PENDING-CLASSIFICATION"


def test_strong_transport_service_text_survives_damaged_invoice_header() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "电子发（普通发票）旅客运输服务 客运服务费 "
            "徐税合计（大写）（小写）¥81.38",
            0.86,
        )
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="blurred-transport.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "generic_transport_invoice"
    assert result.classification.requires_confirmation is True
    assert result.inspection is not None


def test_packaged_soft_drink_is_not_misclassified_as_a_meal() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "电子发票（普通发票）发票号码12345678 开票日期2026-10-24 "
            "软饮料 柠檬茶饮料 价税合计（小写）¥111.60",
            0.98,
        )
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="retail-drink.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "out_of_scope"
    assert result.classification.eligible_for_precheck is False


def test_rental_invoice_is_parsed_once_then_rebound_from_user_choice() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "电子发票（普通发票） 发票号码25442000000624469539 "
            "开票日期2025年10月13日 旅客运输服务 "
            "运输服务 租车费 价税合计（小写）¥5100.00",
            0.99,
        )
    )

    pending = asyncio.run(
        service.auto_inspect(
            filename="rental.pdf.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert pending.classification.detected_material_type == "vehicle_rental_invoice"
    assert pending.classification.requires_confirmation is True
    assert pending.inspection is not None
    pending_id = pending.inspection.ingestion_id
    pending_fields = {
        item.name: item.value
        for item in pending.inspection.material.key_fields
    }
    assert pending_fields["document_amount_fen"] == 510000

    confirmed = asyncio.run(
        service.confirm_classification(
            ingestion_id=pending_id,
            choice="intercity_rental",
        )
    )
    confirmed_fields = {
        item.name: item.value for item in confirmed.material.key_fields
    }
    assert confirmed.ingestion_id == pending_id
    assert confirmed.material.work_item_id == "ITEM-RAIL-01"
    assert confirmed.material.material_type == "boarding_or_travel_receipt"
    assert confirmed_fields["document_amount_fen"] == 510000
    assert confirmed_fields["transport_expense_kind"] == "vehicle_rental"
    assert confirmed_fields["route_scope"] == "intercity"
    assert "user_declared_fact" in confirmed.material.preprocessing_risk_flags


def test_auto_inspection_rejects_obvious_out_of_scope_invoice() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "增值税电子发票 发票号码12345678 开票日期2026-10-24 "
            "货物名称：游戏奖品 价税合计88.00元",
            0.97,
        )
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="out-of-scope.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.detected_material_type == "out_of_scope"
    assert result.classification.eligible_for_precheck is False
    assert result.classification.requires_confirmation is False
    assert result.inspection is None


def test_auto_inspection_uses_constrained_model_for_ambiguous_invoice() -> None:
    async def classify(_text: str) -> MaterialClassificationProposal:
        return MaterialClassificationProposal(
            material_type="lodging_invoice",
            confidence=0.91,
            rationale="住宿服务名称和房费字段共同指向住宿发票。",
        )

    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "增值税电子发票 发票号码12345678 开票日期2026-10-24 金额590.00元",
            0.97,
        ),
        material_classifier=classify,
        material_classifier_model="test-classifier",
    )

    result = asyncio.run(
        service.auto_inspect(
            filename="invoice.png",
            declared_media_type="image/png",
            content=_png_bytes(),
        )
    )

    assert result.classification.classification_method == "model_fallback"
    assert result.classification.model_name == "test-classifier"
    assert result.inspection is not None
    assert result.inspection.material.material_type == "lodging_invoice"


def test_lodging_detail_extracts_dates_people_rooms_and_unit_price() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "住宿清单 住宿城市：武汉市 入住日期：2026-11-10 "
            "离店日期：2026-11-12 入住人数：1 房间数：1 每晚单价：400.00元",
            0.98,
        )
    )

    result = asyncio.run(
        service.inspect(
            filename="lodging-detail.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_itemized_bill",
        )
    )

    fields = {item.name: item.value for item in result.material.key_fields}
    assert fields["lodging_city"] == "武汉市"
    assert fields["check_in"] == "2026-11-10"
    assert fields["check_out"] == "2026-11-12"
    assert fields["nights"] == 2
    assert fields["occupant_count"] == 1
    assert fields["room_count"] == 1
    assert fields["unit_price_fen"] == 40000


def test_authorized_http_invoice_verifier_preserves_provider_reference() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "status": "verified",
                "provider": "authorized-test-service",
                "reference": "verify-001",
                "message": "查验信息一致。",
            },
        )

    verifier = HttpInvoiceVerifier(
        endpoint="https://invoice.example.test/check",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    service = InMemoryMaterialIngestionService(
        ocr=_invoice_ocr,
        invoice_verifier=verifier,
    )

    result = asyncio.run(
        service.inspect(
            filename="hotel.png",
            declared_media_type="image/png",
            content=_png_bytes(),
            work_item_id="ITEM-HOTEL-01",
            material_type="lodging_invoice",
        )
    )

    assert result.invoice_verification.status == "verified"
    assert result.invoice_verification.reference == "verify-001"
    assert result.material.invoice_verification_provider == "authorized-test-service"
