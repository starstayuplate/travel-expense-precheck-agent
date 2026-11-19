from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.material_ingestion import (
    InMemoryMaterialIngestionService,
    get_material_ingestion_service,
)


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (240, 100), "white").save(output, format="PNG")
    return output.getvalue()


def test_material_inspection_endpoint_returns_host_owned_provenance() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "电子客票 广州南至武汉 二等座 票价463.50元 2026-11-10",
            0.94,
        )
    )
    app.dependency_overrides[get_material_ingestion_service] = lambda: service
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/precheck/materials/inspect",
                data={
                    "work_item_id": "ITEM-RAIL-01",
                    "material_type": "transport_ticket",
                },
                files={
                    "document": (
                        "rail-ticket.png",
                        _png_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_material_ingestion_service, None)

    assert response.status_code == 201
    payload = response.json()
    assert payload["extraction_method"] == "local_ocr"
    assert payload["material"]["declaration_source"] == "document_ingestion"
    assert payload["material"]["ingestion_id"] == payload["ingestion_id"]
    assert payload["material"]["content_sha256"] == payload["content_sha256"]
    assert payload["invoice_verification"]["status"] == "not_applicable"


def test_material_inspection_endpoint_rejects_unsupported_binary() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: ("unused", 1.0)
    )
    app.dependency_overrides[get_material_ingestion_service] = lambda: service
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/precheck/materials/inspect",
                data={
                    "work_item_id": "ITEM-RAIL-01",
                    "material_type": "transport_ticket",
                },
                files={"document": ("fake.txt", b"not an image", "text/plain")},
            )
    finally:
        app.dependency_overrides.pop(get_material_ingestion_service, None)

    assert response.status_code == 422
    assert "仅支持" in response.json()["detail"]


def test_material_inspection_endpoint_rejects_obvious_wrong_upload_slot() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "市内交通电子行程单 网约车 起点武汉站 终点测试酒店 实付金额86.00元",
            0.99,
        )
    )
    app.dependency_overrides[get_material_ingestion_service] = lambda: service
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/precheck/materials/inspect",
                data={
                    "work_item_id": "ITEM-MEAL-01",
                    "material_type": "travel_itinerary",
                },
                files={
                    "document": (
                        "local-transport.png",
                        _png_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_material_ingestion_service, None)

    assert response.status_code == 422
    assert "市内交通票据" in response.json()["detail"]
    assert "行程/供餐证明" in response.json()["detail"]


def test_auto_inspection_endpoint_classifies_without_a_declared_slot() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "铁路电子客票 广州南至武汉 G100 高铁 二等座 票价463.50元",
            0.99,
        )
    )
    app.dependency_overrides[get_material_ingestion_service] = lambda: service
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/precheck/materials/auto-inspect",
                files={
                    "document": (
                        "rail-ticket.png",
                        _png_bytes(),
                        "image/png",
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_material_ingestion_service, None)

    assert response.status_code == 201
    payload = response.json()
    assert payload["classification"]["detected_material_type"] == "transport_ticket"
    assert payload["classification"]["suggested_work_item_id"] == "ITEM-RAIL-01"
    assert payload["classification"]["requires_confirmation"] is False
    assert payload["classification"]["expense_category"] == "transport"
    assert payload["classification"]["category_display_name"] == "交通"
    assert payload["classification"]["eligible_for_precheck"] is True
    assert payload["inspection"]["material"]["work_item_id"] == "ITEM-RAIL-01"


def test_rental_classification_confirmation_reuses_parsed_attachment() -> None:
    service = InMemoryMaterialIngestionService(
        ocr=lambda _content: (
            "电子发票（普通发票） 发票号码25442000000624469539 "
            "开票日期2025年10月13日 旅客运输服务 "
            "运输服务 租车费 价税合计（小写）¥5100.00",
            0.99,
        )
    )
    app.dependency_overrides[get_material_ingestion_service] = lambda: service
    try:
        with TestClient(app) as client:
            pending_response = client.post(
                "/api/precheck/materials/auto-inspect",
                files={
                    "document": (
                        "rental.png",
                        _png_bytes(),
                        "image/png",
                    )
                },
            )
            pending = pending_response.json()
            confirm_response = client.post(
                "/api/precheck/materials/confirm-classification",
                json={
                    "ingestion_id": pending["inspection"]["ingestion_id"],
                    "choice": "local_rental",
                },
            )
    finally:
        app.dependency_overrides.pop(get_material_ingestion_service, None)

    assert pending_response.status_code == 201
    assert pending["classification"]["detected_material_type"] == (
        "vehicle_rental_invoice"
    )
    assert pending["inspection"] is not None
    assert confirm_response.status_code == 200
    confirmed = confirm_response.json()
    assert confirmed["ingestion_id"] == pending["inspection"]["ingestion_id"]
    assert confirmed["material"]["work_item_id"] == "ITEM-TAXI-01"
    assert confirmed["material"]["material_type"] == "local_transport_ticket"
