"""Upload the generated precheck samples to the local inspection endpoint."""

from __future__ import annotations

import json
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATERIAL_DIR = PROJECT_ROOT / "output" / "pdf" / "precheck-test-materials"
ENDPOINT = "http://127.0.0.1:8011/api/precheck/materials/inspect"

CASES = [
    ("01-rail-ticket-test.png", "ITEM-RAIL-01", "transport_ticket", "image/png"),
    ("02-hotel-invoice-test.pdf", "ITEM-HOTEL-01", "lodging_invoice", "application/pdf"),
    ("03-hotel-itemized-bill-test.png", "ITEM-HOTEL-01", "lodging_itemized_bill", "image/png"),
    ("04-meal-itinerary-test.pdf", "ITEM-MEAL-01", "travel_itinerary", "application/pdf"),
    ("05-local-transport-ticket-test.png", "ITEM-TAXI-01", "local_transport_ticket", "image/png"),
]


def main() -> None:
    results: list[dict[str, object]] = []
    with httpx.Client(timeout=120) as client:
        for filename, work_item_id, material_type, media_type in CASES:
            path = MATERIAL_DIR / filename
            with path.open("rb") as document:
                response = client.post(
                    ENDPOINT,
                    data={
                        "work_item_id": work_item_id,
                        "material_type": material_type,
                    },
                    files={"document": (filename, document, media_type)},
                )
            response.raise_for_status()
            payload = response.json()
            key_fields = {
                item["name"]: item["value"]
                for item in payload["material"]["key_fields"]
            }
            results.append(
                {
                    "file": filename,
                    "status": response.status_code,
                    "method": payload["extraction_method"],
                    "ocr_confidence": payload["ocr_confidence"],
                    "verification": payload["invoice_verification"]["status"],
                    "key_fields": key_fields,
                    "risk_flags": payload["material"]["preprocessing_risk_flags"],
                    "content_preview": payload["material"].get("extracted_text", "")[:180],
                }
            )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
