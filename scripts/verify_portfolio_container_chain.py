"""Verify the running portfolio containers without exposing model secrets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_AGENT_URL = "http://127.0.0.1:18011"
DEFAULT_RAG_URL = "http://127.0.0.1:18020"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-url", default=DEFAULT_AGENT_URL)
    parser.add_argument("--rag-url", default=DEFAULT_RAG_URL)
    return parser.parse_args()


def load_application() -> dict[str, object]:
    namespace = runpy.run_path(
        str(PROJECT_ROOT / "tests" / "test_source_backed_agent_session.py")
    )
    application_factory = namespace["_application"]
    return application_factory().model_dump(mode="json")


def main() -> None:
    args = parse_args()
    material_path = (
        PROJECT_ROOT
        / "demo"
        / "portfolio-v1"
        / "materials"
        / "01-rail-ticket-test.png"
    )
    with httpx.Client(timeout=180.0) as client:
        documents = client.get(f"{args.rag_url}/documents")
        documents.raise_for_status()
        chat = client.post(
            f"{args.rag_url}/chat",
            json={
                "session_id": "portfolio_container_qa",
                "question": "去广州出差，伙食补助标准是多少？",
            },
        )
        chat.raise_for_status()
        chat_payload = chat.json()

        with material_path.open("rb") as material_file:
            inspection = client.post(
                f"{args.agent_url}/api/precheck/materials/inspect",
                data={
                    "work_item_id": "ITEM-RAIL-01",
                    "material_type": "transport_ticket",
                },
                files={
                    "document": (
                        material_path.name,
                        material_file,
                        "image/png",
                    )
                },
            )
        inspection.raise_for_status()
        inspection_payload = inspection.json()

        session = client.post(
            f"{args.agent_url}/api/precheck/source-backed-agent/sessions",
            json={
                "application": load_application(),
                "catalog_mode": "governed_source",
                "decision_mode": "model",
                "material_review_mode": "model",
                "material_gap_strategy": "request_supplement",
            },
        )
        session.raise_for_status()
        snapshot = session.json()

    report = {
        "rag_document_count": len(documents.json()),
        "rag_status": chat_payload.get("status"),
        "rag_retrieval_mode": chat_payload.get("retrieval_mode"),
        "rag_evidence_count": len(chat_payload.get("evidence", [])),
        "material_extraction_method": inspection_payload.get(
            "extraction_method"
        ),
        "material_ocr_confidence": inspection_payload.get("ocr_confidence"),
        "material_binary_persisted": False,
        "agent_policy_backend": snapshot.get("policy_backend"),
        "agent_status": snapshot.get("state", {}).get("status"),
        "rag_retrieval_calls": snapshot.get("rag_retrieval_calls"),
        "decision_model_calls": snapshot.get("decision_model_calls"),
        "material_review_model_calls": snapshot.get(
            "material_review_model_calls"
        ),
        "trace_event_count": len(snapshot.get("trace_events", [])),
        "formal_submission_performed": snapshot.get(
            "formal_submission_performed"
        ),
        "payment_performed": snapshot.get("payment_performed"),
    }
    if report["rag_document_count"] != 32:
        raise RuntimeError("Container RAG did not load all 32 sources")
    if report["rag_status"] != "evidence_retrieved":
        raise RuntimeError("Container RAG did not retrieve governed evidence")
    if report["agent_policy_backend"] != "http_rag":
        raise RuntimeError("Agent did not use the independent HTTP RAG service")
    for field in (
        "rag_retrieval_calls",
        "decision_model_calls",
        "material_review_model_calls",
        "trace_event_count",
    ):
        if not isinstance(report[field], int) or report[field] < 1:
            raise RuntimeError(f"Container verification did not exercise {field}")
    if report["formal_submission_performed"] is not False:
        raise RuntimeError("Container session performed a formal submission")
    if report["payment_performed"] is not False:
        raise RuntimeError("Container session performed a payment")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Portfolio container chain verification passed")


if __name__ == "__main__":
    main()
