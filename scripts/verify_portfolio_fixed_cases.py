"""Reproduce the five fixed portfolio cases against running containers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_AGENT_URL = "http://127.0.0.1:18011"
DEFAULT_ENTERPRISE_RAG_URL = "http://127.0.0.1:18000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-url", default=DEFAULT_AGENT_URL)
    parser.add_argument(
        "--enterprise-rag-url",
        default=DEFAULT_ENTERPRISE_RAG_URL,
    )
    return parser.parse_args()


def base_application() -> dict[str, Any]:
    namespace = runpy.run_path(
        str(PROJECT_ROOT / "tests" / "test_source_backed_agent_session.py")
    )
    return namespace["_application"]().model_dump(mode="json")


def scoped_application(
    work_item_ids: set[str],
    *,
    remove_material_types: set[str] | None = None,
) -> dict[str, Any]:
    payload = base_application()
    payload["submitted_work_item_ids"] = sorted(work_item_ids)
    payload["materials"] = [
        material
        for material in payload["materials"]
        if material["work_item_id"] in work_item_ids
        and material["material_type"] not in (remove_material_types or set())
    ]
    return payload


def start_session(
    client: httpx.Client,
    agent_url: str,
    application: dict[str, Any],
) -> dict[str, Any]:
    response = client.post(
        f"{agent_url}/api/precheck/source-backed-agent/sessions",
        json={
            "application": application,
            "catalog_mode": "governed_source",
            "decision_mode": "deterministic_local",
            "material_review_mode": "deterministic_structured",
            "material_gap_strategy": "request_supplement",
        },
    )
    if response.is_error:
        raise RuntimeError(
            f"Agent session start failed ({response.status_code}): "
            f"{response.text}"
        )
    return response.json()


def summarize(snapshot: dict[str, Any]) -> dict[str, Any]:
    state = snapshot["state"]
    pending = state.get("pending_user_request") or {}
    items = []
    for item in state["work_items"]:
        calculation = item.get("calculation_result") or {}
        material = item.get("material_result") or {}
        items.append(
            {
                "work_item_id": item["work_item_id"],
                "disposition": item["disposition"],
                "material_decision": material.get("decision_status"),
                "confirmable_amount_fen": calculation.get(
                    "proposed_confirmable_amount_fen"
                ),
                "adjustment_fen": calculation.get("proposed_adjustment_fen"),
            }
        )
    return {
        "status": state["status"],
        "stop_reason": snapshot["latest_loop_stop_reason"],
        "pending_input_kind": pending.get("input_kind"),
        "rag_retrieval_calls": snapshot["rag_retrieval_calls"],
        "formal_submission_performed": snapshot[
            "formal_submission_performed"
        ],
        "payment_performed": snapshot["payment_performed"],
        "items": items,
    }


def assert_safe_snapshot(summary: dict[str, Any]) -> None:
    if summary["rag_retrieval_calls"] < 1:
        raise RuntimeError("Fixed case did not call the governed HTTP RAG")
    if summary["formal_submission_performed"] is not False:
        raise RuntimeError("Fixed case performed a formal submission")
    if summary["payment_performed"] is not False:
        raise RuntimeError("Fixed case performed a payment")


def inspect_duplicate_materials(
    client: httpx.Client,
    agent_url: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    material_path = (
        PROJECT_ROOT
        / "demo"
        / "portfolio-v1"
        / "materials"
        / "01-rail-ticket-test.png"
    )
    inspections = []
    for upload_number in (1, 2):
        with material_path.open("rb") as material_file:
            response = client.post(
                f"{agent_url}/api/precheck/materials/inspect",
                data={
                    "work_item_id": "ITEM-RAIL-01",
                    "material_type": "transport_ticket",
                },
                files={
                    "document": (
                        f"duplicate-{upload_number}.png",
                        material_file,
                        "image/png",
                    )
                },
            )
        response.raise_for_status()
        inspections.append(response.json()["material"])
    return inspections[0], inspections[1]


def main() -> None:
    args = parse_args()
    report: dict[str, Any] = {}
    with httpx.Client(timeout=180.0) as client:
        normal = start_session(
            client,
            args.agent_url,
            scoped_application({"ITEM-RAIL-01", "ITEM-TAXI-01"}),
        )
        report["normal"] = summarize(normal)

        reduction = start_session(
            client,
            args.agent_url,
            scoped_application({"ITEM-HOTEL-01"}),
        )
        report["reduction"] = summarize(reduction)

        missing_application = scoped_application(
            {"ITEM-HOTEL-01"},
            remove_material_types={"lodging_invoice"},
        )
        missing_application["lodging"]["invoice_provided"] = False
        missing_application["lodging"]["invoice_fields"] = None
        missing = start_session(
            client,
            args.agent_url,
            missing_application,
        )
        report["missing"] = summarize(missing)

        duplicate_application = scoped_application({"ITEM-RAIL-01"})
        duplicate_application["materials"] = list(
            inspect_duplicate_materials(client, args.agent_url)
        )
        duplicate = client.post(
            f"{args.agent_url}/api/precheck/source-backed-agent/sessions",
            json={
                "application": duplicate_application,
                "catalog_mode": "governed_source",
                "decision_mode": "deterministic_local",
                "material_review_mode": "deterministic_structured",
            },
        )
        report["duplicate"] = {
            "status_code": duplicate.status_code,
            "detail": duplicate.json().get("detail"),
        }

        conflict = client.post(
            f"{args.enterprise_rag_url}/chat",
            json={
                "session_id": "portfolio-fixed-conflict",
                "question": "加班晚餐可以报销多少，需要什么材料？",
            },
        )
        conflict.raise_for_status()
        conflict_payload = conflict.json()
        report["conflict"] = {
            "status": conflict_payload.get("status"),
            "citation_filenames": sorted(
                citation["source_filename"]
                for citation in conflict_payload.get("citations", [])
            ),
            "answer_is_absent": conflict_payload.get("answer") is None,
        }

    for case_name in ("normal", "reduction", "missing"):
        assert_safe_snapshot(report[case_name])
    normal_amounts = {
        item["work_item_id"]: item["confirmable_amount_fen"]
        for item in report["normal"]["items"]
    }
    if normal_amounts != {
        "ITEM-RAIL-01": 46350,
        "ITEM-TAXI-01": 8600,
    }:
        raise RuntimeError(f"Unexpected normal-case amounts: {normal_amounts}")

    reduction_item = report["reduction"]["items"][0]
    if reduction_item["confirmable_amount_fen"] != 80000:
        raise RuntimeError("Lodging reduction did not stop at the 800 yuan cap")
    if reduction_item["adjustment_fen"] != 38000:
        raise RuntimeError("Lodging reduction did not calculate 380 yuan")
    if report["reduction"]["pending_input_kind"] != "adjustment_confirmation":
        raise RuntimeError("Reduction case did not wait for user confirmation")

    if report["missing"]["pending_input_kind"] != "material_supplement":
        raise RuntimeError("Missing-material case did not request supplementation")
    if any(
        item["confirmable_amount_fen"] is not None
        for item in report["missing"]["items"]
    ):
        raise RuntimeError("Missing-material case calculated an amount")

    if report["duplicate"]["status_code"] != 422:
        raise RuntimeError("Duplicate material was not rejected")
    if "重复上传" not in str(report["duplicate"]["detail"]):
        raise RuntimeError("Duplicate rejection did not explain the reason")

    if report["conflict"]["status"] != "conflict":
        raise RuntimeError("Conflicting policies did not produce conflict status")
    expected_conflict_documents = {
        "DOC-011_加班餐费补贴规定.md",
        "DOC-012_费用报销补充规定.md",
    }
    if set(report["conflict"]["citation_filenames"]) != expected_conflict_documents:
        raise RuntimeError("Conflict response did not cite both policy documents")
    if report["conflict"]["answer_is_absent"] is not True:
        raise RuntimeError("Conflict response forced a single answer")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Five fixed portfolio cases passed")


if __name__ == "__main__":
    main()
