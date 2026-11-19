"""Build the frozen 60/60 Precheck material and Agent benchmark manifest."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MATERIAL_LABELS_PATH = (
    PROJECT_ROOT / "data/precheck/real-material-ground-truth-v1.json"
)
BASE_AGENT_DATASET_PATH = (
    PROJECT_ROOT / "data/precheck/travel-precheck-evaluation-v1.json"
)
OUTPUT_PATH = PROJECT_ROOT / "data/precheck/travel-precheck-benchmark-v2.json"


def _material_cases(labels: dict[str, Any]) -> list[dict[str, Any]]:
    materials = labels["materials"]
    by_split = {
        split: [item["material_id"] for item in materials if item["split"] == split]
        for split in ("development", "sealed")
    }
    rows: list[dict[str, Any]] = []
    counters = {"development": 0, "sealed": 0}

    def add(split: str, variant: str, source_ids: list[str]) -> None:
        counters[split] += 1
        prefix = "DEV" if split == "development" else "SEALED"
        rows.append(
            {
                "case_id": f"MATERIAL-{prefix}-{counters[split]:03d}",
                "split": split,
                "variant": variant,
                "source_material_ids": source_ids,
            }
        )

    for split in ("development", "sealed"):
        for material_id in by_split[split]:
            add(split, "original_pdf_text", [material_id])
        for material_id in by_split[split]:
            add(split, "rendered_scan", [material_id])

    for material_id in ("REAL-001", "REAL-004", "REAL-009", "REAL-014"):
        add("development", "blurred_ocr", [material_id])
    for material_id in ("REAL-007", "REAL-022"):
        add("sealed", "blurred_ocr", [material_id])

    add("development", "multi_ticket_merge", ["REAL-009", "REAL-019"])
    add("development", "multi_ticket_merge", ["REAL-014", "REAL-019"])
    add(
        "sealed",
        "multi_ticket_merge",
        ["REAL-013", "REAL-021", "REAL-022"],
    )
    add("sealed", "duplicate_ticket", ["REAL-023", "REAL-023"])
    return rows


def _package_status(dispositions: dict[str, str]) -> str:
    values = set(dispositions.values())
    if "return_invalid" in values:
        return "rejected_before_agent"
    if "human_review" in values:
        return "human_review"
    if "reduce_amount" in values:
        return "awaiting_user_input"
    return "completed"


def _agent_cases(base: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {item["case_id"]: item for item in base["cases"]}
    rows: list[dict[str, Any]] = []
    guard_scenarios = {"duplicate", "out_of_scope", "service_error"}

    def add(split: str, case_id: str, source_ids: list[str]) -> None:
        sources = [by_id[source_id] for source_id in source_ids]
        dispositions = {
            source["category"]: source["expected_disposition"]
            for source in sources
        }
        route = (
            "ingestion_guard"
            if len(sources) == 1 and sources[0]["scenario"] in guard_scenarios
            else "model_agent"
        )
        rows.append(
            {
                "case_id": case_id,
                "split": split,
                "evaluation_route": route,
                "source_case_ids": source_ids,
                "expected_item_dispositions": dispositions,
                "expected_package_status": _package_status(dispositions),
            }
        )

    for index in range(1, 25):
        add("development", f"AGENT-DEV-{index:03d}", [f"DEV-{index:03d}"])
    development_combinations = (
        ("DEV-001", "DEV-002", "DEV-003", "DEV-004"),
        ("DEV-001", "DEV-005", "DEV-003", "DEV-004"),
        ("DEV-015", "DEV-002", "DEV-003", "DEV-004"),
        ("DEV-001", "DEV-009", "DEV-003", "DEV-004"),
        ("DEV-001", "DEV-002", "DEV-010", "DEV-004"),
        ("DEV-001", "DEV-002", "DEV-006", "DEV-004"),
        ("DEV-001", "DEV-020", "DEV-007", "DEV-008"),
        ("DEV-023", "DEV-002", "DEV-003", "DEV-004"),
        ("DEV-019", "DEV-002", "DEV-021", "DEV-022"),
        ("DEV-001", "DEV-016", "DEV-003", "DEV-004"),
        ("DEV-001", "DEV-002", "DEV-013", "DEV-014"),
        ("DEV-001", "DEV-002", "DEV-007", "DEV-008"),
    )
    for offset, source_ids in enumerate(development_combinations, start=25):
        add("development", f"AGENT-DEV-{offset:03d}", list(source_ids))

    for index in range(1, 13):
        add("sealed", f"AGENT-SEALED-{index:03d}", [f"SEALED-{index:03d}"])
    sealed_combinations = (
        ("SEALED-001", "SEALED-002", "SEALED-003", "SEALED-004"),
        ("SEALED-001", "SEALED-005", "SEALED-003", "SEALED-004"),
        ("SEALED-010", "SEALED-002", "SEALED-003", "SEALED-004"),
        ("SEALED-001", "SEALED-007", "SEALED-003", "SEALED-004"),
        ("SEALED-001", "SEALED-002", "SEALED-008", "SEALED-004"),
        ("SEALED-001", "SEALED-002", "SEALED-006", "SEALED-004"),
        ("SEALED-001", "SEALED-005", "SEALED-006", "SEALED-004"),
        ("SEALED-010", "SEALED-007", "SEALED-003", "SEALED-004"),
        ("SEALED-001", "SEALED-002", "SEALED-006", "SEALED-004"),
        ("SEALED-001", "SEALED-005", "SEALED-003", "SEALED-004"),
        ("SEALED-010", "SEALED-002", "SEALED-008", "SEALED-004"),
        ("SEALED-010", "SEALED-007", "SEALED-008", "SEALED-004"),
    )
    for offset, source_ids in enumerate(sealed_combinations, start=13):
        add("sealed", f"AGENT-SEALED-{offset:03d}", list(source_ids))
    return rows


def build() -> dict[str, Any]:
    labels = json.loads(MATERIAL_LABELS_PATH.read_text(encoding="utf-8"))
    base = json.loads(BASE_AGENT_DATASET_PATH.read_text(encoding="utf-8"))
    material_cases = _material_cases(labels)
    agent_cases = _agent_cases(base)
    return {
        "dataset_version": "precheck-travel-precheck-benchmark-v2",
        "frozen_at": date.today().isoformat(),
        "privacy": (
            "真实票据仅在本地按材料ID读取；报告不保存文件名、OCR全文、"
            "发票号码、税号、姓名或地址。模型仅接收本地脱敏后的证据文本。"
        ),
        "split_policy": (
            "材料原件及其扫描、模糊、合并变体保持同组；开发集36套，"
            "封存集24套。Agent案例同样按36/24冻结。"
        ),
        "material_cases": material_cases,
        "agent_cases": agent_cases,
    }


def main() -> int:
    payload = build()
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "material_cases": len(payload["material_cases"]),
        "material_development": sum(
            item["split"] == "development" for item in payload["material_cases"]
        ),
        "material_sealed": sum(
            item["split"] == "sealed" for item in payload["material_cases"]
        ),
        "agent_cases": len(payload["agent_cases"]),
        "agent_development": sum(
            item["split"] == "development" for item in payload["agent_cases"]
        ),
        "agent_sealed": sum(
            item["split"] == "sealed" for item in payload["agent_cases"]
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
