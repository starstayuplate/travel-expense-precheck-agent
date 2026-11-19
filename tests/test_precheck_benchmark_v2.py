from __future__ import annotations

from collections import Counter

from scripts.build_precheck_benchmark_v2 import build


def test_benchmark_has_frozen_36_24_splits_for_both_layers() -> None:
    benchmark = build()

    for key in ("material_cases", "agent_cases"):
        cases = benchmark[key]
        assert len(cases) == 60
        assert Counter(item["split"] for item in cases) == {
            "development": 36,
            "sealed": 24,
        }
        assert len({item["case_id"] for item in cases}) == 60


def test_real_material_variants_never_cross_splits() -> None:
    benchmark = build()
    seen: dict[str, str] = {}
    for case in benchmark["material_cases"]:
        for material_id in case["source_material_ids"]:
            assert seen.setdefault(material_id, case["split"]) == case["split"]


def test_material_benchmark_covers_required_real_world_variants() -> None:
    benchmark = build()
    variants = {item["variant"] for item in benchmark["material_cases"]}
    assert {
        "original_pdf_text",
        "rendered_scan",
        "blurred_ocr",
        "multi_ticket_merge",
        "duplicate_ticket",
    }.issubset(variants)


def test_agent_benchmark_covers_guard_and_multi_item_cases() -> None:
    benchmark = build()
    cases = benchmark["agent_cases"]
    assert any(item["evaluation_route"] == "ingestion_guard" for item in cases)
    assert any(len(item["source_case_ids"]) == 4 for item in cases)
