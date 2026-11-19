import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.models.source_backed_rule_catalog import SourceBackedRuleCatalog
from app.services.source_backed_rule_catalog import (
    DEFAULT_CATALOG_PATH,
    CatalogIntegrityError,
    load_source_backed_rule_catalog,
    verify_catalog_against_frozen_corpus,
)


AGENT_ROOT = Path(__file__).resolve().parents[1]
RAG_ROOT = AGENT_ROOT.parent / "enterprise-knowledge-base-rag"
CORPUS_DIRECTORY = (
    RAG_ROOT / "demo" / "portfolio-v1" / "source-corpus"
)
INDEX_METADATA_PATH = (
    RAG_ROOT
    / ".runtime"
    / "source-corpus"
    / "index"
    / "policies.metadata.json"
)


def test_catalog_loads_reviewed_structured_rules() -> None:
    catalog = load_source_backed_rule_catalog()

    assert catalog.catalog_version == "precheck-source-backed-rule-catalog-v1"
    assert len(catalog.sources) == 9
    assert len(catalog.evidence_fragments) == 35
    assert len(catalog.rules) == 29
    assert {rule.rule_type for rule in catalog.rules} == {
        "transport_class",
        "transport_actual_expense",
        "lodging_limit",
        "allowance_table",
        "behavior",
        "material_requirement",
    }


def test_catalog_keeps_dynamic_lodging_and_allowance_values_in_fen() -> None:
    catalog = load_source_backed_rule_catalog()

    wuhan_other_funds = catalog.rule_by_id(
        "RULE-LODGING-OTHER-FUNDS-OTHER-CITIES"
    )
    assert wuhan_other_funds.destination_scope == "other_cities"
    assert "武汉市" not in wuhan_other_funds.excluded_cities
    assert wuhan_other_funds.rates_fen_per_person_day.amount_for("other") == 40_000

    meal = catalog.rule_by_id("RULE-MEAL-DAILY-ALLOWANCE")
    assert meal.amount_fen == 10_000
    assert meal.special_amount_fen == 12_000
    assert "青海省" in meal.special_destination_provinces

    local_transport = catalog.rule_by_id(
        "RULE-LOCAL-TRANSPORT-DAILY-ALLOWANCE"
    )
    assert local_transport.amount_fen == 8_000


def test_catalog_matches_frozen_source_blocks_and_rag_chunks() -> None:
    if not CORPUS_DIRECTORY.exists() or not INDEX_METADATA_PATH.exists():
        pytest.skip("requires a sibling RAG checkout with a built source index")
    catalog = load_source_backed_rule_catalog()

    report = verify_catalog_against_frozen_corpus(
        catalog,
        corpus_directory=CORPUS_DIRECTORY,
        index_metadata_path=INDEX_METADATA_PATH,
    )

    assert report.verified is True
    assert report.source_count == 9
    assert report.evidence_fragment_count == 35
    assert report.rule_count == 29
    assert report.automatically_executable_rule_count == 0


def test_tampered_source_text_fails_integrity_verification() -> None:
    if not CORPUS_DIRECTORY.exists() or not INDEX_METADATA_PATH.exists():
        pytest.skip("requires a sibling RAG checkout with a built source index")
    catalog = load_source_backed_rule_catalog()
    raw = catalog.model_dump(mode="json")
    raw["evidence_fragments"][0]["source_text"] += "（已篡改）"
    tampered_catalog = SourceBackedRuleCatalog.model_validate(raw)

    with pytest.raises(CatalogIntegrityError, match="来源块文本不一致"):
        verify_catalog_against_frozen_corpus(
            tampered_catalog,
            corpus_directory=CORPUS_DIRECTORY,
            index_metadata_path=INDEX_METADATA_PATH,
        )


def test_unknown_validity_sources_cannot_be_marked_automatically_executable() -> None:
    raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    raw["transport_class_rules"][0]["review"][
        "current_applicability_status"
    ] = "verified_active"

    with pytest.raises(
        ValidationError,
        match="只有全部绑定来源均为declared_active",
    ):
        SourceBackedRuleCatalog.model_validate(raw)


def test_reviewed_translation_is_not_the_same_as_current_execution_permission() -> None:
    catalog = load_source_backed_rule_catalog()

    assert all(
        rule.review.translation_status == "approved_structured_translation"
        for rule in catalog.rules
    )
    assert all(
        rule.review.current_applicability_status == "validity_unknown"
        for rule in catalog.rules
    )
    assert not any(
        catalog.automatic_execution_allowed(rule.rule_id)
        for rule in catalog.rules
    )


def test_rule_bound_source_scope_excludes_unrelated_policy_documents() -> None:
    catalog = load_source_backed_rule_catalog()

    assert catalog.source_ids_for_rules(
        ("RULE-TRANSPORT-OTHER-FUNDS-OTHER",)
    ) == ("SYSU-005",)
    assert catalog.source_ids_for_rules(
        ("RULE-LODGING-OTHER-FUNDS-OTHER-CITIES",)
    ) == ("SYSU-006",)
    assert catalog.source_ids_for_rules(
        (
            "RULE-MEAL-DAILY-ALLOWANCE",
            "RULE-NATURAL-DAYS-INCLUSIVE",
            "RULE-MEAL-COVERED-REGULAR-MEAL-DEDUCTION",
        )
    ) == ("SYSU-007", "SYSU-015", "SYSU-030")
