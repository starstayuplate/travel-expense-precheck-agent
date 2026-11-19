from datetime import date, datetime, timezone

from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation

from app.services.citation_metadata import (
    match_citation_metadata,
    classify_citation_declaration,
    select_active_document_ids,
)

def test_selects_only_current_active_document_ids() -> None:
    active = RagDocumentMetadataRecord(
        document_id="doc-active",
        source_filename="DOC-010.md",
        stored_filename="doc-active.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-010",
        version="3.5",
        status="active",
        effective_date=date(2018, 8, 1),
        metadata_source="frontmatter",
    )
    disabled = active.model_copy(
    update={
        "document_id": "doc-disabled",
        "stored_filename": "doc-disabled.md",
        "status": "disabled",
    }
)

    future = active.model_copy(
        update={
            "document_id": "doc-future",
            "stored_filename": "doc-future.md",
            "effective_date": date(2027, 1, 1),
        }
    )

    unavailable = active.model_copy(
        update={
            "document_id": "doc-unavailable",
            "stored_filename": "doc-unavailable.md",
            "policy_id": None,
            "version": None,
            "status": None,
            "effective_date": None,
            "metadata_source": "unavailable",
        }
    )
    historical = RagDocumentMetadataRecord(
        document_id="SYSU-002",
        source_filename="SYSU-002.md",
        stored_filename="SYSU-002.md",
        content_hash="b" * 64,
        size_bytes=100,
        version="travel-policy-corpus",
        status="historical",
        metadata_source="corpus_manifest",
        source_title="中山大学差旅费管理办法（2022）",
        source_url="https://example.edu/SYSU-002",
        snapshot_at_utc=datetime(2026, 10, 15, tzinfo=timezone.utc),
    )
    validity_unknown = historical.model_copy(
        update={
            "document_id": "SYSU-006",
            "source_filename": "SYSU-006.md",
            "stored_filename": "SYSU-006.md",
            "status": "validity_unknown",
            "source_url": "https://example.edu/SYSU-006",
        }
    )
    result = select_active_document_ids(
        records=[
            active,
            disabled,
            future,
            unavailable,
            historical,
            validity_unknown,
        ],
        as_of=date(2026, 10, 2),
    )

    assert result == {"doc-active"}

def test_matches_document_id_even_when_filenames_are_same() -> None:
    doc_a = RagDocumentMetadataRecord(
        document_id="doc-A",
        source_filename="DOC-011.md",
        stored_filename="doc-A.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="1.0",
        status="active",
        effective_date=date(2022, 8, 1),
        metadata_source="frontmatter",
    )
    doc_b = RagDocumentMetadataRecord(
        document_id="doc-B",
        source_filename="DOC-011.md",
        stored_filename="doc-B.md",
        content_hash="b" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="2.0",
        status="disabled",
        effective_date=date(2023, 8, 1),
        metadata_source="frontmatter",
    )
    citation = Citation(
        evidence_rank=1,
        document_id="doc-B",
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )

    matched = match_citation_metadata(citation, [doc_a, doc_b])

    assert matched is doc_b
    assert matched.status == "disabled"
    assert match_citation_metadata(
        citation.model_copy(update={"document_id": None}),
        [doc_a, doc_b],
    ) is None

    assert match_citation_metadata(
        citation.model_copy(update={"document_id": "doc-C"}),
        [doc_a, doc_b],
    ) is None

    assert match_citation_metadata(
        citation,
        [doc_a, doc_b, doc_b],
    ) is None

    assert match_citation_metadata(
        citation.model_copy(update={"source_filename": "other.md"}),
        [doc_a, doc_b],
    ) is None



def test_matches_to_classify_citation_declaration() -> None:
    doc_a = RagDocumentMetadataRecord(
        document_id="doc-A",
        source_filename="DOC-011.md",
        stored_filename="doc-A.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="1.0",
        status="active",
        effective_date=date(2022, 8, 1),
        metadata_source="frontmatter",
    )
    doc_b = RagDocumentMetadataRecord(
        document_id="doc-B",
        source_filename="DOC-011.md",
        stored_filename="doc-B.md",
        content_hash="b" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="2.0",
        status="disabled",
        effective_date=date(2023, 8, 1),
        metadata_source="frontmatter",
    )
    citation = Citation(
        evidence_rank=1,
        document_id="doc-B",
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )

    declaration_1 = classify_citation_declaration(citation=citation, records=[doc_a, doc_b], as_of=date(2024, 1, 1))
    assert declaration_1 == "declared_disabled"

    citation_a = citation.model_copy(update={"document_id": "doc-A"})

    assert classify_citation_declaration(
        citation_a, [doc_a, doc_b], date(2024, 1, 1)
    ) == "declared_active"

    assert classify_citation_declaration(
        citation_a, [doc_a, doc_b], date(2021, 1, 1)
    ) == "declared_future"

    assert classify_citation_declaration(
        citation.model_copy(update={"document_id": None}),
        [doc_a, doc_b],
        date(2024, 1, 1),
    ) == "unverifiable"


def test_classifies_source_snapshot_governance_states() -> None:
    base = RagDocumentMetadataRecord(
        document_id="SYSU-002",
        source_filename="SYSU-002.md",
        stored_filename="SYSU-002.md",
        content_hash="c" * 64,
        size_bytes=100,
        version="travel-policy-corpus",
        status="historical",
        metadata_source="corpus_manifest",
        source_title="中山大学差旅费管理办法（2022）",
        source_url="https://example.edu/SYSU-002",
        snapshot_at_utc="2026-10-15T10:58:15+00:00",
    )
    citation = Citation(
        evidence_rank=1,
        document_id="SYSU-002",
        source_filename="SYSU-002.md",
        page_number=None,
        chunk_id="SYSU-002-B001",
        snippet="历史制度内容",
    )

    assert classify_citation_declaration(
        citation,
        [base],
        date(2026, 10, 23),
    ) == "declared_historical"

    unknown = base.model_copy(
        update={
            "document_id": "SYSU-006",
            "source_filename": "SYSU-006.md",
            "stored_filename": "SYSU-006.md",
            "status": "validity_unknown",
            "source_url": "https://example.edu/SYSU-006",
        }
    )
    assert classify_citation_declaration(
        citation.model_copy(
            update={
                "document_id": "SYSU-006",
                "source_filename": "SYSU-006.md",
            }
        ),
        [unknown],
        date(2026, 10, 23),
    ) == "declared_validity_unknown"
