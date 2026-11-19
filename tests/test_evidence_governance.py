from datetime import date

from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult
from app.services.evidence_governance import govern_rag_evidence


TODAY = date(2026, 9, 28)


def _citation(document_id: str, amount: int, rank: int) -> Citation:
    return Citation(
        evidence_rank=rank,
        document_id=document_id,
        source_filename=f"{document_id}.md",
        page_number=None,
        chunk_id=f"chunk-{document_id}",
        snippet=f"晚餐上限为{amount}元。",
    )


def _metadata(
    document_id: str,
    status: str,
    *,
    metadata_source: str = "frontmatter",
) -> RagDocumentMetadataRecord:
    has_frontmatter = metadata_source == "frontmatter"
    return RagDocumentMetadataRecord(
        document_id=document_id,
        source_filename=f"{document_id}.md",
        stored_filename=f"{document_id}.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011" if has_frontmatter else None,
        version="1.0" if has_frontmatter else None,
        status=status if has_frontmatter else None,
        effective_date=date(2023, 8, 1) if has_frontmatter else None,
        metadata_source=metadata_source,
    )


def _conflict(old: Citation, current: Citation) -> RagToolResult:
    return RagToolResult(
        status="conflict",
        answer=None,
        citations=[old, current],
        detail="两个来源给出的金额不同。",
    )


def test_disabled_source_is_excluded_and_active_support_wins() -> None:
    old = _citation("doc-old", 40, 1)
    current = _citation("doc-current", 30, 2)

    governed = govern_rag_evidence(
        result=_conflict(old, current),
        metadata_records=[
            _metadata("doc-old", "disabled"),
            _metadata("doc-current", "active"),
        ],
        semantically_supported_citations=[current],
        as_of=TODAY,
    )

    assert governed.business_finding == "answered"
    assert [item.document_id for item in governed.raw_citations] == [
        "doc-old",
        "doc-current",
    ]
    assert [item.document_id for item in governed.supporting_citations] == [
        "doc-current"
    ]
    assert governed.supporting_citations[0].evidence_rank == 1
    assert [item.document_id for item in governed.excluded_citations] == [
        "doc-old"
    ]
    assert governed.declarations == [
        "declared_disabled",
        "declared_active",
    ]


def test_unverifiable_source_prevents_automatic_conflict_resolution() -> None:
    unknown = _citation("doc-unknown", 40, 1)
    current = _citation("doc-current", 30, 2)

    governed = govern_rag_evidence(
        result=_conflict(unknown, current),
        metadata_records=[
            _metadata(
                "doc-unknown",
                "disabled",
                metadata_source="unavailable",
            ),
            _metadata("doc-current", "active"),
        ],
        semantically_supported_citations=[current],
        as_of=TODAY,
    )

    assert governed.business_finding == "conflict_needs_review"
    assert governed.declarations == [
        "unverifiable",
        "declared_active",
    ]
    assert governed.excluded_citations == []


def test_metadata_match_alone_does_not_prove_semantic_support() -> None:
    old = _citation("doc-old", 40, 1)
    current = _citation("doc-current", 30, 2)

    governed = govern_rag_evidence(
        result=_conflict(old, current),
        metadata_records=[
            _metadata("doc-old", "disabled"),
            _metadata("doc-current", "active"),
        ],
        semantically_supported_citations=[],
        as_of=TODAY,
    )

    assert governed.business_finding == "insufficient_evidence"
    assert governed.supporting_citations == []


def test_two_active_conflicting_sources_still_need_review() -> None:
    source_a = _citation("doc-a", 40, 1)
    source_b = _citation("doc-b", 30, 2)

    governed = govern_rag_evidence(
        result=_conflict(source_a, source_b),
        metadata_records=[
            _metadata("doc-a", "active"),
            _metadata("doc-b", "active"),
        ],
        semantically_supported_citations=[source_a, source_b],
        as_of=TODAY,
    )

    assert governed.business_finding == "conflict_needs_review"
    assert len(governed.supporting_citations) == 2
    assert governed.excluded_citations == []


def test_validity_unknown_snapshot_cannot_become_executable_evidence() -> None:
    citation = _citation("SYSU-006", 500, 1)
    metadata = RagDocumentMetadataRecord(
        document_id="SYSU-006",
        source_filename="SYSU-006.md",
        stored_filename="SYSU-006.md",
        content_hash="b" * 64,
        size_bytes=100,
        version="travel-policy-corpus",
        status="validity_unknown",
        metadata_source="corpus_manifest",
        source_title="住宿费标准表",
        source_url="https://example.edu/SYSU-006",
        snapshot_at_utc="2026-10-15T10:58:15+00:00",
    )
    result = RagToolResult(
        status="answered",
        answer="公开快照中记录了住宿标准。",
        citations=[citation],
        detail=None,
    )

    governed = govern_rag_evidence(
        result=result,
        metadata_records=[metadata],
        semantically_supported_citations=[citation],
        as_of=TODAY,
    )

    assert governed.business_finding == "insufficient_evidence"
    assert governed.supporting_citations == []
    assert governed.declarations == ["declared_validity_unknown"]
