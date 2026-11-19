from app.services.citation_merge import citation_identity, merge_citations
from app.models.rag_tool import Citation

def test_same_citation_identify() -> None:
    citation1 = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )
    citation2 = Citation(
        evidence_rank=3,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )

    identify1 = citation_identity(citation1)
    identify2 = citation_identity(citation2)
    assert identify1 == identify2


def test_different_citation_identify() -> None:
    citation1 = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为30元",
    )
    citation2 = Citation(
        evidence_rank=3,
        source_filename="DOC-012.md",
        page_number=None,
        chunk_id="chunk-012-0",
        snippet="晚餐上限为40元",
    )

    identify1 = citation_identity(citation1)
    identify2 = citation_identity(citation2)
    assert identify1 != identify2


def test_merge_citations_deduplicates_and_renumbers() -> None:
    citation1 = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )
    citation2 = Citation(
        evidence_rank=3,
        source_filename="DOC-012.md",
        page_number=None,
        chunk_id="chunk-012-0",
        snippet="晚餐上限为30元",
    )
    citation3 = Citation(
        evidence_rank=1,
        source_filename="DOC-012.md",
        page_number=None,
        chunk_id="chunk-012-0",
        snippet="晚餐上限为30元",
    )
    citation4 = Citation(
        evidence_rank=1,
        source_filename="DOC-013.md",
        page_number=None,
        chunk_id="chunk-013-0",
        snippet="调休规定",
    )
    group1 = [citation1, citation2]
    group2 = [citation3, citation4]
    groups = [group1, group2]
    merged = merge_citations(groups)
    assert len(merged) == 3
    assert [item.source_filename for item in merged] == [
        "DOC-011.md",
        "DOC-012.md",
        "DOC-013.md",
    ]
    assert [item.evidence_rank for item in merged] == [1, 2, 3]


def test_merge_citations_does_not_modify_original_ranks() -> None:
    citation1 = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
    )
    citation2 = Citation(
        evidence_rank=3,
        source_filename="DOC-012.md",
        page_number=None,
        chunk_id="chunk-012-0",
        snippet="晚餐上限为30元",
    )
    citation3 = Citation(
        evidence_rank=1,
        source_filename="DOC-013.md",
        page_number=None,
        chunk_id="chunk-013-0",
        snippet="调休规定",
    )
    citation4 = Citation(
        evidence_rank=2,
        source_filename="DOC-014.md",
        page_number=None,
        chunk_id="chunk-014-0",
        snippet="年假有5天",
    )
    group1 = [citation1, citation2]
    group2 = [citation3, citation4]
    groups = [group1, group2]
    merged = merge_citations(groups)
    assert len(merged) == 4
    assert [item.source_filename for item in merged] == [
        "DOC-011.md",
        "DOC-012.md",
        "DOC-013.md",
        "DOC-014.md",
    ]
    assert [item.evidence_rank for item in merged] == [1, 2, 3, 4]


def test_merge_citations_returns_empty_for_empty_groups() -> None:
    assert merge_citations([]) == []


def test_citation_add_document_id() -> None:
    first = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
        document_id="doc-A",
    )
    second = Citation(
        evidence_rank=1,
        source_filename="DOC-011.md",
        page_number=None,
        chunk_id="chunk-011-0",
        snippet="晚餐上限为40元",
        document_id="doc-B",
    )
    assert citation_identity(first) != citation_identity(second)
    merged = merge_citations([[first], [second]])
    assert len(merged) == 2
    assert [c.evidence_rank for c in merged] == [1, 2]
