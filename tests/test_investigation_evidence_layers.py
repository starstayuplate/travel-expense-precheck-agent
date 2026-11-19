from datetime import date

from app.models.investigation import AskObservation
from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult
from app.models.tool_execution import RagAskExecution
from app.services.investigation_evidence import build_evidence_layers
from app.services.investigation_summary import evaluate_observations


def _citation(
    *,
    document_id: str = "doc-011",
    source_filename: str = "DOC-011.md",
    evidence_rank: int = 7,
) -> Citation:
    return Citation(
        evidence_rank=evidence_rank,
        document_id=document_id,
        source_filename=source_filename,
        page_number=None,
        chunk_id="chunk-011",
        snippet="需要审批记录和发票。",
    )


def _observation(citation: Citation) -> AskObservation:
    return AskObservation(
        subquestion="晚餐材料",
        question="晚餐报销需要什么材料？",
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="需要审批记录和发票。",
                citations=[citation],
                detail=None,
            ),
            error=None,
        ),
    )


def _metadata() -> RagDocumentMetadataRecord:
    return RagDocumentMetadataRecord(
        document_id="doc-011",
        source_filename="DOC-011.md",
        stored_filename="doc-011.md",
        content_hash="a" * 64,
        size_bytes=100,
        policy_id="DOC-011",
        version="1.0",
        status="active",
        effective_date=date(2022, 8, 1),
        metadata_source="frontmatter",
    )


def test_metadata_failure_keeps_raw_but_promotes_nothing() -> None:
    citation = _citation()

    layers = build_evidence_layers(
        observations=[_observation(citation)],
        metadata_records=None,
        semantically_supported_citations=[citation],
    )

    assert len(layers.raw_citations) == 1
    assert layers.raw_citations[0].evidence_rank == 1
    assert layers.verified_citations == []
    assert layers.supporting_citations == []


def test_matching_metadata_verifies_but_does_not_prove_support() -> None:
    citation = _citation()

    layers = build_evidence_layers(
        observations=[_observation(citation)],
        metadata_records=[_metadata()],
    )

    assert len(layers.raw_citations) == 1
    assert len(layers.verified_citations) == 1
    assert layers.verified_citations[0].evidence_rank == 1
    assert layers.supporting_citations == []


def test_only_verified_and_explicitly_supported_citation_is_promoted() -> None:
    citation = _citation()

    layers = build_evidence_layers(
        observations=[_observation(citation)],
        metadata_records=[_metadata()],
        semantically_supported_citations=[citation],
    )

    assert len(layers.supporting_citations) == 1
    assert layers.supporting_citations[0].evidence_rank == 1


def test_mismatched_metadata_cannot_be_promoted_to_supporting() -> None:
    citation = _citation(source_filename="DOC-999.md")

    layers = build_evidence_layers(
        observations=[_observation(citation)],
        metadata_records=[_metadata()],
        semantically_supported_citations=[citation],
    )

    assert len(layers.raw_citations) == 1
    assert layers.verified_citations == []
    assert layers.supporting_citations == []


def test_summary_exposes_fail_closed_evidence_layers() -> None:
    citation = _citation()

    summary = evaluate_observations(
        observations=[_observation(citation)],
        pending=["晚餐材料"],
        max_attempts=5,
        terminal_tool_error=True,
        decision_rounds=2,
        max_decision_rounds=8,
        metadata_records=None,
        semantically_supported_citations=[citation],
    )

    assert summary["stop_reason"] == "tool_failed"
    assert len(summary["raw_citations"]) == 1
    assert summary["verified_citations"] == []
    assert summary["supporting_citations"] == []
