import pytest
from pydantic import ValidationError

from app.models.rag_tool import Citation, RagToolResult


def test_accept_conflict_with_two_citation_detail() -> None:
    result = RagToolResult(
        status="conflict",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-011.md",
                "page_number": None,
                "chunk_id": "chunk-011-0",
                "snippet": "晚餐上限为40元",
            },
            {
                "evidence_rank": 2,
                "source_filename": "DOC-012.md",
                "page_number": None,
                "chunk_id": "chunk-012-0",
                "snippet": "晚餐上限为30元",
            }
        ],
        detail="资料存在冲突，分别是30元和40元",
    )
    assert len(result.citations) == 2
    assert result.detail is not None


def test_reject_conflict_with_one_citation() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="conflict",
            answer=None,
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-011.md",
                    "page_number": None,
                    "chunk_id": "chunk-011-0",
                    "snippet": "晚餐上限为40元",
                }
            ],
            detail="资料存在冲突，分别是30元和40元",
        )


def test_reject_confict_with_answer() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="conflict",
            answer="晚餐上限为40元",
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-011.md",
                    "page_number": None,
                    "chunk_id": "chunk-011-0",
                    "snippet": "晚餐上限为40元",
                },
                {
                    "evidence_rank": 2,
                    "source_filename": "DOC-012.md",
                    "page_number": None,
                    "chunk_id": "chunk-012-0",
                    "snippet": "晚餐上限为30元",
                }
            ],
            detail="资料存在冲突，分别是30元和40元",
        )


def test_reject_conflict_with_no_detail() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="conflict",
            answer=None,
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-011.md",
                    "page_number": None,
                    "chunk_id": "chunk-011-0",
                    "snippet": "晚餐上限为40元",
                },
                {
                    "evidence_rank": 2,
                    "source_filename": "DOC-012.md",
                    "page_number": None,
                    "chunk_id": "chunk-012-0",
                    "snippet": "晚餐上限为30元",
                }
            ],
            detail=None,
        )


def test_accepts_refused_without_citation() -> None:
    result = RagToolResult(
        status="refused",
        answer=None,
        citations=[],
        detail="资料未规定病假工资",
    )
    assert result.status == "refused"


def test_accept_refuse_with_one_citation() -> None:
    result = RagToolResult(
        status="refused",
        answer=None,
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-002.md",
                "page_number": None,
                "chunk_id": "chunk-002-0",
                "snippet": "员工每年享有5天年假。",
            }
        ],
        detail="资料未规定病假工资",
    )
    assert len(result.citations) == 1


def test_reject_refuse_with_answer() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="refused",
            answer="资料未提到病假相关内容",
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-002.md",
                    "page_number": None,
                    "chunk_id": "chunk-002-0",
                    "snippet": "员工每年享有5天年假。",
                }
            ],
            detail="资料未规定病假工资",
        )


def test_rejects_refused_with_blank_detail() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="refused",
            answer=None,
            citations=[],
            detail=None,
        )

def test_rejects_answered_with_blank_answer() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="answered",
            answer=None,
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-002.md",
                    "page_number": None,
                    "chunk_id": "chunk-002-0",
                    "snippet": "员工每年享有5天年假。",
                }
            ],
            detail=None,
        )


def test_reject_answer_but_no_citation() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
            status="answered",
            answer="年假为5天",
            citations=[],
            detail=None,
        )


def test_reject_answer_citation_but_detail() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(
        status="answered",
        answer="年假为5天",
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-002.md",
                "page_number": None,
                "chunk_id": "chunk-002-0",
                "snippet": "员工每年享有5天年假。",
            }
        ],
        detail="根据入职时间判断年假额度。"
    )


def test_rejects_unsupported_status() -> None:
    with pytest.raises(ValidationError):
        RagToolResult(status="success")


def test_accepts_markdown_citation_without_page() -> None:
    citation = Citation(
        evidence_rank=1,
        source_filename="DOC-001",
        page_number=None,
        chunk_id="chunk_001",
        snippet="年假有5天。",
    )
    assert citation.page_number is None


def test_zero_evidence_rank_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Citation(
            evidence_rank=0,
            source_filename="DOC-001",
            page_number=None,
            chunk_id="chunk_001",
            snippet="年假有5天。",
        )


def test_empty_snippet_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Citation(
            evidence_rank=1,
            source_filename="DOC-001",
            page_number=None,
            chunk_id="chunk_001",
            snippet="",
        )


def test_citation_for_ragresult() -> None:
    result = RagToolResult(
        status="answered",
        answer="年假为5天",
        citations=[
            {
                "evidence_rank": 1,
                "source_filename": "DOC-002.md",
                "page_number": None,
                "chunk_id": "chunk-002-0",
                "snippet": "员工每年享有5天年假。",
            }
        ],
    )
    assert isinstance(result.citations[0], Citation)


def test_rejects_extra_rag_result_fields() -> None:
    with pytest.raises(ValidationError):
        RagToolResult.model_validate(
            {
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "资料不足",
                "next_action": "delete_document",
            }
        )