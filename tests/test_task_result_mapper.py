import pytest

from app.models.rag_tool import Citation, RagToolResult
from app.models.task_api import AgentTaskRequest
from app.models.tool_execution import RagAskExecution
from app.services.task_result_mapper import (
    build_agent_task_response,
)


def _request() -> AgentTaskRequest:
    return AgentTaskRequest(
        session_id="live-001",
        question="当前晚餐上限是多少？",
        mode="live",
    )


def _citation(rank: int, amount: int) -> Citation:
    return Citation(
        evidence_rank=rank,
        document_id=f"doc-{rank}",
        source_filename=f"DOC-{rank:03d}.md",
        page_number=None,
        chunk_id=f"chunk-{rank}",
        snippet=f"晚餐上限为{amount}元。",
    )


def test_answered_result_preserves_answer_and_citations() -> None:
    citation = _citation(1, 30)
    response = build_agent_task_response(
        request=_request(),
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="answered",
                answer="当前晚餐上限为30元。",
                citations=[citation],
                detail=None,
            ),
            error=None,
        ),
    )

    assert response.business_finding == "answered"
    assert response.stop_reason == "completed"
    assert response.answer == "当前晚餐上限为30元。"
    assert response.citations == [citation]
    assert response.warnings == []


def test_refused_result_becomes_insufficient_evidence() -> None:
    response = build_agent_task_response(
        request=_request(),
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="refused",
                answer=None,
                citations=[],
                detail="没有足够证据。",
            ),
            error=None,
        ),
        base_warnings=["Live结果"],
    )

    assert response.business_finding == "insufficient_evidence"
    assert response.stop_reason == "completed"
    assert response.answer is None
    assert response.citations == []
    assert response.warnings == ["Live结果", "没有足够证据。"]


def test_conflict_result_preserves_both_sides_for_review() -> None:
    citations = [_citation(1, 40), _citation(2, 30)]
    response = build_agent_task_response(
        request=_request(),
        execution=RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="conflict",
                answer=None,
                citations=citations,
                detail="两份当前制度存在冲突。",
            ),
            error=None,
        ),
    )

    assert response.business_finding == "conflict_needs_review"
    assert response.stop_reason == "completed"
    assert response.answer is None
    assert response.citations == citations
    assert response.warnings == ["两份当前制度存在冲突。"]


@pytest.mark.parametrize(
    "error",
    [
        "timeout",
        "service_unavailable",
        "connection_error",
        "response_contract_error",
    ],
)
def test_tool_error_is_not_packaged_as_business_success(
    error: str,
) -> None:
    response = build_agent_task_response(
        request=_request(),
        execution=RagAskExecution(
            attempts=2,
            result=None,
            error=error,
        ),
    )

    assert response.business_finding == "unknown"
    assert response.stop_reason == "tool_failed"
    assert response.answer is None
    assert response.citations == []
    assert response.tool_attempts == 2
    assert response.warnings == [f"RAG工具错误：{error}"]
