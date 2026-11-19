"""Observation 业务分类与路由测试。"""

import pytest

from app.models.rag_tool import Citation, RagToolResult
from app.models.tool_action import ToolAction
from app.models.tool_observation import ToolObservation
from app.services.agent_loop_controller import classify_observation


def _rag_action() -> ToolAction:
    return ToolAction(
        tool_name="rag_ask",
        arguments={
            "session_id": "session-40",
            "question": "晚餐报销需要什么材料？",
        },
    )


def _citation(rank: int) -> Citation:
    return Citation(
        evidence_rank=rank,
        document_id=f"doc-{rank}",
        source_filename=f"制度{rank}.md",
        page_number=None,
        chunk_id=f"chunk-{rank}",
        snippet=f"证据{rank}",
    )


def test_classifies_answered_result_as_completed() -> None:
    citation = _citation(1)
    observation = ToolObservation(
        action=_rag_action(),
        attempts=1,
        result=RagToolResult(
            status="answered",
            answer="需要审批记录和发票。",
            citations=[citation],
            detail=None,
        ),
        error=None,
    )

    result = classify_observation(observation)

    assert result.business_finding == "answered"
    assert result.stop_reason == "completed"
    assert result.citations == (citation,)


def test_classifies_refused_result_as_completed_insufficient_evidence() -> None:
    observation = ToolObservation(
        action=_rag_action(),
        attempts=1,
        result=RagToolResult(
            status="refused",
            answer=None,
            citations=[],
            detail="没有足够证据。",
        ),
        error=None,
    )

    result = classify_observation(observation)

    assert result.business_finding == "insufficient_evidence"
    assert result.stop_reason == "completed"
    assert result.citations == ()

def test_classifies_conflict_result_as_completed_review() -> None:
    citations = (_citation(1), _citation(2))
    observation = ToolObservation(
        action=_rag_action(),
        attempts=1,
        result=RagToolResult(
            status="conflict",
            answer=None,
            citations=list(citations),
            detail="两份制度额度不同。",
        ),
        error=None,
    )

    result = classify_observation(observation)

    assert result.business_finding == "conflict_needs_review"
    assert result.stop_reason == "completed"
    assert result.citations == citations


def test_classifies_permission_denied_as_terminal_without_attempt() -> None:
    observation = ToolObservation(
        action=ToolAction(
            tool_name="delete_document",
            arguments={"document_id": "doc-1"},
        ),
        attempts=0,
        result=None,
        error="permission_denied",
    )

    result = classify_observation(observation)

    assert result.business_finding == "unknown"
    assert result.stop_reason == "permission_denied"


def test_invalid_arguments_allows_another_decision() -> None:
    observation = ToolObservation(
        action=ToolAction(
            tool_name="rag_ask",
            arguments={"session_id": "session-40"},
        ),
        attempts=0,
        result=None,
        error="invalid_arguments",
    )

    result = classify_observation(observation)

    assert result.business_finding is None
    assert result.stop_reason is None
    assert result.citations == ()


def test_classifies_timeout_with_specific_stop_reason() -> None:
    observation = ToolObservation(
        action=_rag_action(),
        attempts=1,
        result=None,
        error="timeout",
    )

    result = classify_observation(observation)

    assert result.business_finding == "unknown"
    assert result.stop_reason == "timeout"


@pytest.mark.parametrize(
    "error",
    [
        "rate_limited",
        "service_unavailable",
        "connection_error",
        "response_contract_error",
    ],
)
def test_classifies_other_tool_errors_as_tool_failed(
    error: str,
) -> None:
    observation = ToolObservation(
        action=_rag_action(),
        attempts=1,
        result=None,
        error=error,
    )

    result = classify_observation(observation)

    assert result.business_finding == "unknown"
    assert result.stop_reason == "tool_failed"


def test_list_result_allows_next_decision() -> None:
    observation = ToolObservation(
        action=ToolAction(
            tool_name="list_documents",
            arguments={},
        ),
        attempts=1,
        result=[],
        error=None,
    )

    result = classify_observation(observation)

    assert result.business_finding is None
    assert result.stop_reason is None
    assert result.citations == ()
