import asyncio
import json

import httpx
import pytest

from app.models.live_config import LiveRagSettings
from app.models.task_api import AgentTaskRequest
from app.models.tool_action import ToolAction
from app.services.task_service import LiveAgentTaskService


def _settings() -> LiveRagSettings:
    return LiveRagSettings(
        base_url="http://rag.test",
        timeout_seconds=12.5,
    )


def _request() -> AgentTaskRequest:
    return AgentTaskRequest(
        session_id="live-001",
        question="当前晚餐上限是多少？",
        mode="live",
    )


def _direct_rag_decision(context: object) -> ToolAction:
    observations = getattr(
        context,
        "untrusted_observations",
    )
    if not observations:
        return ToolAction(
            tool_name="list_document_metadata",
            arguments={},
        )

    return ToolAction(
        tool_name="rag_ask",
        arguments={
            "session_id": "live-001",
            "question": "当前晚餐上限是多少？",
        },
    )


def _citation(rank: int, amount: int) -> dict[str, object]:
    return {
        "evidence_rank": rank,
        "document_id": f"doc-{rank}",
        "source_filename": f"DOC-{rank:03d}.md",
        "page_number": None,
        "chunk_id": f"chunk-{rank}",
        "snippet": f"晚餐上限为{amount}元。",
    }


def _metadata() -> list[dict[str, object]]:
    return [
        {
            "document_id": "doc-1",
            "source_filename": "DOC-001.md",
            "stored_filename": "active.md",
            "content_hash": "a" * 64,
            "size_bytes": 100,
            "policy_id": "DOC-001",
            "version": "1.0",
            "status": "active",
            "effective_date": "2025-01-01",
            "metadata_source": "frontmatter",
        }
    ]


@pytest.mark.parametrize(
    ("rag_payload", "expected_finding", "citation_count"),
    [
        (
            {
                "status": "answered",
                "answer": "当前晚餐上限为30元。",
                "citations": [_citation(1, 30)],
                "detail": None,
            },
            "answered",
            1,
        ),
        (
            {
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "没有足够证据。",
            },
            "insufficient_evidence",
            0,
        ),
        (
            {
                "status": "conflict",
                "answer": None,
                "citations": [
                    _citation(1, 40),
                    _citation(2, 30),
                ],
                "detail": "两份当前制度存在冲突。",
            },
            "conflict_needs_review",
            2,
        ),
    ],
)
def test_live_service_preserves_rag_business_status(
    rag_payload: dict[str, object],
    expected_finding: str,
    citation_count: int,
) -> None:
    observed_timeout: dict[str, float] = {}

    def live_rag(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents/metadata":
            return httpx.Response(200, json=_metadata())

        assert request.method == "POST"
        assert request.url.path == "/chat"
        assert json.loads(request.content) == {
            "session_id": "live-001",
            "question": "当前晚餐上限是多少？",
            "allowed_document_ids": ["doc-1"],
        }
        observed_timeout.update(request.extensions["timeout"])
        return httpx.Response(200, json=rag_payload)

    response = asyncio.run(
        LiveAgentTaskService(
            settings=_settings(),
            transport=httpx.MockTransport(live_rag),
            decide=_direct_rag_decision,
        ).run_task(_request())
    )

    assert response.mode == "live"
    assert response.business_finding == expected_finding
    assert response.stop_reason == "completed"
    assert len(response.citations) == citation_count
    assert all(
        "Mock" not in warning
        for warning in response.warnings
    )
    assert observed_timeout["connect"] == 12.5
    assert observed_timeout["read"] == 12.5


def test_live_service_maps_rag_503_to_tool_failure() -> None:
    response = asyncio.run(
        LiveAgentTaskService(
            settings=_settings(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503)
            ),
            decide=_direct_rag_decision,
        ).run_task(_request())
    )

    assert response.business_finding == "unknown"
    assert response.stop_reason == "tool_failed"
    assert response.answer is None
    assert response.citations == []
    assert response.tool_attempts == 1
    assert response.warnings == [
        "RAG工具错误：service_unavailable"
    ]


def test_live_service_runs_metadata_then_rag_through_loop() -> None:
    paths: list[str] = []

    def two_round_decision(context: object) -> ToolAction:
        observations = getattr(
            context,
            "untrusted_observations",
        )
        if not observations:
            return ToolAction(
                tool_name="list_document_metadata",
                arguments={},
            )
        return _direct_rag_decision(context)

    def live_rag(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/documents/metadata":
            return httpx.Response(
                200,
                json=[
                    *_metadata(),
                    {
                        "document_id": "doc-disabled",
                        "source_filename": "DOC-002.md",
                        "stored_filename": "disabled.md",
                        "content_hash": "b" * 64,
                        "size_bytes": 100,
                        "policy_id": "DOC-002",
                        "version": "1.0",
                        "status": "disabled",
                        "effective_date": "2025-01-01",
                        "metadata_source": "frontmatter",
                    },
                ],
            )

        payload = json.loads(request.content)
        assert payload["allowed_document_ids"] == [
            "doc-1"
        ]
        return httpx.Response(
            200,
            json={
                "status": "answered",
                "answer": "当前晚餐上限为30元。",
                "citations": [_citation(1, 30)],
                "detail": None,
            },
        )

    response = asyncio.run(
        LiveAgentTaskService(
            settings=_settings(),
            transport=httpx.MockTransport(live_rag),
            decide=two_round_decision,
        ).run_task(_request())
    )

    assert paths == ["/documents/metadata", "/chat"]
    assert response.decision_rounds == 2
    assert response.tool_attempts == 2
    assert response.stop_reason == "completed"
