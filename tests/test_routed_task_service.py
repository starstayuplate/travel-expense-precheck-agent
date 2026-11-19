import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.task_api import AgentTaskRequest
from app.models.tool_action import ToolAction
from app.services.task_service import (
    LiveModeUnavailable,
    RoutedAgentTaskService,
    get_task_service,
)
from app.services.checkpoint_store import JsonCheckpointStore


def _request(mode: str) -> AgentTaskRequest:
    return AgentTaskRequest(
        session_id=f"{mode}-001",
        question="晚餐报销需要什么材料？",
        mode=mode,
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
            "question": "晚餐报销需要什么材料？",
        },
    )


def _answered_rag(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/documents/metadata":
        return httpx.Response(
            200,
            json=[
                {
                    "document_id": "doc-live",
                    "source_filename": "DOC-LIVE.md",
                    "stored_filename": "live.md",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                    "policy_id": "DOC-001",
                    "version": "1.0",
                    "status": "active",
                    "effective_date": "2025-01-01",
                    "metadata_source": "frontmatter",
                }
            ],
        )

    assert request.url.path == "/chat"
    return httpx.Response(
        200,
        json={
            "status": "answered",
            "answer": "需要审批记录和发票。",
            "citations": [
                {
                    "evidence_rank": 1,
                    "document_id": "doc-live",
                    "source_filename": "DOC-LIVE.md",
                    "page_number": None,
                    "chunk_id": "chunk-live",
                    "snippet": "需要审批记录和发票。",
                }
            ],
            "detail": None,
        },
    )


def test_demo_does_not_read_invalid_live_configuration() -> None:
    response = asyncio.run(
        RoutedAgentTaskService(
            environment={
                "AGENT_RAG_BASE_URL": "not-a-url"
            }
        ).run_task(_request("demo"))
    )

    assert response.mode == "demo"
    assert response.business_finding == "answered"
    assert "Mock" in response.warnings[0]


def test_live_without_url_fails_instead_of_using_demo() -> None:
    with pytest.raises(
        LiveModeUnavailable,
        match="真实RAG地址尚未配置",
    ):
        asyncio.run(
            RoutedAgentTaskService(
                environment={}
            ).run_task(_request("live"))
        )


def test_new_live_session_ambiguous_question_waits_before_config() -> None:
    response = asyncio.run(
        RoutedAgentTaskService(environment={}).run_task(
            AgentTaskRequest(
                session_id="new-live-session",
                question="那需要向谁申请？",
                mode="live",
            )
        )
    )

    assert response.business_finding == "unresolved"
    assert response.stop_reason == "awaiting_user_input"
    assert response.clarification_question is not None
    assert response.decision_rounds == 0
    assert response.tool_attempts == 0


def test_completed_turn_allows_same_session_follow_up() -> None:
    service = RoutedAgentTaskService(environment={})
    first = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id="conversation-1",
                question="晚餐报销需要什么材料？",
                mode="demo",
            )
        )
    )
    follow_up = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id="conversation-1",
                question="那需要向谁申请？",
                mode="demo",
            )
        )
    )

    assert first.stop_reason == "completed"
    assert follow_up.stop_reason == "completed"
    assert follow_up.clarification_question is None
    assert follow_up.decision_rounds == 2
    assert follow_up.tool_attempts == 2


def test_ambiguous_follow_up_with_different_session_still_waits() -> None:
    service = RoutedAgentTaskService(environment={})
    asyncio.run(service.run_task(_request("demo")))

    response = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id="different-session",
                question="那需要向谁申请？",
                mode="demo",
            )
        )
    )

    assert response.stop_reason == "awaiting_user_input"
    assert response.decision_rounds == 0
    assert response.tool_attempts == 0


def test_missing_travel_fields_pause_twice_then_use_complete_task(
    tmp_path: Path,
) -> None:
    posted_questions: list[str] = []

    def decide(context: object) -> ToolAction:
        if not getattr(context, "metadata_ready"):
            return ToolAction(
                tool_name="list_document_metadata",
                arguments={},
            )
        return ToolAction(
            tool_name="rag_ask",
            arguments={
                "session_id": "travel-clarification",
                "question": getattr(context, "trusted_task"),
            },
        )

    def rag_api(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents/metadata":
            return _answered_rag(request)
        payload = json.loads(request.content)
        posted_questions.append(payload["question"])
        return _answered_rag(request)

    service = RoutedAgentTaskService(
        environment={
            "AGENT_RAG_BASE_URL": "http://rag.test",
        },
        live_transport=httpx.MockTransport(rag_api),
        live_decide=decide,
        checkpoint_store=JsonCheckpointStore(tmp_path),
    )
    session_id = "travel-clarification"

    first = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id=session_id,
                question="四级以上专业技术岗位人员出差，住宿费标准是多少？",
                mode="live",
            )
        )
    )
    second = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id=session_id,
                question="去武汉。",
                mode="live",
            )
        )
    )
    third = asyncio.run(
        service.run_task(
            AgentTaskRequest(
                session_id=session_id,
                question="使用其他经费。",
                mode="live",
            )
        )
    )

    assert first.stop_reason == "awaiting_user_input"
    assert first.clarification_question == (
        "为保证检索条件完整，请补充：城市、经费类别。"
    )
    assert second.stop_reason == "awaiting_user_input"
    assert second.clarification_question == (
        "为保证检索条件完整，请补充：经费类别。"
    )
    assert third.business_finding == "answered"
    assert len(posted_questions) == 1
    assert "四级以上专业技术岗位人员" in posted_questions[0]
    assert "去武汉" in posted_questions[0]
    assert "使用其他经费" in posted_questions[0]


def test_live_with_invalid_configuration_fails_closed() -> None:
    with pytest.raises(
        LiveModeUnavailable,
        match="真实RAG配置非法",
    ):
        asyncio.run(
            RoutedAgentTaskService(
                environment={
                    "AGENT_RAG_BASE_URL": "not-a-url"
                }
            ).run_task(_request("live"))
        )


def test_live_with_rag_but_without_model_configuration_fails_closed() -> None:
    with pytest.raises(
        LiveModeUnavailable,
        match="模型决策配置缺失",
    ):
        asyncio.run(
            RoutedAgentTaskService(
                environment={
                    "AGENT_RAG_BASE_URL": "http://rag.test"
                }
            ).run_task(_request("live"))
        )


def test_configured_live_uses_real_rag_client_path() -> None:
    response = asyncio.run(
        RoutedAgentTaskService(
            environment={
                "AGENT_RAG_BASE_URL": "http://rag.test",
                "AGENT_RAG_TIMEOUT_SECONDS": "12.5",
            },
            live_transport=httpx.MockTransport(
                _answered_rag
            ),
            live_decide=_direct_rag_decision,
        ).run_task(_request("live"))
    )

    assert response.mode == "live"
    assert response.business_finding == "answered"
    assert all(
        "Mock" not in warning
        for warning in response.warnings
    )


def test_api_live_request_uses_routed_live_service() -> None:
    service = RoutedAgentTaskService(
        environment={
            "AGENT_RAG_BASE_URL": "http://rag.test"
        },
        live_transport=httpx.MockTransport(_answered_rag),
        live_decide=_direct_rag_decision,
    )
    app.dependency_overrides[get_task_service] = lambda: service
    try:
        response = TestClient(app).post(
            "/api/tasks",
            json={
                "session_id": "live-001",
                "question": "晚餐报销需要什么材料？",
                "mode": "live",
            },
        )
    finally:
        del app.dependency_overrides[get_task_service]

    assert response.status_code == 200
    assert response.json()["mode"] == "live"
    assert response.json()["business_finding"] == "answered"
    assert all(
        "Mock" not in warning
        for warning in response.json()["warnings"]
    )


def test_api_live_dependency_failure_is_http_503() -> None:
    service = RoutedAgentTaskService(
        environment={
            "AGENT_RAG_BASE_URL": "http://rag.test"
        },
        live_transport=httpx.MockTransport(
            lambda request: httpx.Response(503)
        ),
        live_decide=_direct_rag_decision,
    )
    app.dependency_overrides[get_task_service] = lambda: service
    try:
        response = TestClient(app).post(
            "/api/tasks",
            json={
                "session_id": "live-dependency-down",
                "question": "年假有多少天？",
                "mode": "live",
            },
        )
    finally:
        del app.dependency_overrides[get_task_service]

    assert response.status_code == 503
    assert response.json() == {
        "detail": "真实RAG服务暂时不可用",
    }


def test_configured_live_builds_real_model_decision_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_calls: list[dict[str, object]] = []

    class FakeResponses:
        async def create(self, **kwargs: object) -> object:
            model_calls.append(kwargs)
            if len(model_calls) == 1:
                call = SimpleNamespace(
                    type="function_call",
                    name="list_document_metadata",
                    arguments="{}",
                )
            else:
                call = SimpleNamespace(
                    type="function_call",
                    name="rag_ask",
                    arguments=json.dumps(
                        {"question": "晚餐报销需要什么材料？"}
                    ),
                )
            return SimpleNamespace(output=[call])

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["api_key"] == "test-secret"
            assert kwargs["base_url"] == "https://api.deepseek.com/"
            assert kwargs["max_retries"] == 0
            self.responses = FakeResponses()

        async def __aenter__(self) -> "FakeAsyncOpenAI":
            return self

        async def __aexit__(
            self,
            exc_type: object,
            exc: object,
            traceback: object,
        ) -> None:
            return None

    monkeypatch.setattr(
        openai,
        "AsyncOpenAI",
        FakeAsyncOpenAI,
    )

    def rag_api(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents/metadata":
            return httpx.Response(
                200,
                json=[
                    {
                        "document_id": "doc-live",
                        "source_filename": "DOC-LIVE.md",
                        "stored_filename": "live.md",
                        "content_hash": "a" * 64,
                        "size_bytes": 100,
                        "policy_id": "DOC-001",
                        "version": "1.0",
                        "status": "active",
                        "effective_date": "2025-01-01",
                        "metadata_source": "frontmatter",
                    }
                ],
            )

        payload = json.loads(request.content)
        assert payload["allowed_document_ids"] == [
            "doc-live"
        ]
        return httpx.Response(
            200,
            json={
                "status": "answered",
                "answer": "需要审批记录和发票。",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "document_id": "doc-live",
                        "source_filename": "DOC-LIVE.md",
                        "page_number": None,
                        "chunk_id": "chunk-live",
                        "snippet": "需要审批记录和发票。",
                    }
                ],
                "detail": None,
            },
        )

    response = asyncio.run(
        RoutedAgentTaskService(
            environment={
                "AGENT_RAG_BASE_URL": "http://rag.test",
                "OPENAI_API_KEY": "test-secret",
                "AGENT_DECISION_BASE_URL": "https://api.deepseek.com",
                "AGENT_DECISION_MODEL": "test-model",
            },
            live_transport=httpx.MockTransport(rag_api),
        ).run_task(_request("live"))
    )

    assert response.business_finding == "answered"
    assert response.decision_rounds == 2
    assert response.tool_attempts == 2
    assert len(model_calls) == 2
