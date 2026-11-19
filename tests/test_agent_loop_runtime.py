import asyncio
import json

import httpx

from app.clients.rag_client import RagClient
from app.models.stability import StabilityPolicy
from app.models.tool_action import ToolAction
from app.services.agent_loop_runtime import RagToolRunner


def test_rag_is_blocked_until_trusted_metadata_is_loaded() -> None:
    requests = 0

    def should_not_run(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        raise AssertionError("元数据之前不能访问RAG问答")

    async def scenario() -> object:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(should_not_run),
            base_url="http://rag.test",
        ) as http_client:
            runner = RagToolRunner(
                client=RagClient(http_client),
                policy=StabilityPolicy(),
                session_id="trusted-session",
            )
            return await runner(
                ToolAction(
                    tool_name="rag_ask",
                    arguments={
                        "session_id": "model-session",
                        "question": "核查制度",
                    },
                ),
                5,
            )

    execution = asyncio.run(scenario())

    assert requests == 0
    assert execution.attempts == 0
    assert execution.error == "invalid_arguments"


def test_runner_uses_trusted_session_and_active_documents() -> None:
    chat_payload: dict[str, object] = {}

    def rag_api(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/documents/metadata":
            return httpx.Response(
                200,
                json=[
                    {
                        "document_id": "active-doc",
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
                ],
            )

        chat_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "没有证据",
            },
        )

    async def scenario() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(rag_api),
            base_url="http://rag.test",
        ) as http_client:
            runner = RagToolRunner(
                client=RagClient(http_client),
                policy=StabilityPolicy(),
                session_id="trusted-session",
            )
            await runner(
                ToolAction(
                    tool_name="list_document_metadata",
                    arguments={},
                ),
                5,
            )
            await runner(
                ToolAction(
                    tool_name="rag_ask",
                    arguments={
                        "session_id": "model-session",
                        "question": "核查制度",
                    },
                ),
                4,
            )

    asyncio.run(scenario())

    assert chat_payload == {
        "session_id": "trusted-session",
        "question": "核查制度",
        "allowed_document_ids": ["active-doc"],
    }
