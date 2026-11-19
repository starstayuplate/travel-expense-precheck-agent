import httpx
import json
import asyncio
import pytest
from time import perf_counter
from pydantic import ValidationError

from app.models.tool_execution import RagAskExecution
from app.tools.rag_tools import run_rag_ask_tool, run_list_documents_tool, run_list_document_metadata_tool, run_rag_ask_with_retry
from app.clients.rag_client import RagClient
from app.models.rag_api import RagDocumentRecord
from app.models.stability import StabilityPolicy


def test_invalid_question_does_not_call_rag() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        raise AssertionError("非法参数不应发出HTTP请求")

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="   ",
            )

    execution = asyncio.run(exercise())

    assert execution.attempts == 0
    assert execution.result is None
    assert execution.error == "invalid_arguments"


def test_accepts_legal_question_and_returns_refused() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/chat"

        request_json = json.loads(request.content)
        assert request_json == {
            "session_id": "session-1",
            "question": "年假几天？",
        }

        return httpx.Response(
            status_code=200,
            json={
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "资料未规定病假工资。",
            },
        )
    async def exercise() -> RagAskExecution:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="  年假几天？  ",
            )
    execution = asyncio.run(exercise())

    assert execution.attempts == 1
    assert execution.error is None
    assert execution.result is not None
    assert execution.result.status == "refused"


def test_rag_tool_forwards_allowed_document_scope() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/chat"

        request_json = json.loads(request.content)
        assert request_json == {
            "session_id": "session-1",
            "question": "年假几天？",
            "allowed_document_ids": [
                "doc-active",
            ],
        }

        return httpx.Response(
            status_code=200,
            json={
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "资料未规定病假工资。",
            },
        )
    async def exercise() -> RagAskExecution:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="  年假几天？  ",
                allowed_document_ids={"doc-active"},
            )
    execution = asyncio.run(exercise())

    assert execution.attempts == 1
    assert execution.error is None
    assert execution.result is not None
    assert execution.result.status == "refused"


def test_http_503_return_service_unavailable() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=503,
            json={"detail": "聊天服务暂时不可用"},
        )
    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "service_unavailable"


def test_http_200_return_response_contract_error() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "status": "success",
                "answer": "年假为5天",
                "citations": [],
                "detail": None,
            },
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "response_contract_error"


def test_http_200_return_response_with_broken_text() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(status_code=200, text="{broken")

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "response_contract_error"
    assert execution.attempts == 1
    assert execution.result is None

def test_http_429_return_rate_limited() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=429,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "rate_limited"
    assert execution.attempts == 1
    assert execution.result is None


def test_http_504_return_timeout() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=504,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "timeout"
    assert execution.attempts == 1
    assert execution.result is None


def test_read_timeout_return_timeout() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ReadTimeout(
            "读取响应超时",
            request=request,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "timeout"


def test_connect_error_return_connection_error() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ConnectError(
            "无法连接RAG服务",
            request=request,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_tool(
                client=client,
                session_id="session-1",
                question="年假有几天",
            )
    execution = asyncio.run(exercise())
    assert execution.error == "connection_error"


def test_accept_http200_with_empty_documents() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json=[],
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_documents_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.result == []
    assert execution.error is None


def test_accept_http200_with_legal_record() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json=[
                {
                    "document_id": "DOC-001",
                    "source_filename": "DOC-001.md",
                    "stored_filename": "DOC-001.md",
                    "content_hash": "a"*64,
                    "size_bytes": 4,
                },
            ],
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_documents_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert len(execution.result) == 1
    assert execution.error is None


def test_reject_http200_with_no_documentid_record() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json=[
                {
                    "source_filename": "DOC-001.md",
                    "stored_filename": "DOC-001.md",
                    "content_hash": "a"*64,
                    "size_bytes": 4,
                },
            ],
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_documents_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.result is None
    assert execution.error == "response_contract_error"


def test_http503_return_service_unavaiable() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            status_code=503,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_documents_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.result is None
    assert execution.error == "service_unavailable"


def test_metadata_tool_returns_declared_fields() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents/metadata"
        return httpx.Response(
            status_code=200,
            json=[
                {
                    "document_id": "doc-storage",
                    "source_filename": "DOC-011.md",
                    "stored_filename": "doc-storage.md",
                    "content_hash": "a"*64,
                    "size_bytes": 4,
                    "policy_id": "DOC-011",
                    "version": "3.0",
                    "status": "active",
                    "effective_date": "2022-08-01",
                    "metadata_source": "frontmatter",
                },
            ],
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_document_metadata_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.error is None
    assert execution.result is not None
    assert execution.result[0].policy_id == "DOC-011"

    payload = execution.model_dump(mode="json")
    assert payload["result"][0]["policy_id"] == "DOC-011"


def test_metadata_tool_returns_http503_declared_fields() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents/metadata"
        return httpx.Response(
            status_code=503,
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_document_metadata_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.error == "service_unavailable"
    assert execution.result is None


def test_metadata_tool_returns_http200_declared_fields() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents/metadata"
        return httpx.Response(
            status_code=200,
            json=[
                {
                    "document_id": "doc-storage",
                    "source_filename": "DOC-011.md",
                    "stored_filename": "doc-storage.md",
                    "content_hash": "a"*64,
                    "size_bytes": 4,
                    "policy_id": "DOC-011",
                    "version": "3.0",
                    "status": "active",
                    "effective_date": "2022-08-01",
                    "metadata_source": "unavailable",
                },
            ]
        )

    async def exercise():
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_list_document_metadata_tool(
                client=client,
            )
    execution = asyncio.run(exercise())
    assert execution.attempts == 1
    assert execution.error == "response_contract_error"
    assert execution.result is None


def test_retry_once_after_timeout_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1

        request_json = json.loads(request.content)
        assert request_json["allowed_document_ids"] == [
            "doc-active"
        ]

        if calls == 1:
            raise httpx.ReadTimeout(
                "第一次读取超时",
                request=request,
            )

        return httpx.Response(
            status_code=200,
            json={
                "status": "refused",
                "answer": None,
                "citations": [],
                "detail": "资料没有给出答案。",
            },
        )

    async def exercise() -> RagAskExecution:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_with_retry(
                client=client,
                session_id="session-1",
                question="病假工资如何计算？",
                allowed_document_ids={"doc-active"},
                remaining_tool_attempts=2,
                policy=StabilityPolicy(
                    max_tool_attempts=2,
                    max_attempts_per_action=2,
                    rag_timeout_seconds=1.0,
                ),
            )

    execution = asyncio.run(exercise())

    assert calls == 2
    assert execution.attempts == 2
    assert execution.result is not None
    assert execution.result.status == "refused"
    assert execution.error is None


def test_retry_twice_after_timeout() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout(
            "读取超时",
            request=request,
        )


    async def exercise() -> RagAskExecution:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_with_retry(
                client=client,
                session_id="session-1",
                question="病假工资如何计算？",
                remaining_tool_attempts=2,
                policy=StabilityPolicy(
                    max_tool_attempts=2,
                    max_attempts_per_action=2,
                    rag_timeout_seconds=1.0,
                ),
            )

    execution = asyncio.run(exercise())

    assert calls == 2
    assert execution.attempts == 2
    assert execution.result is None
    assert execution.error == "timeout"


def test_retry_once_after_timeout_but_only_once_attempts() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout(
            "读取超时",
            request=request,
        )


    async def exercise() -> RagAskExecution:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)

            return await run_rag_ask_with_retry(
                client=client,
                session_id="session-1",
                question="病假工资如何计算？",
                remaining_tool_attempts=1,
                policy=StabilityPolicy(
                    max_tool_attempts=2,
                    max_attempts_per_action=2,
                    rag_timeout_seconds=1.0,
                ),
            )

    execution = asyncio.run(exercise())

    assert calls == 1
    assert execution.attempts == 1
    assert execution.result is None
    assert execution.error == "timeout"


def test_retry_wrapper_enforces_async_timeout() -> None:
    class SlowClient:
        def __init__(self) -> None:
            self.calls = 0

        async def ask(
            self,
            session_id: str,
            question: str,
            allowed_document_ids: set[str] | None = None,
        ):
            self.calls += 1
            await asyncio.sleep(0.20)
            raise AssertionError("等待上限生效后不应运行到这里")

    client = SlowClient()

    started_at = perf_counter()
    execution = asyncio.run(
        run_rag_ask_with_retry(
            client=client,
            session_id="session-1",
            question="年假有几天？",
            remaining_tool_attempts=2,
            policy=StabilityPolicy(
                max_tool_attempts=2,
                max_attempts_per_action=2,
                rag_timeout_seconds=0.05,
            ),
        )
    )
    elapsed_seconds = perf_counter() - started_at

    assert client.calls == 2
    assert execution.attempts == 2
    assert execution.result is None
    assert execution.error == "timeout"
    assert elapsed_seconds >= 0.08
