import pytest
import httpx
import asyncio
from pydantic import ValidationError
import json

from app.models.rag_tool import RagToolResult
from app.clients.rag_client import parse_document_list
from app.models.rag_api import RagDocumentRecord, RagChatRequest, RagDocumentMetadataRecord
from app.clients.rag_client import RagClient


def test_empty_document_list() -> None:
    assert parse_document_list([]) == []


def test_valid_document_list_returns_models() -> None:
    payload = [
        {
            "document_id": "doc-123",
            "source_filename": "DOC-001.md",
            "stored_filename": "doc-123.md",
            "content_hash": "a" * 64,
            "size_bytes": 100,
            }
    ]
    records = parse_document_list(payload)
    assert len(records) == 1
    assert isinstance(records[0], RagDocumentRecord)


def test_invalid_document_rejects_entire_list() -> None:
    payload = [
        {
            "document_id": "doc-123",
            "source_filename": "DOC-001.md",
            "stored_filename": "doc-123.md",
            "content_hash": "a" * 64,
            "size_bytes": 100,
        },
        {
            "source_filename": "DOC-002.md",
            "stored_filename": "doc-124.md",
            "content_hash": "a" * 64,
            "size_bytes": 100,
        },
    ]
    with pytest.raises(ValidationError):
        parse_document_list(payload)


def test_list_documents_requests_documents_endpoint() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents"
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
            return await client.list_documents()

    records = asyncio.run(exercise())

    assert records == []


def test_get_http_503() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents"
        return httpx.Response(
            status_code=503,
            json={"detail":"服务不可用"},
        )

    async def exercise():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.list_documents()
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(exercise())


def test_reject_httpx_200_with_no_document_id() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/documents"
        return httpx.Response(
            status_code=200,
            json=[
                    {
                        "source_filename": "DOC-002.md",
                        "stored_filename": "doc-124.md",
                        "content_hash": "a" * 64,
                        "size_bytes": 100,
                    }
            ],
        )

    async def exercise():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.list_documents()
    with pytest.raises(ValidationError):
        asyncio.run(exercise())


def test_ask_posts_chat_and_returns_answered() -> None:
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
                "status": "answered",
                "answer": "年假为5天",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-002.md",
                        "page_number": None,
                        "chunk_id": "chunk-002-0",
                        "snippet": "员工每年享有5天年假。",
                        "document_id": "doc-storage-001",
                    }
                ],
                "detail": None,
            },
        )

    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="  年假几天？  ",
            )

    result = asyncio.run(exercise())

    assert isinstance(result, RagToolResult)
    assert result.status == "answered"
    assert result.answer == "年假为5天"
    assert result.citations[0].document_id == "doc-storage-001"
def test_client_success_but_refused() -> None:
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
    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="  年假几天？  ",
            )
    result = asyncio.run(exercise())
    assert result.status == "refused"
    assert result.answer is None
    assert result.detail == "资料未规定病假工资。"


def test_http_success_but_legal_response() -> None:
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
                "status": "success",
                "answer": "年假为5天",
                "citations": [],
                "detail": None,
            },
        )

    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="  年假几天？  ",
            )
    with pytest.raises(ValidationError):
        asyncio.run(exercise())


def test_post_http_503() -> None:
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
            status_code=503,
            json={"detail": "聊天服务暂时不可用"},
        )

    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="  年假几天？  ",
            )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(exercise())


def test_reject_empty_question_before_http() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        raise AssertionError("非法参数不应发出HTTP请求")

    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="   ",
            )
    with pytest.raises(ValidationError):
        asyncio.run(exercise())


def test_list_document_metadata_requests_metadata_endpoint() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path ==  "/documents/metadata"
        return httpx.Response(
            status_code=200,
            json=[
                    {
                    "document_id": "doc-123",
                    "source_filename": "policy.pdf",
                    "stored_filename": "doc-123.pdf",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                    "policy_id": None,
                    "version": None,
                    "status": None,
                    "effective_date": None,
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
            return await client.list_document_metadata()

    records = asyncio.run(exercise())
    assert len(records) == 1
    assert isinstance(records[0], RagDocumentMetadataRecord)
    assert records[0].metadata_source == "unavailable"


def test_metadata_list_rejects_invalid_second_record() -> None:
    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path ==  "/documents/metadata"
        return httpx.Response(
            status_code=200,
            json=[
                    {
                    "document_id": "doc-123",
                    "source_filename": "policy.pdf",
                    "stored_filename": "doc-123.pdf",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                    "policy_id": None,
                    "version": None,
                    "status": None,
                    "effective_date": None,
                    "metadata_source": "unavailable",
                },
                {
                    "document_id": "doc-124",
                    "source_filename": "policy.pdf",
                    "stored_filename": "doc-124.pdf",
                    "content_hash": "a" * 64,
                    "size_bytes": 100,
                    "policy_id": None,
                    "version": None,
                    "status": "active",
                    "effective_date": None,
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
            return await client.list_document_metadata()

    with pytest.raises(ValidationError, match="unavailable"):
        asyncio.run(exercise())


def test_ask_sends_allowed_document_scope() -> None:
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
                "status": "answered",
                "answer": "年假为5天",
                "citations": [
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-002.md",
                        "page_number": None,
                        "chunk_id": "chunk-002-0",
                        "snippet": "员工每年享有5天年假。",
                        "document_id": "doc-storage-001",
                    }
                ],
                "detail": None,
            },
        )

    async def exercise() -> RagToolResult:
        transport = httpx.MockTransport(handler)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://rag.test",
        ) as http_client:
            client = RagClient(http_client)
            return await client.ask(
                session_id="session-1",
                question="  年假几天？  ",
                allowed_document_ids={"doc-active"},
            )

    result = asyncio.run(exercise())

    assert isinstance(result, RagToolResult)
    assert result.status == "answered"
    assert result.answer == "年假为5天"
    assert result.citations[0].document_id == "doc-storage-001"
