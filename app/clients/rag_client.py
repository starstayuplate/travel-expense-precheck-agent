"""真实 RAG HTTP API 客户端。"""
import httpx

from pydantic import TypeAdapter

from app.models.rag_api import (
    RagChatRequest,
    RagDocumentRecord,
)
from app.models.rag_tool import RagToolResult
from app.models.rag_api import RagDocumentMetadataRecord
#TypeAdapter会逐项转换，并且任意一项不合法时拒绝整个列表。
DOCUMENT_LIST_ADAPTER = TypeAdapter(
    list[RagDocumentRecord]
)


def parse_document_list(
    payload: object,
) -> list[RagDocumentRecord]:
    return DOCUMENT_LIST_ADAPTER.validate_python(payload)


class RagClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
    ) -> None:
        self._client = client

    async def list_documents(
        self,
    ) -> list[RagDocumentRecord]:
        response = await self._client.get("/documents")
        response.raise_for_status()
        return parse_document_list(response.json())

    async def list_document_metadata(
        self,
    ) -> list[RagDocumentMetadataRecord]:
        response = await self._client.get("/documents/metadata")
        response.raise_for_status()
        return parse_document_metadata_list(response.json())

    async def ask(
        self,
        session_id: str,
        question: str,
        allowed_document_ids: set[str] | None = None,
    ) -> RagToolResult:
        request = RagChatRequest(
            session_id=session_id,
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        response = await self._client.post(
            "/chat",
            json=request.model_dump(
                mode="json",
                exclude_none=True,
            ),
        )
        response.raise_for_status()
        return RagToolResult.model_validate(
            response.json()
        )


METADATA_LIST_ADAPTER = TypeAdapter(
    list[RagDocumentMetadataRecord]
)


def parse_document_metadata_list(
    payload: object,
) -> list[RagDocumentMetadataRecord]:
    return METADATA_LIST_ADAPTER.validate_python(payload)
