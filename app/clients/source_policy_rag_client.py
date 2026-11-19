"""HTTP client for the evidence-only source-corpus RAG backend."""

from __future__ import annotations

import httpx
from pydantic import TypeAdapter

from app.models.rag_api import RagChatRequest, RagDocumentMetadataRecord
from app.models.source_backed_policy_lookup import SourceRetrievalResponse


_METADATA_ADAPTER = TypeAdapter(list[RagDocumentMetadataRecord])


class SourcePolicyRagClient:
    """Keep the source-corpus contract separate from the legacy answer API."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def retrieve(
        self,
        *,
        session_id: str,
        question: str,
        allowed_document_ids: set[str],
    ) -> SourceRetrievalResponse:
        request = RagChatRequest(
            session_id=session_id,
            question=question,
            allowed_document_ids=allowed_document_ids,
        )
        response = await self._client.post(
            "/chat",
            json=request.model_dump(mode="json", exclude_none=True),
        )
        response.raise_for_status()
        return SourceRetrievalResponse.model_validate(response.json())

    async def list_document_metadata(
        self,
    ) -> list[RagDocumentMetadataRecord]:
        response = await self._client.get("/documents/metadata")
        response.raise_for_status()
        return _METADATA_ADAPTER.validate_python(response.json())
