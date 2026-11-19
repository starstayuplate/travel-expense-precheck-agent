"""把 RAG HTTP 客户端封装为结构化只读工具。"""

import httpx
from pydantic import ValidationError
from typing import Literal
import asyncio
from app.clients.rag_client import RagClient
from app.models.rag_api import RagAskArguments
from app.models.tool_execution import (
    DocumentListExecution,
    RagAskExecution,
    DocumentMetadataListExecution
)
from app.services.retry_policy import should_retry
from json import JSONDecodeError
from app.models.stability import StabilityPolicy


HttpStatusErrorCode = Literal[
    "rate_limited",
    "timeout",
    "service_unavailable",
]


def map_http_status_error(
    status_code: int,
) -> HttpStatusErrorCode:
    if status_code == 429:
        return "rate_limited"
    if status_code == 504:
        return "timeout"
    return "service_unavailable"


async def run_rag_ask_tool(
    client: RagClient,
    session_id: str,
    question: str,
    allowed_document_ids: set[str] | None = None,
) -> RagAskExecution:
    try:
        request = RagAskArguments(
            session_id=session_id,
            question=question,
        )
    except ValidationError:
        return RagAskExecution(
            attempts=0,
            result=None,
            error="invalid_arguments",
        )

    try:
        result = await client.ask(
            session_id=request.session_id,
            question=request.question,
            allowed_document_ids=allowed_document_ids,
        )

    except httpx.HTTPStatusError as error:
        error_code = map_http_status_error(
            error.response.status_code
        )
        return RagAskExecution(
            attempts=1,
            result=None,
            error=error_code,
        )

    except httpx.TimeoutException:
        return RagAskExecution(
            attempts=1,
            result=None,
            error="timeout",
        )
    except httpx.RequestError:
        return RagAskExecution(
            attempts=1,
            result=None,
            error="connection_error",
        )

    except (ValidationError, JSONDecodeError):
        return RagAskExecution(
            attempts=1,
            result=None,
            error="response_contract_error",
        )

    return RagAskExecution(
        attempts=1,
        result=result,
        error=None,
    )


async def run_list_documents_tool(
    client: RagClient,
) -> DocumentListExecution:
    try:
        documents = await client.list_documents()

    except httpx.HTTPStatusError as error:
        error_code = map_http_status_error(
            error.response.status_code
        )

        return DocumentListExecution(
            attempts=1,
            result=None,
            error=error_code,
        )

    except httpx.TimeoutException:
        return DocumentListExecution(
            attempts=1,
            result=None,
            error="timeout",
        )

    except httpx.RequestError:
        return DocumentListExecution(
            attempts=1,
            result=None,
            error="connection_error",
        )

    except (ValidationError, JSONDecodeError):
        return DocumentListExecution(
            attempts=1,
            result=None,
            error="response_contract_error",
        )

    return DocumentListExecution(
        attempts=1,
        result=documents,
        error=None,
    )


async def run_list_document_metadata_tool(
    client: RagClient,
) -> DocumentMetadataListExecution:
    try:
        documents = await client.list_document_metadata()

    except httpx.HTTPStatusError as error:
        error_code = map_http_status_error(
            error.response.status_code
        )

        return DocumentMetadataListExecution(
            attempts=1,
            result=None,
            error=error_code,
        )

    except httpx.TimeoutException:
        return DocumentMetadataListExecution(
            attempts=1,
            result=None,
            error="timeout",
        )

    except httpx.RequestError:
        return DocumentMetadataListExecution(
            attempts=1,
            result=None,
            error="connection_error",
        )

    except (ValidationError, JSONDecodeError):
        return DocumentMetadataListExecution(
            attempts=1,
            result=None,
            error="response_contract_error",
        )

    return DocumentMetadataListExecution(
        attempts=1,
        result=documents,
        error=None,
    )

async def run_rag_ask_with_retry(
    client: RagClient,
    session_id: str,
    question: str,
    remaining_tool_attempts: int,
    policy: StabilityPolicy,
    allowed_document_ids: set[str] | None = None,
) -> RagAskExecution:
    total_attempts = 0

    while total_attempts < policy.max_attempts_per_action:
        try:
            rag_tool_execution = await asyncio.wait_for(
                run_rag_ask_tool(
                    client=client,
                    session_id=session_id,
                    question=question,
                    allowed_document_ids=allowed_document_ids,
                ),
                timeout=policy.rag_timeout_seconds,
            )
        except TimeoutError:
            rag_tool_execution = RagAskExecution(
                attempts=1,
                result=None,
                error="timeout",
            )

        total_attempts = total_attempts + rag_tool_execution.attempts
        if rag_tool_execution.result is not None:
            return RagAskExecution(
                attempts=total_attempts,
                result=rag_tool_execution.result,
                error=None,
            )
        remaining_after_current = remaining_tool_attempts - total_attempts
        retry_allowed = should_retry(
            error=rag_tool_execution.error,
            attempts=total_attempts,
            max_attempts=policy.max_attempts_per_action,
            remaining_tool_attempts=remaining_after_current,
        )
        if not retry_allowed:
            return RagAskExecution(
                attempts=total_attempts,
                result=None,
                error=rag_tool_execution.error,
            )
