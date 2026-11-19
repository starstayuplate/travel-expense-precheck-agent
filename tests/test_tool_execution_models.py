import pytest
from pydantic import ValidationError
from datetime import date

from app.models.tool_execution import RagAskExecution
from app.models.rag_tool import RagToolResult
from app.models.tool_execution import DocumentListExecution, DocumentMetadataListExecution
from app.models.rag_api import RagDocumentRecord, RagDocumentMetadataRecord

def test_accept_exection_response_with_refused() -> None:
    exection = RagAskExecution(
        attempts=1,
        result=RagToolResult(
            status="refused",
            answer=None,
            citations=[
                {
                    "evidence_rank": 1,
                    "source_filename": "DOC-001.md",
                    "page_number": None,
                    "chunk_id": "chunk-001-0",
                    "snippet": "晚餐补贴上限是30元",
                },
                {
                    "evidence_rank": 2,
                    "source_filename": "DOC-002.md",
                    "page_number": None,
                    "chunk_id": "chunk-002-0",
                    "snippet": "晚餐补贴上限是30元",
                },
            ],
            detail="晚餐补贴上限存在冲突。",
        ),
        error=None,
    )
    assert exection.attempts == 1


def test_accept_zero_attempts_with_none_result() -> None:
    exection = RagAskExecution(
        attempts=0,
        result=None,
        error="invalid_arguments",
    )
    assert exection.attempts == 0


def test_reject_negative_attempts() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=-1,
            result=None,
            error="invalid_arguments",
        )


def test_reject_illegal_error() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="refused",
                answer=None,
                citations=[
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-001.md",
                        "page_number": None,
                        "chunk_id": "chunk-001-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                    {
                        "evidence_rank": 2,
                        "source_filename": "DOC-002.md",
                        "page_number": None,
                        "chunk_id": "chunk-002-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                ],
                detail="晚餐补贴上限存在冲突。",
            ),
            error="unknown_error",
        )


def test_reject_reject_both_result_error() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=1,
            result=RagToolResult(
                status="refused",
                answer=None,
                citations=[
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-001.md",
                        "page_number": None,
                        "chunk_id": "chunk-001-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                    {
                        "evidence_rank": 2,
                        "source_filename": "DOC-002.md",
                        "page_number": None,
                        "chunk_id": "chunk-002-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                ],
                detail="晚餐补贴上限存在冲突。",
            ),
            error="invalid_arguments",
        )


def test_reject_neigher_result_error() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=1,
            result=None,
            error=None,
        )


def test_reject_result_with_zero_attempts() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=0,
            result=RagToolResult(
                status="refused",
                answer=None,
                citations=[
                    {
                        "evidence_rank": 1,
                        "source_filename": "DOC-001.md",
                        "page_number": None,
                        "chunk_id": "chunk-001-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                    {
                        "evidence_rank": 2,
                        "source_filename": "DOC-002.md",
                        "page_number": None,
                        "chunk_id": "chunk-002-0",
                        "snippet": "晚餐补贴上限是30元",
                    },
                ],
                detail="晚餐补贴上限存在冲突。",
            ),
            error=None,
        )


def test_reject_service_unavailable_but_zero_attempts() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=0,
            result=None,
            error="service_unavailable",
        )


def test_reject_invaild_arguments_but_one_attempts() -> None:
    with pytest.raises(ValidationError):
        RagAskExecution(
            attempts=1,
            result=None,
            error="invaild_arguments",
        )


def test_accept_empty_result() -> None:
    document_list = DocumentListExecution(
        attempts=1,
        result=[],
        error=None,
    )
    assert document_list.result == []


def test_reject_document_list_with_both_none_result_and_error() -> None:
    with pytest.raises(ValidationError, match="result和error必须且只能有一个非空"):
        DocumentListExecution(
            attempts=1,
            result=None,
            error=None,
        )


def test_reject_document_list_with_both_result_and_error() -> None:
    with pytest.raises(ValidationError):
        DocumentListExecution(
            attempts=1,
            result=[RagDocumentRecord(
                document_id="DOC-001",
                source_filename="DOC-001.md",
                stored_filename="DOC-001.md",
                content_hash="a"*64,
                size_bytes=4,
                )
            ],
            error="connection_error",
        )


def test_reject_documents_with_zero_attempts() -> None:
    with pytest.raises(ValidationError):
        DocumentListExecution(
            attempts=0,
            result=[],
            error=None,
        )


def test_execution_return_metadata_result() -> None:
    metadata_record = RagDocumentMetadataRecord(
        document_id="doc-storage",
        source_filename="policy.md",
        stored_filename="doc-storage.md",
        content_hash="a" * 64,
        size_bytes=4,
        policy_id="DOC-011",
        version="3.0",
        status="active",
        effective_date=date(2022, 8, 1),
        metadata_source="frontmatter",
        )
    execution = DocumentMetadataListExecution(
        attempts=1,
        result=[metadata_record],
        error=None,
    )
    payload = execution.model_dump(mode="json")
    assert payload["result"][0]["policy_id"] == "DOC-011"
    assert payload["result"][0]["metadata_source"] == "frontmatter"
