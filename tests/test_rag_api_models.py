import pytest
from pydantic import ValidationError
from datetime import date, datetime, timezone

from app.models.rag_api import (
    RagChatRequest,
    RagDocumentMetadataRecord,
    RagDocumentRecord,
    RagAskArguments,
)


def test_internal_rag_request_accepts_document_scope() -> None:
    request = RagChatRequest(
        session_id="session-1",
        question="当前住宿上限是多少？",
        allowed_document_ids={"doc-active"},
    )

    assert request.allowed_document_ids == {
        "doc-active"
    }


def test_model_arguments_reject_document_scope() -> None:
    with pytest.raises(ValidationError):
        RagAskArguments.model_validate(
            {
                "session_id": "session-1",
                "question": "当前住宿上限是多少？",
                "allowed_document_ids": [
                    "doc-disabled",
                ],
            }
        )


def test_legal_ragdocumentrecord() -> None:
    record = RagDocumentRecord(
        document_id="DOC-001",
        source_filename="DOC-001.md",
        stored_filename="DOC-001.md",
        content_hash="a"*64,
        size_bytes=4,
    )
    assert record.document_id == "DOC-001"


def test_accept_ragdocumentrecord_with_1_size_bytes() -> None:
    record = RagDocumentRecord(
        document_id="DOC-001",
        source_filename="DOC-001.md",
        stored_filename="DOC-001.md",
        content_hash="a"*64,
        size_bytes=1,
    )
    assert record.size_bytes == 1


def test_reject_ragdocumentrecord_with_0_size_bytes() -> None:
    with pytest.raises(ValidationError):
        RagDocumentRecord(
            document_id="DOC-001",
            source_filename="DOC-001.md",
            stored_filename="DOC-001.md",
            content_hash="a"*64,
            size_bytes=0,
        )


def test_reject_ragdocumentrecord_with_no_document_id() -> None:
    with pytest.raises(ValidationError):
        RagDocumentRecord(
            source_filename="DOC-001.md",
            stored_filename="DOC-001.md",
            content_hash="a"*64,
            size_bytes=4,
        )


def test_reject_ragdocumentrecord_with_empty_document_id() -> None:
    with pytest.raises(ValidationError):
        RagDocumentRecord(
            document_id="",
            source_filename="DOC-001.md",
            stored_filename="DOC-001.md",
            content_hash="a"*64,
            size_bytes=4,
        )


def test_blankspace_is_strip_in_legal_question() -> None:
    request = RagChatRequest(
        session_id="DOC-001",
        question="   年假有 几天？   "
    )
    assert request.question == "年假有 几天？"


def test_reject_empty_question() -> None:
    with pytest.raises(ValidationError):
        RagChatRequest(
            session_id="DOC-001",
            question="      "
        )


def test_reject_illegal_session_id() -> None:
    with pytest.raises(ValidationError):
        RagChatRequest(
            session_id=".../damin",
            question="年假有 几天？ "
        )


def test_reject_out_of_max_length_question() -> None:
    with pytest.raises(ValidationError):
        RagChatRequest(
            session_id="DOC-001",
            question="a"*2001
        )


def test_accepts_complete_frontmatter_metadata() -> None:
    record = RagDocumentMetadataRecord(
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

    assert record.policy_id == "DOC-011"
    assert record.metadata_source == "frontmatter"


def test_rejects_unavailable_with_status() -> None:
    with pytest.raises(ValidationError, match="unavailable"):
        RagDocumentMetadataRecord(
            document_id="doc-storage",
            source_filename="policy.md",
            stored_filename="doc-storage.md",
            content_hash="a" * 64,
            size_bytes=4,
            status="active",
            metadata_source="unavailable",
        )


def test_accepts_source_snapshot_with_unknown_validity() -> None:
    record = RagDocumentMetadataRecord(
        document_id="SYSU-006",
        source_filename="SYSU-006.md",
        stored_filename="SYSU-006.md",
        content_hash="b" * 64,
        size_bytes=4,
        version="travel-policy-corpus",
        status="validity_unknown",
        metadata_source="corpus_manifest",
        source_title="住宿费标准表",
        source_url="https://example.edu/SYSU-006",
        snapshot_at_utc=datetime(2026, 10, 15, tzinfo=timezone.utc),
    )

    assert record.status == "validity_unknown"
    assert record.effective_date is None


def test_rejects_active_snapshot_without_effective_date() -> None:
    with pytest.raises(ValidationError, match="生效日期"):
        RagDocumentMetadataRecord(
            document_id="SYSU-006",
            source_filename="SYSU-006.md",
            stored_filename="SYSU-006.md",
            content_hash="c" * 64,
            size_bytes=4,
            version="travel-policy-corpus",
            status="active",
            metadata_source="corpus_manifest",
            source_title="住宿费标准表",
            source_url="https://example.edu/SYSU-006",
            snapshot_at_utc="2026-10-15T10:58:15+00:00",
        )


def test_rejects_extra_rag_request_fields() -> None:
    with pytest.raises(ValidationError):
        RagChatRequest.model_validate(
            {
                "session_id": "session-1",
                "question": "年假有几天？",
                "admin": True,
            }
        )
