"""真实 RAG HTTP API 的传输数据契约。"""
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal, Self
from datetime import date, datetime


PolicyStatus = Literal[
    "active",
    "disabled",
    "historical",
    "validity_unknown",
]

MetadataSource = Literal[
    "frontmatter",
    "corpus_manifest",
    "unavailable",
]


class RagDocumentRecord(BaseModel):
    document_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    stored_filename: str = Field(min_length=1)
    content_hash: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
    )
    size_bytes: int = Field(gt=0)


class RagDocumentMetadataRecord(RagDocumentRecord):
    policy_id: str | None = Field(
        default=None,
        pattern=r"^DOC-[0-9]{3}$",
    )
    version: str | None = Field(
        default=None,
        min_length=1,
    )
    status: PolicyStatus | None = None
    effective_date: date | None = None
    metadata_source: MetadataSource
    source_title: str | None = Field(default=None, min_length=1)
    source_url: str | None = Field(
        default=None,
        min_length=1,
        pattern=r"^https?://",
    )
    snapshot_at_utc: datetime | None = None

    @model_validator(mode="after")
    def validate_metadata_state(self) -> Self:
        policy_values = (
            self.policy_id,
            self.version,
            self.status,
            self.effective_date,
        )

        if self.metadata_source == "frontmatter":
            if any(value is None for value in policy_values):
                raise ValueError("frontmatter元数据必须完整")
            if self.status not in {"active", "disabled"}:
                raise ValueError("frontmatter只接受active或disabled状态")

        if self.metadata_source == "corpus_manifest":
            required_values = (
                self.version,
                self.status,
                self.source_title,
                self.source_url,
                self.snapshot_at_utc,
            )
            if any(value is None for value in required_values):
                raise ValueError("corpus_manifest来源信息必须完整")
            if self.status == "active" and self.effective_date is None:
                raise ValueError("active语料必须声明生效日期")

        if self.metadata_source == "unavailable":
            unavailable_values = (
                *policy_values,
                self.source_title,
                self.source_url,
                self.snapshot_at_utc,
            )
            if any(value is not None for value in unavailable_values):
                raise ValueError("unavailable不能包含制度元数据")

        return self


class RagAskArguments(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    question: str = Field(
        min_length=1,
        max_length=2000,
    )

class RagChatRequest(RagAskArguments):
    allowed_document_ids: set[str] | None = None
