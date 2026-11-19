"""HTTP and governance contracts for the PRECHECK source-backed policy lookup."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.rag_api import PolicyStatus, RagDocumentMetadataRecord


PolicyLookupReason = Literal[
    "rag_no_evidence",
    "rag_http_error",
    "rag_timeout",
    "rag_connection_error",
    "rag_response_contract_error",
    "source_outside_allowlist",
    "source_metadata_missing",
    "source_metadata_mismatch",
    "source_scope_mismatch",
    "evidence_identity_not_catalogued",
    "requested_rule_missing",
    "rule_evidence_not_retrieved",
    "source_validity_unknown",
    "source_historical",
    "source_not_active",
    "rule_not_execution_approved",
]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceRetrievalEvidence(_FrozenModel):
    rank: int = Field(ge=1)
    score: float
    document_id: str = Field(pattern=r"^SYSU-[0-9]{3}$")
    source_filename: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    source_url: str = Field(min_length=1, pattern=r"^https?://")
    policy_status: PolicyStatus
    snapshot_at_utc: datetime
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1)
    source_block_ids: tuple[str, ...] = Field(min_length=1)
    heading_path: tuple[str, ...] = ()
    snippet: str = Field(min_length=1)


class SourceRetrievalSubqueryTrace(_FrozenModel):
    query: str = Field(min_length=1)
    dense_chunk_ids: tuple[str, ...]
    bm25_chunk_ids: tuple[str, ...]
    fused_chunk_ids: tuple[str, ...]


class SourceRetrievalTrace(_FrozenModel):
    allowed_document_ids: tuple[str, ...] | None
    subqueries: tuple[SourceRetrievalSubqueryTrace, ...]
    anchor_chunk_ids: tuple[str, ...]
    table_companion_chunk_ids: tuple[str, ...]
    enumerated_companion_chunk_ids: tuple[str, ...]
    context_pack_chunk_ids: tuple[str, ...]


class SourceRetrievalResponse(_FrozenModel):
    """Evidence-only RAG response; it is never an executable answer."""

    status: Literal["evidence_retrieved", "no_evidence"]
    question: str = Field(min_length=1)
    generation_performed: Literal[False] = False
    retrieval_mode: Literal["controlled_hybrid"] = "controlled_hybrid"
    evidence: tuple[SourceRetrievalEvidence, ...]
    trace: SourceRetrievalTrace

    @model_validator(mode="after")
    def validate_evidence_status(self) -> Self:
        ranks = [item.rank for item in self.evidence]
        if ranks != list(range(1, len(self.evidence) + 1)):
            raise ValueError("来源检索证据rank必须连续且从1开始")
        if self.status == "evidence_retrieved" and not self.evidence:
            raise ValueError("evidence_retrieved必须包含证据")
        if self.status == "no_evidence" and self.evidence:
            raise ValueError("no_evidence不能包含证据")
        return self


class SourceBackedPolicyLookupRequest(_FrozenModel):
    task_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    question: str = Field(min_length=1, max_length=2000)
    requested_rule_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_rule_ids(self) -> Self:
        if len(set(self.requested_rule_ids)) != len(self.requested_rule_ids):
            raise ValueError("请求的结构化规则ID不能重复")
        return self


class SourceBackedPolicyLookupResult(_FrozenModel):
    task_id: str
    status: Literal[
        "rules_ready",
        "human_review_required",
        "no_evidence",
        "tool_error",
    ]
    retrieval_status: Literal[
        "evidence_retrieved",
        "no_evidence",
        "tool_error",
    ]
    question: str
    generation_performed: Literal[False] = False
    retrieval_scope_document_ids: tuple[str, ...] = ()
    evidence: tuple[SourceRetrievalEvidence, ...] = ()
    relevant_metadata: tuple[RagDocumentMetadataRecord, ...] = ()
    matched_evidence_ids: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    executable_rule_ids: tuple[str, ...] = ()
    review_required_rule_ids: tuple[str, ...] = ()
    reason_codes: tuple[PolicyLookupReason, ...]
    tool_error: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if len(set(self.reason_codes)) != len(self.reason_codes):
            raise ValueError("policy_lookup原因代码不能重复")
        if self.status == "rules_ready":
            if not self.executable_rule_ids:
                raise ValueError("rules_ready必须返回可执行规则")
            if self.review_required_rule_ids or self.tool_error is not None:
                raise ValueError("rules_ready不能携带人工复核规则或工具错误")
        if self.status == "human_review_required":
            if not self.reason_codes:
                raise ValueError("人工复核结果必须提供原因")
            if self.tool_error is not None:
                raise ValueError("人工复核结果不能携带工具错误")
        if self.status == "no_evidence":
            if self.retrieval_status != "no_evidence" or self.evidence:
                raise ValueError("no_evidence结果必须来自空检索结果")
        if self.status == "tool_error":
            if self.retrieval_status != "tool_error" or self.tool_error is None:
                raise ValueError("tool_error结果必须提供工具错误")
            if self.evidence or self.executable_rule_ids:
                raise ValueError("工具错误不能携带证据或可执行规则")
        return self
