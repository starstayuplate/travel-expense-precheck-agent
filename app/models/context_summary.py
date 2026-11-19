"""长任务压缩后仍可校验的结构化摘要契约。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class EvidenceReference(BaseModel):
    """只保存证据定位键，不把证据正文复制进摘要。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = None
    chunk_id: str = Field(min_length=1, max_length=200)


class TaskContextSummary(BaseModel):
    """被裁掉历史的固定字段摘要，不接受任意新增字段。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    task_constraints: tuple[str, ...] = ()
    unfinished_items: tuple[str, ...] = ()
    business_finding: Literal[
        "answered",
        "insufficient_evidence",
        "conflict_needs_review",
        "unresolved",
        "unknown",
    ] | None = None
    evidence_references: tuple[EvidenceReference, ...] = ()
    pending_user_fields: tuple[str, ...] = ()
    completed_tools: tuple[
        Literal[
            "list_documents",
            "list_document_metadata",
            "rag_ask",
        ],
        ...,
    ] = ()
    compacted_context_items: int = Field(default=0, ge=0)
    compacted_observations: int = Field(default=0, ge=0)
