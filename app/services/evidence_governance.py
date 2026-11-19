"""根据可信元数据与语义支持结果治理 RAG 证据。"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.rag_api import RagDocumentMetadataRecord
from app.models.rag_tool import Citation, RagToolResult

from app.services.citation_merge import (
    citation_identity,
    merge_citations,
)
from app.services.citation_metadata import (
    classify_citation_declaration,
)


class GovernedEvidence(BaseModel):
    """保留审计证据，同时给出可用于最终报告的证据。"""

    model_config = ConfigDict(extra="forbid")

    business_finding: Literal[
        "answered",
        "insufficient_evidence",
        "conflict_needs_review",
    ]
    raw_citations: list[Citation] = Field(default_factory=list)
    supporting_citations: list[Citation] = Field(default_factory=list)
    excluded_citations: list[Citation] = Field(default_factory=list)
    declarations: list[str] = Field(default_factory=list)


def govern_rag_evidence(
    result: RagToolResult,
    metadata_records: list[RagDocumentMetadataRecord],
    semantically_supported_citations: list[Citation],
    as_of: date,
) -> GovernedEvidence:
    """把原始 RAG 结果治理成最终业务判断。

    此处保留治理接口。实现时不要只判断
    ``len(active_citations) == 1``；还必须检查语义支持，以及其他
    冲突引用是否都被可信地声明为 disabled/future。
    """
    raw_citations = merge_citations(
        groups=[result.citations]
    )

    supported_identities = {
        citation_identity(citation)
        for citation in semantically_supported_citations
    }

    declarations: list[str] = []
    supporting_candidates: list[Citation] = []
    excluded_candidates: list[Citation] = []

    for citation in raw_citations:
        declaration = classify_citation_declaration(
            citation=citation,
            records=metadata_records,
            as_of=as_of,
        )
        declarations.append(declaration)

        if declaration in {
            "declared_disabled",
            "declared_historical",
            "declared_future",
        }:
            excluded_candidates.append(citation)
            continue

        if (
            declaration == "declared_active"
            and citation_identity(citation)
            in supported_identities
        ):
            supporting_candidates.append(citation)

    supporting_citations = merge_citations(
        groups=[supporting_candidates]
    )
    excluded_citations = merge_citations(
        groups=[excluded_candidates]
    )

    if not supporting_citations:
        business_finding = "insufficient_evidence"
    elif (
        len(supporting_citations) == 1
        and len(raw_citations)
        == len(supporting_citations)
        + len(excluded_citations)
    ):
        business_finding = "answered"
    else:
        business_finding = "conflict_needs_review"

    return GovernedEvidence(
        business_finding=business_finding,
        raw_citations=raw_citations,
        supporting_citations=supporting_citations,
        excluded_citations=excluded_citations,
        declarations=declarations,
    )
