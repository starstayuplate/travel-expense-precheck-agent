from app.models.investigation import AskObservation
from app.models.rag_tool import Citation
from app.services.citation_merge import merge_citations, citation_identity

from pydantic import BaseModel, ConfigDict, Field

from app.models.rag_api import RagDocumentMetadataRecord
from app.services.citation_metadata import (
    match_citation_metadata,
)

def build_evidence_links(
    observations: list[AskObservation],
) -> tuple[list[Citation], dict[str, list[int]]]:
    groups: list[list[Citation]] = []

    for observation in observations:
        result = observation.execution.result
        if result is None:
            continue
        groups.append(result.citations)

    merged = merge_citations(groups=groups)
    rank_by_identity = {
        citation_identity(citation): citation.evidence_rank
        for citation in merged
    }

    links: dict[str, list[int]] = {}
    for observation in observations:
        result = observation.execution.result
        if result is None:
            continue

        subquestion = observation.subquestion
        if subquestion not in links:
            links[subquestion] = []

        for citation in result.citations:
            identity = citation_identity(citation)
            global_rank = rank_by_identity[identity]

            if global_rank not in links[subquestion]:
                links[subquestion].append(global_rank)

    return merged, links


class EvidenceLayers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_citations: list[Citation] = Field(
        default_factory=list
    )
    verified_citations: list[Citation] = Field(
        default_factory=list
    )
    supporting_citations: list[Citation] = Field(
        default_factory=list
    )


def build_evidence_layers(
    observations: list[AskObservation],
    metadata_records: (
        list[RagDocumentMetadataRecord] | None
    ),
    semantically_supported_citations: (
        list[Citation] | None
    ) = None,
) -> EvidenceLayers:
    raw_citations, _ = build_evidence_links(
        observations=observations
    )

    verified_candidates: list[Citation] = []

    if metadata_records is not None:
        for citation in raw_citations:
            matched = match_citation_metadata(
                citation=citation,
                records=metadata_records,
            )
            if matched is not None:
                verified_candidates.append(citation)

    verified_citations = merge_citations(
        groups=[verified_candidates]
    )

    supported_identities = {
        citation_identity(citation)
        for citation in (
            semantically_supported_citations or []
        )
    }

    supporting_candidates = []

    for citation in verified_citations:
        identity = citation_identity(citation)
        if identity in supported_identities:
            supporting_candidates.append(citation)

    supporting_citations = merge_citations(
        groups=[supporting_candidates]
    )

    return EvidenceLayers(
        raw_citations=raw_citations,
        verified_citations=verified_citations,
        supporting_citations=supporting_citations,
    )
