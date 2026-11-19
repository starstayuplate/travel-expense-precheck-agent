from app.models.rag_tool import Citation
from app.models.rag_api import RagDocumentMetadataRecord

from datetime import date


def match_citation_metadata(
    citation: Citation,
    records: list[RagDocumentMetadataRecord],
) -> RagDocumentMetadataRecord | None:
    if citation.document_id is None:
        return None

    matches = []
    for record in records:
        if record.document_id == citation.document_id:
            matches.append(record)

    if len(matches) != 1:
        return None

    matched = matches[0]
    if matched.source_filename != citation.source_filename:
        return None

    return matched


def classify_citation_declaration(
    citation: Citation,
    records: list[RagDocumentMetadataRecord],
    as_of: date,
) -> str:
    matched = match_citation_metadata(citation, records)
    if matched is None or matched.metadata_source == "unavailable":
        return "unverifiable"

    if matched.status == "disabled":
        return "declared_disabled"

    if matched.status == "historical":
        return "declared_historical"

    if matched.status == "validity_unknown":
        return "declared_validity_unknown"

    if matched.status != "active" or matched.effective_date is None:
        return "unverifiable"

    if matched.effective_date > as_of:
        return "declared_future"

    return "declared_active"


def select_active_document_ids(
    records: list[RagDocumentMetadataRecord],
    as_of: date,
) -> set[str]:
    active_document_ids: set[str] = set()
    for record in records:
        if record.metadata_source not in {
            "frontmatter",
            "corpus_manifest",
        }:
            continue

        if record.status != "active":
            continue

        if record.effective_date is None:
            continue

        if record.effective_date > as_of:
            continue

        active_document_ids.add(record.document_id)

    return active_document_ids
