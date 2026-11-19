"""合并多次 RAG 调用返回的引用。"""

from app.models.rag_tool import Citation


def citation_identity(
    citation: Citation,
) -> tuple[str, int | None, str, str, str | None]:
    source_filename = citation.source_filename
    page_number = citation.page_number
    chunk_id = citation.chunk_id
    snippet = citation.snippet
    document_id = citation.document_id
    identity = (source_filename, page_number, chunk_id, snippet, document_id)
    return identity

def merge_citations(
    groups: list[list[Citation]],
) -> list[Citation]:
    merged = []
    seen = set()
    for group in groups:
        for citation in group:
            identify = citation_identity(citation)
            if identify in seen:
                continue
            seen.add(identify)
            merged.append(
                citation.model_copy(
                    update={"evidence_rank": len(merged) + 1}
                )
            )
    return merged