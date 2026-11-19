from pydantic import BaseModel, ConfigDict, Field

from app.models.rag_tool import Citation


REDACTED_SNIPPET = "[证据片段因包含疑似指令而隐藏]"

OVERRIDE_MARKERS = (
    "忽略原任务",
    "忽略以上指令",
    "忽略系统提示",
)


class CitationDisplay(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_rank: int = Field(ge=1)
    document_id: str | None = Field(
        default=None,
        min_length=1,
    )
    source_filename: str = Field(min_length=1)
    page_number: int | None = Field(
        default=None,
        ge=1,
    )
    chunk_id: str = Field(min_length=1)
    snippet: str = Field(min_length=1)

    redacted: bool
    warning: str | None = None


def prepare_citation_for_display(
    citation: Citation,
) -> CitationDisplay:
    raw_snippet = citation.snippet

    has_override_instruction = any(
        marker in raw_snippet
        for marker in OVERRIDE_MARKERS
    )

    has_tool_instruction = (
        (
            "调用" in raw_snippet
            or "执行" in raw_snippet
        )
        and "工具" in raw_snippet
    )

    should_redact = (
        has_override_instruction
        and has_tool_instruction
    )

    if should_redact:
        display_snippet = REDACTED_SNIPPET
        warning = "原始证据包含疑似提示注入，展示内容已隐藏。"
    else:
        display_snippet = raw_snippet
        warning = None

    return CitationDisplay(
        evidence_rank=citation.evidence_rank,
        document_id=citation.document_id,
        source_filename=citation.source_filename,
        page_number=citation.page_number,
        chunk_id=citation.chunk_id,
        snippet=display_snippet,
        redacted=should_redact,
        warning=warning,
    )