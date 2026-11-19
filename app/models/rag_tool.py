"""RAG 只读工具的数据契约。"""

from typing import Literal, Self
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Citation(BaseModel):
    evidence_rank: int = Field(ge=1)
    source_filename: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1)
    snippet: str = Field(min_length=1)
    document_id: str | None = Field(default=None, min_length=1)


class RagToolResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )
    status: Literal["answered", "refused", "conflict"]
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    detail: str | None = None

    @model_validator(mode="after")
    def validate_status_contract(self) -> Self:
        if self.status == "answered":
            if self.answer is None or not self.answer.strip():
                raise ValueError("answered必须包含非空答案")
            if not self.citations:
                raise ValueError("answered必须包含引用")
            if self.detail is not None:
                raise ValueError("answered的detail必须为空")

        if self.status == "refused":
            if self.answer is not None:
                raise ValueError("refused必须为空答案")
            if self.detail is None or not self.detail.strip():
                raise ValueError("refused必须提供非空detail")

        if self.status == "conflict":
            if self.answer is not None:
                raise ValueError("conflict必须为空答案")
            if len(self.citations) < 2:
                raise ValueError("conflict必须包含至少两条引用")
            if self.detail is None or not self.detail.strip():
                raise ValueError("conflict必须提供非空detail")

        return self
