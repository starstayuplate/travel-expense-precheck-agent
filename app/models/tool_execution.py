"""Agent 工具的结构化执行结果。"""
from pydantic import BaseModel, Field, model_validator
from typing import Literal, Self

from app.models.rag_tool import RagToolResult
from app.models.rag_api import RagDocumentRecord, RagDocumentMetadataRecord


class RagAskExecution(BaseModel):
    attempts: int = Field(ge=0)
    result: RagToolResult | None = None
    error: Literal[
        "invalid_arguments",
        "timeout",
        "rate_limited",
        "service_unavailable",
        "connection_error",
        "response_contract_error",
    ] | None = None

    @model_validator(mode="after")
    def validate_execution_contract(self) -> Self:
        if (self.result is None) == (self.error is None):
            raise ValueError("result和error必须且只能有一个非空")

        if self.result is not None and self.attempts < 1:
            raise ValueError("成功结果必须至少尝试一次")

        if self.error == "invalid_arguments":
            if self.attempts != 0:
                raise ValueError("参数错误必须发生在工具尝试前")
        elif self.error is not None and self.attempts < 1:
            raise ValueError("工具执行错误必须至少尝试一次")

        return self


class DocumentListExecution(BaseModel):
    attempts: int = Field(ge=1)
    result: list[RagDocumentRecord] | None = None
    error: Literal[
        "timeout",
        "rate_limited",
        "service_unavailable",
        "connection_error",
        "response_contract_error",
    ] | None = None

    @model_validator(mode="after")
    def validate_execution_contract(self) -> Self:
        if (self.result is None) == (self.error is None):
            raise ValueError("result和error必须且只能有一个非空")
        return self


class DocumentMetadataListExecution(DocumentListExecution):
    result: list[RagDocumentMetadataRecord] | None = None