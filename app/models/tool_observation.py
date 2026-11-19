"""统一受控循环中的正式工具观察契约。"""
from typing import Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.models.rag_api import (
    RagDocumentMetadataRecord,
    RagDocumentRecord,
)
from app.models.rag_tool import RagToolResult
from app.models.tool_action import ToolAction


ToolObservationError = Literal[
    "invalid_arguments",
    "permission_denied",
    "timeout",
    "rate_limited",
    "service_unavailable",
    "connection_error",
    "response_contract_error",
]

ToolObservationResult: TypeAlias = (
    RagToolResult
    | list[RagDocumentMetadataRecord]
    | list[RagDocumentRecord]
)


class ToolObservation(BaseModel):
    """记录候选动作经过守卫和工具边界后的实际结果。"""

    model_config = ConfigDict(extra="forbid")

    action: ToolAction
    attempts: int = Field(ge=0)
    result: ToolObservationResult | None = None
    error: ToolObservationError | None = None

    @model_validator(mode="after")
    def validate_observation_contract(self) -> Self:
        if (self.result is None) == (self.error is None):
            raise ValueError("result和error必须且只能有一个非空")

        if self.result is not None and self.attempts < 1:
            raise ValueError("成功结果必须至少尝试一次")

        pre_execution_errors = {
            "invalid_arguments",
            "permission_denied",
        }

        if self.error in pre_execution_errors:
            if self.attempts != 0:
                raise ValueError("执行前错误不能计入工具尝试")

        elif self.error is not None and self.attempts < 1:
            raise ValueError("工具执行错误必须至少尝试一次")

        return self
