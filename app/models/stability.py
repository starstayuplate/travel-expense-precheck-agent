from typing import Self

from pydantic import BaseModel, Field, model_validator


class StabilityPolicy(BaseModel):
    max_tool_attempts: int = Field(default=5, ge=1)
    max_attempts_per_action: int = Field(default=2, ge=1)
    max_decision_rounds: int = Field(default=8, ge=1)

    rag_timeout_seconds: float = Field(default=35.0, gt=0)
    metadata_timeout_seconds: float = Field(default=5.0, gt=0)
    total_timeout_seconds: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def validate_attempt_limits(self) -> Self:
        if self.max_attempts_per_action > self.max_tool_attempts:
            raise ValueError(
                "单个Action尝试上限不能超过任务工具尝试上限"
            )

        if self.rag_timeout_seconds > self.total_timeout_seconds:
            raise ValueError(
                "RAG单次超时不能超过任务总超时"
            )

        return self
