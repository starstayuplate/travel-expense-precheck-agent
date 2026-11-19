"""统一受控循环的路由判断契约。"""

from pydantic import BaseModel, ConfigDict, model_validator
from typing import Self

from app.models.agent_loop import BusinessFinding
from app.models.evaluation import StopReason
from app.models.rag_tool import Citation


class ObservationEvaluation(BaseModel):
    """一条Observation对后续循环路由的影响。"""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    business_finding: BusinessFinding | None
    stop_reason: StopReason | None
    citations: tuple[Citation, ...] = ()

    @model_validator(mode="after")
    def validate_terminal_fields(self) -> Self:
        has_finding = self.business_finding is not None
        has_stop_reason = self.stop_reason is not None

        if has_finding != has_stop_reason:
            raise ValueError(
                "业务结论与停止原因必须同时存在或同时为空"
            )

        return self
