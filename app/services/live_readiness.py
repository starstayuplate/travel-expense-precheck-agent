"""Live Agent依赖就绪检查。"""

from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict

from app.models.live_config import (
    LiveConfigurationError,
    LiveRagSettings,
    load_live_rag_settings,
)
from app.models.decision_config import (
    DecisionConfigurationError,
    DecisionModelSettings,
    load_decision_model_settings,
)


class LiveReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ready", "not_ready"]
    dependency: Literal[
        "rag",
        "decision_model",
    ] = "rag"
    reason: Literal[
        "ready",
        "not_configured",
        "invalid_configuration",
        "unavailable",
        "invalid_response",
    ]


async def check_live_rag_readiness(
    settings: LiveRagSettings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiveReadiness:
    """检查Live RAG是否已配置且健康。

    未配置时不得访问网络；已配置时使用配置的
    base_url和timeout调用GET /health，并把外部异常转换成稳定状态。
    """

    if not settings.configured:
        return LiveReadiness(
            status="not_ready",
            reason="not_configured",
        )

    try:
        async with httpx.AsyncClient(
            base_url=str(settings.base_url),
            timeout=settings.timeout_seconds,
            transport=transport,
        ) as client:
            response = await client.get("/health")
    except httpx.RequestError:
        return LiveReadiness(
            status="not_ready",
            reason="unavailable",
        )

    if response.status_code != 200:
        return LiveReadiness(
            status="not_ready",
            reason="unavailable",
        )

    try:
        payload = response.json()
    except ValueError:
        return LiveReadiness(
            status="not_ready",
            reason="invalid_response",
        )

    if (
        not isinstance(payload, dict)
        or payload.get("status") != "ok"
    ):
        return LiveReadiness(
            status="not_ready",
            reason="invalid_response",
        )

    return LiveReadiness(
        status="ready",
        reason="ready",
    )


async def check_live_agent_readiness(
    *,
    rag_settings: LiveRagSettings,
    decision_settings: DecisionModelSettings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiveReadiness:
    """模型配置完整后才访问RAG健康检查，不调用收费模型API。"""

    if not rag_settings.configured:
        return LiveReadiness(
            status="not_ready",
            dependency="rag",
            reason="not_configured",
        )

    if not decision_settings.configured:
        return LiveReadiness(
            status="not_ready",
            dependency="decision_model",
            reason="not_configured",
        )

    return await check_live_rag_readiness(
        settings=rag_settings,
        transport=transport,
    )


async def get_live_readiness() -> LiveReadiness:
    """FastAPI依赖入口；配置异常也要转换成稳定readiness。"""

    try:
        settings = load_live_rag_settings()
    except LiveConfigurationError:
        return LiveReadiness(
            status="not_ready",
            reason="invalid_configuration",
        )

    if not settings.configured:
        return LiveReadiness(
            status="not_ready",
            dependency="rag",
            reason="not_configured",
        )

    try:
        decision_settings = load_decision_model_settings()
    except DecisionConfigurationError:
        return LiveReadiness(
            status="not_ready",
            dependency="decision_model",
            reason="invalid_configuration",
        )

    return await check_live_agent_readiness(
        rag_settings=settings,
        decision_settings=decision_settings,
    )
