import asyncio

import httpx

from app.models.decision_config import DecisionModelSettings
from app.models.live_config import LiveRagSettings
from app.services.live_readiness import (
    check_live_agent_readiness,
    check_live_rag_readiness,
)


def _settings(
    base_url: str | None = "http://rag.test",
    timeout_seconds: float = 12.5,
) -> LiveRagSettings:
    return LiveRagSettings(
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )


def test_unconfigured_live_is_not_ready_without_network() -> None:
    def unexpected_request(
        request: httpx.Request,
    ) -> httpx.Response:
        raise AssertionError("未配置时不应访问网络")

    result = asyncio.run(
        check_live_rag_readiness(
            settings=_settings(base_url=None),
            transport=httpx.MockTransport(
                unexpected_request
            ),
        )
    )

    assert result.status == "not_ready"
    assert result.dependency == "rag"
    assert result.reason == "not_configured"


def test_healthy_rag_is_ready_and_uses_configured_timeout() -> None:
    observed_timeout: dict[str, float] = {}

    def healthy_rag(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/health"
        observed_timeout.update(
            request.extensions["timeout"]
        )
        return httpx.Response(
            200,
            json={"status": "ok"},
        )

    result = asyncio.run(
        check_live_rag_readiness(
            settings=_settings(),
            transport=httpx.MockTransport(healthy_rag),
        )
    )

    assert result.status == "ready"
    assert result.reason == "ready"
    assert observed_timeout["connect"] == 12.5
    assert observed_timeout["read"] == 12.5


def test_rag_non_success_status_is_unavailable() -> None:
    result = asyncio.run(
        check_live_rag_readiness(
            settings=_settings(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(503)
            ),
        )
    )

    assert result.status == "not_ready"
    assert result.reason == "unavailable"


def test_rag_invalid_health_contract_is_rejected() -> None:
    result = asyncio.run(
        check_live_rag_readiness(
            settings=_settings(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={"status": "starting"},
                )
            ),
        )
    )

    assert result.status == "not_ready"
    assert result.reason == "invalid_response"


def test_rag_connection_error_is_unavailable() -> None:
    def disconnected(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ConnectError(
            "connection refused",
            request=request,
        )

    result = asyncio.run(
        check_live_rag_readiness(
            settings=_settings(),
            transport=httpx.MockTransport(disconnected),
        )
    )

    assert result.status == "not_ready"
    assert result.reason == "unavailable"


def test_live_agent_requires_model_config_without_network() -> None:
    def unexpected_request(
        request: httpx.Request,
    ) -> httpx.Response:
        raise AssertionError(
            "模型配置缺失时不应继续访问RAG"
        )

    result = asyncio.run(
        check_live_agent_readiness(
            rag_settings=_settings(),
            decision_settings=DecisionModelSettings(),
            transport=httpx.MockTransport(
                unexpected_request
            ),
        )
    )

    assert result.status == "not_ready"
    assert result.dependency == "decision_model"
    assert result.reason == "not_configured"


def test_live_agent_is_ready_with_model_config_and_healthy_rag() -> None:
    result = asyncio.run(
        check_live_agent_readiness(
            rag_settings=_settings(),
            decision_settings=DecisionModelSettings(
                api_key="test-secret"
            ),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={"status": "ok"},
                )
            ),
        )
    )

    assert result.status == "ready"
    assert result.reason == "ready"
