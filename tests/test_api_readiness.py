import asyncio

from fastapi.testclient import TestClient

from app.main import app
from app.services.live_readiness import (
    LiveReadiness,
    get_live_readiness,
)


def test_ready_endpoint_returns_200_for_healthy_live_rag() -> None:
    async def ready_dependency() -> LiveReadiness:
        return LiveReadiness(
            status="ready",
            reason="ready",
        )

    app.dependency_overrides[
        get_live_readiness
    ] = ready_dependency
    try:
        response = TestClient(app).get("/ready")
    finally:
        del app.dependency_overrides[get_live_readiness]

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "dependency": "rag",
        "reason": "ready",
    }


def test_ready_endpoint_returns_503_without_live_config() -> None:
    async def not_ready_dependency() -> LiveReadiness:
        return LiveReadiness(
            status="not_ready",
            reason="not_configured",
        )

    app.dependency_overrides[
        get_live_readiness
    ] = not_ready_dependency
    try:
        response = TestClient(app).get("/ready")
    finally:
        del app.dependency_overrides[get_live_readiness]

    assert response.status_code == 503
    assert response.json()["reason"] == "not_configured"


def test_invalid_environment_becomes_stable_readiness(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "AGENT_RAG_BASE_URL",
        "not-a-url",
    )

    result = asyncio.run(get_live_readiness())

    assert result.status == "not_ready"
    assert result.reason == "invalid_configuration"


def test_missing_model_key_becomes_stable_readiness(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "AGENT_RAG_BASE_URL",
        "http://rag.test",
    )
    for key in (
        "OPENAI_API_KEY",
        "LLM_API_KEY",
        "AGENT_SHARED_MODEL_ENV_FILE",
    ):
        monkeypatch.delenv(key, raising=False)

    result = asyncio.run(get_live_readiness())

    assert result.status == "not_ready"
    assert result.dependency == "decision_model"
    assert result.reason == "not_configured"


def test_liveness_stays_200_when_readiness_is_503() -> None:
    async def not_ready_dependency() -> LiveReadiness:
        return LiveReadiness(
            status="not_ready",
            reason="unavailable",
        )

    app.dependency_overrides[
        get_live_readiness
    ] = not_ready_dependency
    try:
        client = TestClient(app)
        ready_response = client.get("/ready")
        health_response = client.get("/health")
    finally:
        del app.dependency_overrides[get_live_readiness]

    assert ready_response.status_code == 503
    assert health_response.status_code == 200
    assert health_response.json()["status"] == "ok"
