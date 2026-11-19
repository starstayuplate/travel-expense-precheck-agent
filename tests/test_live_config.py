import pytest

from app.models.live_config import (
    LiveConfigurationError,
    load_live_rag_settings,
)


def test_missing_live_url_means_not_configured() -> None:
    settings = load_live_rag_settings({})

    assert settings.configured is False
    assert settings.base_url is None
    assert settings.timeout_seconds == 35.0


def test_blank_live_url_also_means_not_configured() -> None:
    settings = load_live_rag_settings(
        {"AGENT_RAG_BASE_URL": "   "}
    )

    assert settings.configured is False
    assert settings.base_url is None


def test_valid_live_configuration_is_parsed() -> None:
    settings = load_live_rag_settings(
        {
            "AGENT_RAG_BASE_URL": "http://127.0.0.1:8000",
            "AGENT_RAG_TIMEOUT_SECONDS": "12.5",
        }
    )

    assert settings.configured is True
    assert str(settings.base_url) == "http://127.0.0.1:8000/"
    assert settings.timeout_seconds == 12.5


@pytest.mark.parametrize(
    "environment",
    [
        {"AGENT_RAG_BASE_URL": "not-a-url"},
        {"AGENT_RAG_TIMEOUT_SECONDS": "0"},
        {"AGENT_RAG_TIMEOUT_SECONDS": "not-a-number"},
    ],
)
def test_invalid_live_configuration_fails_closed(
    environment: dict[str, str],
) -> None:
    with pytest.raises(
        LiveConfigurationError,
        match="Live RAG配置非法",
    ):
        load_live_rag_settings(environment)
