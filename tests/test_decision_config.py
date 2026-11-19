from pathlib import Path

import pytest

from app.models.decision_config import (
    DecisionConfigurationError,
    load_decision_model_settings,
)


def test_missing_api_key_means_decision_model_not_configured() -> None:
    settings = load_decision_model_settings({})

    assert settings.configured is False
    assert settings.base_url is None
    assert settings.reasoning_effort is None
    assert settings.model == "gpt-4.1-mini"
    assert settings.material_review_model == "gpt-4.1-mini"


def test_model_settings_strip_secret_without_exposing_it() -> None:
    settings = load_decision_model_settings(
        {
            "OPENAI_API_KEY": "  secret-test-key  ",
            "AGENT_DECISION_BASE_URL": " https://api.deepseek.com ",
            "AGENT_DECISION_MODEL": " test-model ",
            "AGENT_MATERIAL_REVIEW_MODEL": " review-model ",
            "AGENT_DECISION_REASONING_EFFORT": " NONE ",
            "AGENT_DECISION_TIMEOUT_SECONDS": "12.5",
        }
    )

    assert settings.configured is True
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "secret-test-key"
    assert str(settings.base_url) == "https://api.deepseek.com/"
    assert settings.model == "test-model"
    assert settings.material_review_model == "review-model"
    assert settings.reasoning_effort == "none"
    assert "secret-test-key" not in repr(settings)


def test_shared_rag_model_environment_is_loaded_without_copying_secret(
    tmp_path: Path,
) -> None:
    shared_env = tmp_path / "shared.env"
    shared_env.write_text(
        "LLM_API_KEY=shared-secret\n"
        "LLM_BASE_URL=https://api.deepseek.com\n"
        "LLM_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )

    settings = load_decision_model_settings(
        {
            "AGENT_SHARED_MODEL_ENV_FILE": str(shared_env),
            "AGENT_MATERIAL_REVIEW_MODEL": "deepseek-flash",
        }
    )

    assert settings.configured is True
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "shared-secret"
    assert str(settings.base_url) == "https://api.deepseek.com/"
    assert settings.model == "deepseek-chat"
    assert settings.material_review_model == "deepseek-flash"
    assert "shared-secret" not in repr(settings)


def test_explicit_agent_model_config_overrides_shared_environment(
    tmp_path: Path,
) -> None:
    shared_env = tmp_path / "shared.env"
    shared_env.write_text(
        "LLM_API_KEY=shared-secret\n"
        "LLM_MODEL=shared-model\n",
        encoding="utf-8",
    )

    settings = load_decision_model_settings(
        {
            "AGENT_SHARED_MODEL_ENV_FILE": str(shared_env),
            "OPENAI_API_KEY": "agent-secret",
            "AGENT_DECISION_MODEL": "agent-model",
            "AGENT_MATERIAL_REVIEW_MODEL": "review-model",
        }
    )

    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "agent-secret"
    assert settings.model == "agent-model"
    assert settings.material_review_model == "review-model"


def test_missing_shared_environment_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(DecisionConfigurationError, match="不存在"):
        load_decision_model_settings(
            {
                "AGENT_SHARED_MODEL_ENV_FILE": str(tmp_path / "missing.env"),
            }
        )


@pytest.mark.parametrize(
    "environment",
    [
        {"AGENT_DECISION_MODEL": "   "},
        {"AGENT_DECISION_TIMEOUT_SECONDS": "0"},
        {"AGENT_DECISION_TIMEOUT_SECONDS": "invalid"},
        {"AGENT_DECISION_BASE_URL": "not-a-url"},
        {"AGENT_DECISION_REASONING_EFFORT": "medium"},
    ],
)
def test_invalid_model_configuration_fails_closed(
    environment: dict[str, str],
) -> None:
    with pytest.raises(DecisionConfigurationError):
        load_decision_model_settings(environment)
