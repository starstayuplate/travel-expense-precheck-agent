"""真实模型决策服务的环境配置契约。"""

from collections.abc import Mapping
from os import environ
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    ValidationError,
)


class DecisionConfigurationError(RuntimeError):
    """模型决策环境变量存在非法值。"""


class DecisionModelSettings(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    api_key: SecretStr | None = None
    base_url: HttpUrl | None = None
    reasoning_effort: Literal[
        "none",
        "low",
        "high",
        "max",
    ] | None = None
    model: str = Field(
        default="gpt-4.1-mini",
        min_length=1,
        max_length=128,
    )
    material_review_model: str = Field(
        default="gpt-4.1-mini",
        min_length=1,
        max_length=128,
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=120,
    )

    @property
    def configured(self) -> bool:
        return self.api_key is not None


def load_decision_model_settings(
    environment: Mapping[str, str] | None = None,
) -> DecisionModelSettings:
    """加载模型密钥、模型名和单次决策超时。"""

    source = environ if environment is None else environment
    shared = _load_shared_model_environment(source)
    raw_api_key = _first_nonblank(
        source.get("OPENAI_API_KEY"),
        source.get("LLM_API_KEY"),
        shared.get("OPENAI_API_KEY"),
        shared.get("LLM_API_KEY"),
    )
    api_key = (
        raw_api_key.strip()
        if raw_api_key and raw_api_key.strip()
        else None
    )
    raw_base_url = _first_nonblank(
        source.get("AGENT_DECISION_BASE_URL"),
        source.get("LLM_BASE_URL"),
        shared.get("AGENT_DECISION_BASE_URL"),
        shared.get("LLM_BASE_URL"),
    )
    base_url = (
        raw_base_url.strip()
        if raw_base_url and raw_base_url.strip()
        else None
    )
    raw_reasoning_effort = source.get(
        "AGENT_DECISION_REASONING_EFFORT"
    )
    reasoning_effort = (
        raw_reasoning_effort.strip().lower()
        if raw_reasoning_effort
        and raw_reasoning_effort.strip()
        else None
    )

    try:
        decision_model = _first_present(
            source.get("AGENT_DECISION_MODEL"),
            source.get("LLM_MODEL"),
            shared.get("AGENT_DECISION_MODEL"),
            shared.get("LLM_MODEL"),
            "gpt-4.1-mini",
        )
        material_review_model = _first_present(
            source.get("AGENT_MATERIAL_REVIEW_MODEL"),
            source.get("LLM_MATERIAL_REVIEW_MODEL"),
            shared.get("AGENT_MATERIAL_REVIEW_MODEL"),
            shared.get("LLM_MATERIAL_REVIEW_MODEL"),
            decision_model,
        )
        return DecisionModelSettings(
            api_key=api_key,
            base_url=base_url,
            reasoning_effort=reasoning_effort,
            model=decision_model,
            material_review_model=material_review_model,
            timeout_seconds=source.get(
                "AGENT_DECISION_TIMEOUT_SECONDS",
                "30",
            ),
        )
    except ValidationError as error:
        raise DecisionConfigurationError(
            "模型决策配置非法"
        ) from error


def _load_shared_model_environment(
    source: Mapping[str, str],
) -> dict[str, str]:
    raw_path = source.get("AGENT_SHARED_MODEL_ENV_FILE")
    if raw_path is None or not raw_path.strip():
        return {}
    path = Path(raw_path.strip()).expanduser()
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parents[2]
        path = project_root / path
    path = path.resolve()
    if not path.is_file():
        raise DecisionConfigurationError("共享模型配置文件不存在")
    try:
        values = dotenv_values(path)
    except OSError as error:
        raise DecisionConfigurationError("共享模型配置文件无法读取") from error
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, str)
    }


def _first_nonblank(*values: str | None) -> str | None:
    return next(
        (
            value.strip()
            for value in values
            if value is not None and value.strip()
        ),
        None,
    )


def _first_present(*values: str | None) -> str:
    return next(value for value in values if value is not None)
