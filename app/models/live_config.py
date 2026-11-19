"""Live RAG连接的环境配置契约。"""

from collections.abc import Mapping
from os import environ

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
)


class LiveConfigurationError(RuntimeError):
    """Live RAG环境变量存在非法值。"""


class LiveRagSettings(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    base_url: HttpUrl | None = None
    timeout_seconds: float = Field(
        default=35.0,
        gt=0,
        le=120,
    )

    @property
    def configured(self) -> bool:
        return self.base_url is not None


def load_live_rag_settings(
    environment: Mapping[str, str] | None = None,
) -> LiveRagSettings:
    """从环境变量加载Live RAG配置。

    配置规则：
    - AGENT_RAG_BASE_URL缺失或空白时表示Live未配置；
    - 超时默认35秒；
    - 非法值转换为LiveConfigurationError；
    - 不得因为非法配置而回退Demo。
    """

    source = (
        environ
        if environment is None
        else environment
    )

    raw_base_url = source.get(
        "AGENT_RAG_BASE_URL"
    )
    base_url = (
        raw_base_url.strip()
        if raw_base_url
        and raw_base_url.strip()
        else None
    )

    timeout_seconds = source.get(
        "AGENT_RAG_TIMEOUT_SECONDS",
        "35",
    )

    try:
        return LiveRagSettings(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    except ValidationError as error:
        raise LiveConfigurationError(
            "Live RAG配置非法"
        ) from error
