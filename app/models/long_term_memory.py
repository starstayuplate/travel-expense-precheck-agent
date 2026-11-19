"""经过用户确认的长期稳定信息契约。"""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


MemoryCategory = Literal["user_preference", "confirmed_user_fact"]


class ConfirmedMemoryWrite(BaseModel):
    """长期记忆写入请求；confirmed不是可省略的默认同意。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    owner_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    category: MemoryCategory
    value: str = Field(min_length=1, max_length=500)
    source_type: Literal["user_confirmation"]
    source_session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    confirmed: Literal[True]
    ttl_seconds: int = Field(ge=60, le=31_536_000)


class LongTermMemoryRecord(BaseModel):
    """可追溯来源、会过期、可显式删除的长期记忆。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    memory_id: str = Field(
        min_length=32,
        max_length=32,
        pattern=r"^[0-9a-f]{32}$",
    )
    owner_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    category: MemoryCategory
    value: str = Field(min_length=1, max_length=500)
    source_type: Literal["user_confirmation"]
    source_session_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    created_at: datetime
    expires_at: datetime

    @model_validator(mode="after")
    def validate_lifetime(self) -> Self:
        if self.created_at.tzinfo is None or self.expires_at.tzinfo is None:
            raise ValueError("长期记忆时间必须包含时区")
        if self.expires_at <= self.created_at:
            raise ValueError("长期记忆过期时间必须晚于创建时间")
        return self
