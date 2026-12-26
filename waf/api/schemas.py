"""Pydantic request schemas and input bounds for the Swavlamban WAF production API."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

_MAX_HEADERS = 128
_MAX_HEADER_KEY = 256
_MAX_HEADER_VAL = 8192


def validate_headers_dict(value: dict[str, str]) -> dict[str, str]:
    if len(value) > _MAX_HEADERS:
        raise ValueError(f"too many headers (max {_MAX_HEADERS})")
    for k, v in value.items():
        if len(k) > _MAX_HEADER_KEY or len(v) > _MAX_HEADER_VAL:
            raise ValueError("header key or value exceeds configured length limit")
    return value


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: str = Field(min_length=1, max_length=16)
    uri: str = Field(min_length=1, max_length=8192)
    source_ip: str | None = Field(default=None, max_length=128)
    headers: dict[str, str] = Field(default_factory=dict)
    query: str = Field(default="", max_length=16_384)
    body: str = Field(default="", max_length=1_048_576)

    @field_validator("headers")
    @classmethod
    def check_headers(cls, v: dict[str, str]) -> dict[str, str]:
        return validate_headers_dict(v)


class OutboundInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: int = Field(default=200, ge=100, le=599)
    headers: dict[str, str] = Field(default_factory=dict)
    body: str = Field(default="", max_length=1_048_576)

    @field_validator("headers")
    @classmethod
    def check_headers(cls, v: dict[str, str]) -> dict[str, str]:
        return validate_headers_dict(v)


class RuleApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approver: str | None = Field(default=None, min_length=1, max_length=128)
