"""Shared auth/RBAC dependencies and request helpers for Swavlamban WAF API routers."""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Callable
import uuid

from fastapi import Depends, Header, HTTPException, Request

from waf.api.schemas import AnalyzeRequest
from waf.core.models import RequestEnvelope
from waf.security.production_security import AuthError, SecurityConfig, authorize, parse_bearer_token

logger = logging.getLogger("swavlamban.waf.api")


def request_id(value: str | None) -> str:
    if value and 8 <= len(value) <= 128 and all(c.isalnum() or c in ".:_-" for c in value):
        return value
    return str(uuid.uuid4())


def safe_path(uri: str) -> str:
    return uri.split("?", 1)[0][:256]


def source_fingerprint(source_ip: str | None) -> str:
    if not source_ip:
        return "anon"
    return "ip-" + hashlib.sha256(source_ip.encode("utf-8")).hexdigest()[:10]


def build_envelope(payload: AnalyzeRequest, request: Request, rid: str, body_bytes: bytes) -> RequestEnvelope:
    return RequestEnvelope(
        rid,
        payload.method.upper(),
        request.url.scheme,
        request.url.hostname or "localhost",
        payload.uri,
        payload.query,
        payload.headers,
        body_bytes,
        payload.source_ip,
        time.time(),
    )


def make_auth_dependencies(security: SecurityConfig) -> tuple[Callable[..., dict[str, Any]], Callable[[str], Callable[..., dict[str, Any]]]]:
    def principal(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        try:
            return parse_bearer_token(
                authorization or "",
                secret=security.auth_secret,
                issuer=security.issuer,
                audience=security.audience,
                clock_skew_seconds=security.clock_skew_seconds,
            )
        except AuthError as exc:
            raise HTTPException(status_code=401, detail="authentication required") from exc

    def require(permission: str):
        def dependency(claims: dict[str, Any] = Depends(principal)) -> dict[str, Any]:
            try:
                authorize(claims, permission)
                return claims
            except AuthError as exc:
                raise HTTPException(status_code=403, detail="forbidden") from exc

        return dependency

    return principal, require


def safe_enqueue_audit(telemetry: Any, *, actor: str, action: str, target: str, outcome: str, rid: str) -> None:
    try:
        telemetry.enqueue_audit(actor=actor, action=action, target=target, outcome=outcome, request_id=rid)
    except Exception:
        logger.exception("Failed to enqueue audit event action=%s target=%s", action, target)
