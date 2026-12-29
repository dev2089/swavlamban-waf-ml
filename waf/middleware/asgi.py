"""Drop-in pure ASGI 3.0 middleware for Swavlamban WAF-ML (inbound + outbound DLP)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import json
import time
from typing import Any, Awaitable, Callable, Iterable
import uuid

from waf.core.config import WAFConfig
from waf.core.models import Decision, RequestEnvelope
from waf.edge.pipeline import EdgeWAF

ASGIApp = Callable[[dict[str, Any], Callable[[], Awaitable[dict[str, Any]]], Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[None]]

_VALID_MODES = frozenset({"enforce", "monitor"})


def _normalize_trusted_proxies(proxies: Iterable[str]) -> frozenset[str]:
    normalized: set[str] = set()
    for item in proxies:
        token = item.strip()
        if not token:
            continue
        if token == "*":
            raise ValueError("wildcard '*' is forbidden in trusted_proxies")
        ipaddress.ip_address(token)
        normalized.add(token)
    return frozenset(normalized)


def _valid_ip(candidate: str) -> str | None:
    try:
        return str(ipaddress.ip_address(candidate.strip()))
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class ASGIMiddlewareConfig:
    """Configuration for SwavlambanASGIMiddleware."""

    mode: str = "enforce"
    inspect_outbound: bool = True
    outbound_dlp_threshold: float = 0.5
    max_body_bytes: int = 65_536
    max_response_bytes: int = 262_144
    exclude_paths: tuple[str, ...] = ("/health", "/healthz")
    trusted_proxies: tuple[str, ...] = ()
    fail_open: bool = False
    add_headers: bool = True

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {self.mode!r}")
        if not 0.0 <= self.outbound_dlp_threshold <= 1.0:
            raise ValueError("outbound_dlp_threshold must be in [0, 1]")
        if self.max_body_bytes < 0 or self.max_response_bytes < 0:
            raise ValueError("max_body_bytes and max_response_bytes must be non-negative")
        _normalize_trusted_proxies(self.trusted_proxies)


class SwavlambanASGIMiddleware:
    """Pure ASGI 3.0 middleware integrating EdgeWAF inbound and outbound DLP inspection."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        waf: EdgeWAF | None = None,
        waf_config: WAFConfig | None = None,
        config: ASGIMiddlewareConfig | None = None,
    ) -> None:
        self.app = app
        self.waf = waf or EdgeWAF(waf_config or WAFConfig())
        self.config = config or ASGIMiddlewareConfig()
        self._trusted_proxies = _normalize_trusted_proxies(self.config.trusted_proxies)
        self._exclude_paths = frozenset(self.config.exclude_paths)

    def _extract_source_ip(self, scope: dict[str, Any], headers: dict[str, str]) -> str:
        client = scope.get("client")
        remote = str(client[0]) if client and client[0] else "0.0.0.0"
        if remote not in self._trusted_proxies:
            return remote
        for header_name in ("x-waf-source-ip", "x-forwarded-for"):
            raw_val = headers.get(header_name, "")
            if not raw_val:
                continue
            first_hop = raw_val.split(",")[0].strip()
            parsed = _valid_ip(first_hop)
            if parsed is not None:
                return parsed
        return remote

    @staticmethod
    async def _send_json(
        send: Callable[[dict[str, Any]], Awaitable[None]],
        status: int,
        payload: dict[str, Any],
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
        ]
        if extra_headers:
            headers.extend(extra_headers)
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "/")
        if path in self._exclude_paths:
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers") or ()
        headers_lower: dict[str, str] = {}
        headers_orig: dict[str, str] = {}
        for k_bytes, v_bytes in raw_headers:
            k = k_bytes.decode("latin-1")
            v = v_bytes.decode("latin-1")
            headers_lower[k.lower()] = v
            headers_orig[k] = v

        request_id = uuid.uuid4().hex[:16]
        method = str(scope.get("method") or "GET").upper()
        scheme = str(scope.get("scheme") or "http")
        host = headers_lower.get("host", "localhost")
        query = (scope.get("query_string") or b"").decode("latin-1")
        source_ip = self._extract_source_ip(scope, headers_lower)

        chunks: list[bytes] = []
        total_bytes = 0
        more_body = True
        while more_body:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
                total_bytes += len(chunk)
            more_body = bool(message.get("more_body", False))
            if total_bytes > self.config.max_body_bytes and more_body:
                break

        full_body = b"".join(chunks)
        inspect_body = full_body[: self.config.max_body_bytes]

        envelope = RequestEnvelope(
            request_id=request_id,
            method=method,
            scheme=scheme,
            host=host,
            path=path,
            query=query,
            headers=headers_orig,
            body=inspect_body,
            source_ip=source_ip,
            timestamp=time.time(),
        )

        try:
            decision_result = await asyncio.to_thread(self.waf.analyze, envelope)
        except Exception:
            if not self.config.fail_open:
                await self._send_json(
                    send,
                    503,
                    {"error": "waf_inspection_unavailable", "request_id": request_id},
                    [(b"x-waf-request-id", request_id.encode("ascii"))],
                )
                return
            decision_result = None

        waf_headers: list[tuple[bytes, bytes]] = []
        if decision_result is not None and self.config.add_headers:
            waf_headers.append((b"x-waf-decision", decision_result.decision.value.encode("ascii")))
            waf_headers.append((b"x-waf-request-id", request_id.encode("ascii")))
            if decision_result.rule_ids:
                waf_headers.append((b"x-waf-rule-ids", ",".join(decision_result.rule_ids).encode("ascii")))

        if (
            decision_result is not None
            and decision_result.decision is Decision.BLOCK
            and self.config.mode == "enforce"
        ):
            await self._send_json(
                send,
                403,
                {
                    "error": "request_blocked_by_waf",
                    "decision": decision_result.decision.value,
                    "risk_score": round(decision_result.risk_score, 4),
                    "rule_ids": list(decision_result.rule_ids),
                    "request_id": request_id,
                },
                waf_headers,
            )
            return

        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": more_body}
            return await receive()

        if not self.config.inspect_outbound:
            async def passthrough_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start" and waf_headers:
                    existing = list(message.get("headers") or ())
                    message = {**message, "headers": existing + waf_headers}
                await send(message)

            await self.app(scope, replay_receive, passthrough_send)
            return

        response_start: dict[str, Any] | None = None
        response_chunks: list[bytes] = []
        response_len = 0

        async def capture_send(message: dict[str, Any]) -> None:
            nonlocal response_start, response_len
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                response_start = dict(message)
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if chunk:
                    response_chunks.append(chunk)
                    response_len += len(chunk)

        await self.app(scope, replay_receive, capture_send)

        if response_start is None:
            return

        resp_status = int(response_start.get("status", 200))
        resp_headers_raw = list(response_start.get("headers") or ())
        resp_headers_dict = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in resp_headers_raw
        }
        resp_body = b"".join(response_chunks)

        try:
            outbound_sig = await asyncio.to_thread(
                self.waf.inspect_response,
                resp_status,
                resp_headers_dict,
                resp_body[: self.config.max_response_bytes],
            )
        except Exception:
            if not self.config.fail_open:
                await self._send_json(
                    send,
                    503,
                    {"error": "outbound_dlp_unavailable", "request_id": request_id},
                    [(b"x-waf-request-id", request_id.encode("ascii"))],
                )
                return
            outbound_sig = None

        if (
            outbound_sig is not None
            and outbound_sig.score >= self.config.outbound_dlp_threshold
            and self.config.mode == "enforce"
        ):
            dlp_headers = [
                (b"x-waf-decision", b"block"),
                (b"x-waf-outbound-dlp", b"blocked"),
                (b"x-waf-request-id", request_id.encode("ascii")),
            ]
            await self._send_json(
                send,
                502,
                {
                    "error": "outbound_dlp_blocked",
                    "decision": "block",
                    "outbound_risk_score": round(outbound_sig.score, 4),
                    "request_id": request_id,
                },
                dlp_headers,
            )
            return

        if waf_headers:
            resp_headers_raw.extend(waf_headers)
        if outbound_sig is not None and self.config.add_headers:
            dlp_state = b"alert" if outbound_sig.score >= self.config.outbound_dlp_threshold else b"allow"
            resp_headers_raw.append((b"x-waf-outbound-dlp", dlp_state))

        await send({"type": "http.response.start", "status": resp_status, "headers": resp_headers_raw})
        await send({"type": "http.response.body", "body": resp_body, "more_body": False})
