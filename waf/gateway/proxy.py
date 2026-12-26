"""Real HTTP reverse-proxy seam for the ML-integrated WAF.

The gateway performs the security decision before forwarding an allowed request to
an upstream application, then inspects the outbound response before returning it
back to the client. It is deliberately independent from Supabase so the request
path has no synchronous database dependency.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import ipaddress
import logging
import os
import time
from typing import Deque
import uuid

import aiohttp
from aiohttp import ClientSession, ClientTimeout, web

from waf.core.config import WAFConfig
from waf.core.models import Decision, RequestEnvelope
from waf.edge.pipeline import EdgeWAF
from waf.storage.production import MemorySecurityStore

logger = logging.getLogger("swavlamban.waf.gateway")

_STATIC_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
})


def _parse_trusted_networks(raw: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        if token == "*":
            raise ValueError("wildcard '*' is forbidden in WAF_TRUSTED_PROXIES")
        networks.append(ipaddress.ip_network(token, strict=False))
    return tuple(networks)


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    upstream_url: str = "http://127.0.0.1:9000"
    listen_host: str = "127.0.0.1"
    listen_port: int = 18081
    request_timeout_seconds: float = 10.0
    max_body_bytes: int = 1_048_576
    max_response_bytes: int = 10_485_760
    rate_limit_per_minute: int = 120
    trusted_proxies: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = field(
        default_factory=lambda: _parse_trusted_networks("127.0.0.1,::1")
    )
    outbound_action: str = "block"
    outbound_block_threshold: float = 0.90

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "GatewayConfig":
        e = os.environ if env is None else env
        upstream = e.get("WAF_UPSTREAM_URL", "http://127.0.0.1:9000").rstrip("/")
        if not upstream.startswith(("http://", "https://")):
            raise ValueError("WAF_UPSTREAM_URL must use http:// or https://")
        outbound_action = e.get("WAF_OUTBOUND_ACTION", "block").strip().lower()
        if outbound_action not in {"block", "alert"}:
            raise ValueError("WAF_OUTBOUND_ACTION must be 'block' or 'alert'")
        values = {
            "upstream_url": upstream,
            "listen_host": e.get("WAF_GATEWAY_HOST", "127.0.0.1"),
            "listen_port": int(e.get("WAF_GATEWAY_PORT", "18081")),
            "request_timeout_seconds": float(e.get("WAF_REQUEST_TIMEOUT_SECONDS", "10.0")),
            "max_body_bytes": int(e.get("WAF_MAX_BODY_BYTES", "1048576")),
            "max_response_bytes": int(e.get("WAF_MAX_RESPONSE_BYTES", "10485760")),
            "rate_limit_per_minute": int(e.get("WAF_RATE_LIMIT_PER_MINUTE", "120")),
            "trusted_proxies": _parse_trusted_networks(e.get("WAF_TRUSTED_PROXIES", "127.0.0.1,::1")),
            "outbound_action": outbound_action,
            "outbound_block_threshold": float(e.get("WAF_OUTBOUND_BLOCK_THRESHOLD", "0.90")),
        }
        if not 1 <= values["listen_port"] <= 65535:
            raise ValueError("WAF_GATEWAY_PORT must be in [1, 65535]")
        if values["request_timeout_seconds"] <= 0:
            raise ValueError("WAF_REQUEST_TIMEOUT_SECONDS must be positive")
        if values["max_body_bytes"] <= 0 or values["max_response_bytes"] <= 0:
            raise ValueError("body/response size limits must be positive")
        if values["rate_limit_per_minute"] < 1:
            raise ValueError("WAF_RATE_LIMIT_PER_MINUTE must be positive")
        return cls(**values)


@dataclass(slots=True)
class _RateLimiter:
    limit: int
    window_seconds: float = 60.0
    max_buckets: int = 4096
    buckets: OrderedDict[str, Deque[float]] = field(default_factory=OrderedDict)

    def allow(self, key: str, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        q = self.buckets.get(key)
        if q is None:
            q = deque()
            self.buckets[key] = q
        else:
            self.buckets.move_to_end(key)
        cutoff = current - self.window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(current)
        while len(self.buckets) > self.max_buckets:
            self.buckets.popitem(last=False)
        return True


def _strip_hop_by_hop(headers: dict[str, str] | aiohttp.CIMultiDictProxy) -> dict[str, str]:
    dynamic_hop: set[str] = set()
    for k, v in headers.items():
        if k.lower() == "connection":
            for token in v.split(","):
                cleaned = token.strip().lower()
                if cleaned:
                    dynamic_hop.add(cleaned)
    blocked = _STATIC_HOP_BY_HOP | dynamic_hop
    return {k: v for k, v in headers.items() if k.lower() not in blocked}


class WAFGateway:
    """Inspect, decide, forward only allowed traffic, then inspect outbound responses."""

    def __init__(self, waf: EdgeWAF, config: GatewayConfig | None = None) -> None:
        self.waf = waf
        self.config = config or GatewayConfig.from_env()
        self.store = MemorySecurityStore()
        self._rate = _RateLimiter(self.config.rate_limit_per_minute)
        self._session: ClientSession | None = None

    async def startup(self, app: web.Application) -> None:
        self._session = ClientSession(timeout=ClientTimeout(total=self.config.request_timeout_seconds))

    async def cleanup(self, app: web.Application) -> None:
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:
                logger.exception("Error closing gateway HTTP session during cleanup")
            finally:
                self._session = None

    def _is_trusted_proxy(self, remote: str) -> bool:
        try:
            ip = ipaddress.ip_address(remote)
        except ValueError:
            return False
        return any(ip in net for net in self.config.trusted_proxies)

    def _source_ip(self, request: web.Request) -> str:
        remote = request.remote or "unknown"
        forwarded = request.headers.get("X-WAF-Source-IP")
        if forwarded and self._is_trusted_proxy(remote):
            candidate = forwarded.strip()
            try:
                return str(ipaddress.ip_address(candidate))
            except ValueError:
                logger.warning("Ignoring malformed X-WAF-Source-IP header from trusted proxy %s", remote)
        return remote

    @staticmethod
    def _request_id(request: web.Request) -> str:
        supplied = request.headers.get("X-Request-ID", "")
        if supplied and 8 <= len(supplied) <= 128 and all(c.isalnum() or c in "._:-" for c in supplied):
            return supplied
        return str(uuid.uuid4())

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({
            "status": "healthy",
            "service": "swavlamban-waf-gateway",
            "upstream_configured": bool(self.config.upstream_url),
            "rate_limit_per_minute": self.config.rate_limit_per_minute,
            "outbound_action": self.config.outbound_action,
        })

    async def handle(self, request: web.Request) -> web.StreamResponse:
        source_ip = self._source_ip(request)
        if not self._rate.allow(source_ip):
            return web.json_response({"error": "rate limit exceeded"}, status=429)

        raw_qs = request.rel_url.raw_path_qs
        if raw_qs.startswith("//") or "\\" in raw_qs or "\r" in raw_qs or "\n" in raw_qs:
            return web.json_response({"error": "malformed request target"}, status=400)

        try:
            body = await request.content.read(self.config.max_body_bytes + 1)
        except (aiohttp.ClientConnectionResetError, ConnectionResetError):
            return web.json_response({"error": "client disconnected"}, status=499)

        if len(body) > self.config.max_body_bytes:
            return web.json_response({"error": "request body exceeds configured limit"}, status=413)

        rid = self._request_id(request)
        envelope = RequestEnvelope(
            request_id=rid,
            method=request.method.upper(),
            scheme=request.headers.get("X-Forwarded-Proto", request.scheme),
            host=request.headers.get("Host", "localhost"),
            path=request.rel_url.path,
            query=request.rel_url.query_string,
            headers=dict(request.headers),
            body=body,
            source_ip=source_ip,
            timestamp=time.time(),
        )
        try:
            result = await asyncio.to_thread(self.waf.analyze, envelope)
        except ValueError:
            return web.json_response({"error": "invalid security input", "request_id": rid}, status=400)

        safe_summary = {
            "threat_detected": result.decision is not Decision.ALLOW,
            "threat_type": "WAF_DECISION",
            "severity": "high" if result.decision is Decision.BLOCK else "low",
            "risk_score": result.risk_score,
            "blocked": result.decision is Decision.BLOCK,
        }
        try:
            # Privacy boundary: pass path only (never raw query string)
            self.store.record_decision(
                request_id=rid,
                source_ip=source_ip,
                method=request.method,
                uri=request.rel_url.path,
                result=safe_summary,
            )
        except Exception:
            logger.exception("Failed to record gateway decision for request %s", rid)

        if result.decision is Decision.BLOCK:
            return web.json_response({
                "request_id": rid,
                "decision": "block",
                "blocked": True,
                "risk_score": result.risk_score,
                "reasons": list(result.reasons),
                "rule_ids": list(result.rule_ids),
                "evidence": {
                    "schema_version": result.evidence.schema_version if result.evidence else None,
                    "explanation": result.evidence.explanation if result.evidence else None,
                    "privacy": dict(result.evidence.privacy) if result.evidence else {},
                },
            }, status=403, headers={"X-Swavalamban-WAF-Decision": "block", "X-Swavalamban-WAF-Request-ID": rid})

        if self._session is None:
            return web.json_response({"error": "gateway not ready"}, status=503)

        target = self.config.upstream_url.rstrip("/") + (raw_qs if raw_qs.startswith("/") else "/" + raw_qs)
        forwarded_headers = _strip_hop_by_hop(request.headers)
        forwarded_headers["X-Swavalamban-WAF-Decision"] = result.decision.value
        forwarded_headers["X-Swavalamban-WAF-Risk"] = f"{result.risk_score:.6f}"
        forwarded_headers["X-Swavalamban-WAF-Request-ID"] = rid
        forwarded_headers["X-WAF-Source-IP"] = source_ip

        try:
            async with self._session.request(request.method, target, data=body, headers=forwarded_headers) as upstream:
                payload = await upstream.content.read(self.config.max_response_bytes + 1)
                upstream_status = upstream.status
                upstream_headers = dict(upstream.headers)
        except asyncio.TimeoutError:
            return web.json_response({"error": "upstream timeout", "request_id": rid}, status=504)
        except (aiohttp.ClientError, OSError):
            logger.exception("Upstream request failed for request %s", rid)
            return web.json_response({"error": "upstream unavailable", "request_id": rid}, status=502)

        if len(payload) > self.config.max_response_bytes:
            return web.json_response({"error": "upstream response exceeds configured limit", "request_id": rid}, status=502)

        try:
            outbound = await asyncio.to_thread(self.waf.inspect_response, upstream_status, upstream_headers, payload)
        except Exception:
            logger.exception("Outbound inspection error for request %s", rid)
            return web.json_response({"error": "outbound inspection failure", "request_id": rid}, status=502)

        outbound_blocked = self.config.outbound_action == "block" and bool(outbound.reasons) and outbound.score >= self.config.outbound_block_threshold
        outbound_decision = "block" if outbound_blocked else ("alert" if outbound.score >= 0.5 else "allow")

        if outbound_blocked:
            return web.json_response(
                {
                    "request_id": rid,
                    "decision": "block",
                    "blocked": True,
                    "direction": "outbound",
                    "outbound_risk_score": outbound.score,
                    "reasons": list(outbound.reasons),
                },
                status=502,
                headers={
                    "X-Swavalamban-WAF-Decision": result.decision.value,
                    "X-Swavalamban-WAF-Request-ID": rid,
                    "X-Swavalamban-WAF-Outbound-Risk": f"{outbound.score:.6f}",
                    "X-Swavalamban-WAF-Outbound-Decision": "block",
                    "X-Swavalamban-WAF-Outbound-Detector": outbound.detector,
                },
            )

        response_headers = _strip_hop_by_hop(upstream_headers)
        response_headers.update({
            "X-Swavalamban-WAF-Decision": result.decision.value,
            "X-Swavalamban-WAF-Risk": f"{result.risk_score:.6f}",
            "X-Swavalamban-WAF-Request-ID": rid,
            "X-Swavalamban-WAF-Outbound-Risk": f"{outbound.score:.6f}",
            "X-Swavalamban-WAF-Outbound-Decision": outbound_decision,
            "X-Swavalamban-WAF-Outbound-Detector": outbound.detector,
        })
        return web.Response(status=upstream_status, body=payload, headers=response_headers)


def create_gateway_app(*, env: dict[str, str] | None = None) -> web.Application:
    source = os.environ if env is None else env
    waf = EdgeWAF(WAFConfig.from_env(source))
    gateway = WAFGateway(waf, GatewayConfig.from_env(source))
    app = web.Application(client_max_size=gateway.config.max_body_bytes)
    app.router.add_get("/__waf_health", gateway.health)
    app.router.add_route("*", "/{path_info:.*}", gateway.handle)
    app.on_startup.append(gateway.startup)
    app.on_cleanup.append(gateway.cleanup)
    return app


if __name__ == "__main__":
    app = create_gateway_app()
    config = GatewayConfig.from_env()
    web.run_app(app, host=config.listen_host, port=config.listen_port)
