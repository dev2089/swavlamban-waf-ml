"""Production FastAPI factory for the Swavlamban WAF edge, real-time WebSocket SOC hub, and security controls."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from waf.api.deps import (
    build_envelope,
    make_auth_dependencies,
    request_id,
    safe_enqueue_audit,
    safe_path,
    source_fingerprint,
)
from waf.api.routes_realtime import build_realtime_router
from waf.api.routes_rules import build_rules_router
from waf.api.schemas import AnalyzeRequest, OutboundInspectRequest, RuleApproval
from waf.api.ws_hub import LiveBroadcastHub
from waf.core.config import WAFConfig
from waf.core.models import Decision
from waf.edge.pipeline import EdgeWAF
from waf.security.production_security import SecurityConfig, security_headers, validate_production_config
from waf.storage.async_telemetry import AsyncTelemetryDispatcher
from waf.storage.production import MemorySecurityStore, SupabaseRESTStore
from waf.discovery import APIEndpointInventory, BOLAEnumerationDetector
from waf.telemetry import PROMETHEUS_CONTENT_TYPE, PrometheusMetricsRegistry

logger = logging.getLogger("swavlamban.waf.api")
_LiveBroadcastHub = LiveBroadcastHub
__all__ = ["AnalyzeRequest", "OutboundInspectRequest", "RuleApproval", "LiveBroadcastHub", "create_app"]


def _resolve_dashboard_dir(source: dict[str, str] | os._Environ[str]) -> str | None:
    candidates = [
        source.get("WAF_DASHBOARD_DIR", "").strip(),
        str(Path.cwd() / "dashboard"),
        str(Path(__file__).resolve().parents[2] / "dashboard"),
    ]
    for candidate in candidates:
        if candidate and os.path.isdir(candidate):
            return candidate
    return None


def create_app(*, env: dict[str, str] | None = None) -> FastAPI:
    source = os.environ if env is None else env
    security = SecurityConfig.from_env(source)
    is_prod = security.environment in {"production", "prod"}
    findings = validate_production_config(security)
    if is_prod and findings:
        raise RuntimeError("production security configuration rejected: " + "; ".join(findings))

    try:
        queue_size = int(source.get("WAF_TELEMETRY_QUEUE", "256"))
    except ValueError as exc:
        raise ValueError("WAF_TELEMETRY_QUEUE must be a positive integer") from exc
    if queue_size <= 0:
        raise ValueError("WAF_TELEMETRY_QUEUE must be positive")

    waf = EdgeWAF(WAFConfig.from_env(source))
    store: Any = (
        SupabaseRESTStore(security.supabase_url, security.supabase_service_role_key)
        if is_prod
        else MemorySecurityStore()
    )
    telemetry = AsyncTelemetryDispatcher(store, max_queue=queue_size)
    live_hub = LiveBroadcastHub()
    raw_documented = source.get("WAF_DOCUMENTED_ROUTES", "").strip()
    documented_routes = (
        [
            tuple(part.strip().split(None, 1))
            for part in raw_documented.split(",")
            if len(part.strip().split(None, 1)) == 2
        ]
        if raw_documented
        else None
    )
    inventory = APIEndpointInventory(documented_routes=documented_routes)
    bola_detector = BOLAEnumerationDetector()
    bola_alerts_total = 0
    metrics = PrometheusMetricsRegistry()
    metrics.register_gauge(
        "swavlamban_waf_live_ws_clients",
        "Current number of connected WebSocket SOC clients.",
        lambda: float(live_hub.connected_count),
    )
    metrics.register_gauge(
        "swavlamban_waf_telemetry_queue_depth",
        "Current pending events in the async telemetry queue.",
        lambda: float(telemetry.stats().get("queue_size", 0)),
    )
    metrics.register_gauge(
        "swavlamban_waf_bola_alerts_total",
        "Total BOLA/IDOR enumeration signals detected since startup.",
        lambda: float(bola_alerts_total),
    )
    metrics.register_gauge(
        "swavlamban_waf_discovered_endpoints",
        "Current number of passively discovered API route templates.",
        lambda: float(inventory.count),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        live_hub.start()
        try:
            yield
        finally:
            await live_hub.close_all()
            telemetry.close(timeout=2.0)

    cors = list(security.allowed_origins)
    app = FastAPI(
        title="Swavlamban WAF ML API",
        version="1.0.6",
        docs_url=None if is_prod else "/docs",
        lifespan=lifespan,
    )
    if cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )

    app.state.waf = waf
    app.state.store = store
    app.state.telemetry = telemetry
    app.state.security = security
    app.state.live_hub = live_hub
    app.state.metrics = metrics
    app.state.inventory = inventory
    app.state.bola_detector = bola_detector

    dashboard_connect_src = "'self'" if is_prod else "'self' ws: wss:"
    dashboard_csp = (
        f"default-src 'self'; script-src 'self'; style-src 'self'; "
        f"connect-src {dashboard_connect_src}; frame-ancestors 'none'"
    )

    @app.middleware("http")
    async def harden_response(request: Request, call_next):
        response = await call_next(request)
        is_dashboard = request.url.path.startswith("/dashboard")
        for name, value in security_headers().items():
            if is_dashboard and name.lower() == "content-security-policy":
                response.headers.setdefault(name, dashboard_csp)
            else:
                response.headers.setdefault(name, value)
        response.headers.setdefault("X-Request-ID", request_id(request.headers.get("X-Request-ID")))
        return response

    principal, require = make_auth_dependencies(security)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": "swavlamban-waf-api",
            "pipeline_version": waf.config.pipeline_version,
            "security_config_valid": not findings,
            "telemetry": telemetry.stats(),
            "live_ws_clients": live_hub.connected_count,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(metrics.render_prometheus(), media_type=PROMETHEUS_CONTENT_TYPE)

    @app.get("/api/discovery/inventory")
    async def discovery_inventory(claims: dict[str, Any] = Depends(require("read:stats"))) -> dict[str, Any]:
        return inventory.snapshot()

    @app.get("/api/release")
    async def release(claims: dict[str, Any] = Depends(require("read:stats"))) -> dict[str, Any]:
        return {
            "phase": 10,
            "release_line": "v1.0.6",
            "runtime_version": "1.0.6",
            "model": waf.ml.metadata(),
            "rules": waf.rule_lifecycle.ruleset_metadata(),
            "production_security": {"validated": not findings},
        }

    @app.get("/api/security/me")
    async def me(claims: dict[str, Any] = Depends(principal)) -> dict[str, str]:
        return {"subject": str(claims["sub"]), "role": str(claims["role"])}

    @app.post("/api/analyze")
    async def analyze(
        payload: AnalyzeRequest,
        request: Request,
        claims: dict[str, Any] = Depends(require("analyze:requests")),
    ) -> dict[str, Any]:
        rid = request_id(request.headers.get("X-Request-ID"))
        body_bytes = payload.body.encode("utf-8")
        if len(body_bytes) > waf.config.max_body_bytes:
            raise HTTPException(status_code=413, detail="request body exceeds configured limit")
        envelope = build_envelope(payload, request, rid, body_bytes)
        t0 = time.perf_counter()
        try:
            result = await asyncio.to_thread(waf.analyze, envelope)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid security input") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        evidence = result.evidence
        response = {
            "request_id": rid,
            "decision": result.decision.value,
            "blocked": result.decision is Decision.BLOCK,
            "risk_score": result.risk_score,
            "latency_ms": latency_ms,
            "reasons": list(result.reasons),
            "rule_ids": list(result.rule_ids),
            "detectors": [signal.detector for signal in result.signals],
            "evidence": {
                "schema_version": evidence.schema_version if evidence else None,
                "explanation": evidence.explanation if evidence else None,
                "detector_contributions": list(evidence.detector_contributions) if evidence else [],
                "versions": dict(evidence.versions) if evidence else {},
                "privacy": dict(evidence.privacy) if evidence else {},
            },
        }
        safe_summary = {
            "threat_detected": result.decision is not Decision.ALLOW,
            "threat_type": "WAF_DECISION",
            "severity": "high" if result.decision is Decision.BLOCK else ("medium" if result.decision is Decision.ALERT else "low"),
            "risk_score": result.risk_score,
            "blocked": result.decision is Decision.BLOCK,
            "ml_scores": {signal.detector: signal.score for signal in result.signals},
        }
        try:
            telemetry.enqueue_decision(
                request_id=rid,
                source_ip=payload.source_ip,
                method=payload.method.upper(),
                uri=safe_path(payload.uri),
                result=safe_summary,
            )
            telemetry.enqueue_audit(
                actor=str(claims["sub"]),
                action="analyze:requests",
                target=rid,
                outcome=result.decision.value,
                request_id=rid,
            )
        except Exception as exc:
            logger.exception("Security telemetry enqueue failed for request %s", rid)
            if is_prod:
                raise HTTPException(status_code=503, detail="security telemetry unavailable") from exc
        inventory.record(
            method=payload.method.upper(),
            uri=safe_path(payload.uri),
            decision=result.decision.value,
        )
        nonlocal bola_alerts_total
        if payload.source_ip and str(payload.source_ip).strip():
            bola_signal = bola_detector.record(
                subject_fingerprint=source_fingerprint(payload.source_ip),
                method=payload.method.upper(),
                uri=payload.uri,
            )
            if bola_signal.detected:
                bola_alerts_total += 1
            response["bola"] = bola_signal.to_dict()
        metrics.record_inbound(
            decision=result.decision.value,
            latency_ms=latency_ms,
            rule_ids=result.rule_ids,
            detectors=[signal.detector for signal in result.signals],
        )
        live_hub.publish({
            "type": "waf_decision",
            "timestamp": time.time(),
            "method": payload.method.upper(),
            "path": safe_path(payload.uri),
            "source_fingerprint": source_fingerprint(payload.source_ip),
            **response,
        })
        return response

    @app.post("/api/outbound/inspect")
    async def inspect_outbound(
        payload: OutboundInspectRequest,
        request: Request,
        claims: dict[str, Any] = Depends(require("analyze:requests")),
    ) -> dict[str, Any]:
        rid = request_id(request.headers.get("X-Request-ID"))
        body_bytes = payload.body.encode("utf-8")
        if len(body_bytes) > waf.config.max_body_bytes:
            raise HTTPException(status_code=413, detail="response body exceeds configured limit")
        t0 = time.perf_counter()
        try:
            sig = await asyncio.to_thread(waf.inspect_response, payload.status, payload.headers, body_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid outbound response input") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        blocked = sig.score >= 0.90
        decision = "block" if blocked else ("alert" if sig.score >= 0.5 else "allow")
        event = {
            "request_id": rid,
            "direction": "outbound",
            "status": payload.status,
            "decision": decision,
            "blocked": blocked,
            "risk_score": sig.score,
            "confidence": sig.confidence,
            "leak_detected": sig.score >= 0.5,
            "reasons": list(sig.reasons),
            "latency_ms": latency_ms,
        }
        safe_enqueue_audit(telemetry, actor=str(claims["sub"]), action="inspect:outbound", target=rid, outcome=decision, rid=rid)
        metrics.record_outbound(
            decision=decision,
            latency_ms=latency_ms,
            leak_detected=sig.score >= 0.5,
        )
        live_hub.publish({"type": "outbound_decision", "timestamp": time.time(), **event})
        return event

    app.include_router(build_rules_router(waf=waf, telemetry=telemetry, live_hub=live_hub, require=require))
    app.include_router(
        build_realtime_router(
            waf=waf,
            store=store,
            telemetry=telemetry,
            live_hub=live_hub,
            security=security,
            is_prod=is_prod,
            require=require,
        )
    )

    dashboard = _resolve_dashboard_dir(source)
    if dashboard:
        app.mount("/dashboard", StaticFiles(directory=dashboard, html=True), name="dashboard")

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        body: dict[str, Any] = {"detail": "internal server error"}
        if not is_prod:
            body["error_type"] = type(exc).__name__
        return JSONResponse(status_code=500, content=body)

    return app
