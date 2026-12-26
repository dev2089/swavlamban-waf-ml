"""Telemetry, threat history, model metadata, and real-time WebSocket SOC APIRouter."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect

from waf.api.ws_hub import LiveBroadcastHub
from waf.edge.pipeline import EdgeWAF
from waf.security.production_security import AuthError, SecurityConfig, authorize, parse_bearer_token

logger = logging.getLogger("swavlamban.waf.api.realtime")


def build_realtime_router(
    *,
    waf: EdgeWAF,
    store: Any,
    telemetry: Any,
    live_hub: LiveBroadcastHub,
    security: SecurityConfig,
    is_prod: bool,
    require: Callable[[str], Callable[..., dict[str, Any]]],
) -> APIRouter:
    router = APIRouter(tags=["telemetry", "realtime"])

    @router.get("/api/threats")
    async def threats(
        limit: int = Query(default=100, ge=1, le=500),
        claims: dict[str, Any] = Depends(require("read:threats")),
    ) -> dict[str, Any]:
        try:
            rows = await asyncio.to_thread(store.recent_threats, limit)
            return {"threats": rows}
        except Exception as exc:
            logger.exception("Failed to fetch recent threats")
            raise HTTPException(status_code=503, detail="threat store unavailable") from exc

    @router.get("/api/stats")
    async def stats(claims: dict[str, Any] = Depends(require("read:stats"))) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(store.stats)
        except Exception as exc:
            logger.exception("Failed to fetch runtime stats")
            raise HTTPException(status_code=503, detail="stats store unavailable") from exc

    @router.get("/api/telemetry")
    async def telemetry_view(claims: dict[str, Any] = Depends(require("read:stats"))) -> dict[str, Any]:
        try:
            runtime_stats, recent = await asyncio.gather(
                asyncio.to_thread(store.stats),
                asyncio.to_thread(store.recent_threats, 25),
            )
            return {
                "runtime": runtime_stats,
                "recent_threats": recent,
                "worker": telemetry.stats(),
                "live_ws_clients": live_hub.connected_count,
            }
        except Exception as exc:
            logger.exception("Failed to fetch telemetry view")
            raise HTTPException(status_code=503, detail="telemetry store unavailable") from exc

    @router.get("/api/models")
    async def models(claims: dict[str, Any] = Depends(require("read:stats"))) -> dict[str, Any]:
        return {"runtime": waf.ml.metadata()}

    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        auth_header = websocket.headers.get("authorization", "")
        accepted_subprotocol: str | None = None
        if not auth_header:
            proto_hdr = websocket.headers.get("sec-websocket-protocol", "")
            parts = [p.strip() for p in proto_hdr.split(",") if p.strip()]
            if len(parts) >= 2 and parts[0].lower() == "bearer":
                auth_header = f"Bearer {parts[1]}"
                accepted_subprotocol = parts[0]
        if not auth_header and not is_prod and websocket.query_params.get("token"):
            auth_header = f"Bearer {websocket.query_params['token']}"
        try:
            claims = parse_bearer_token(
                auth_header,
                secret=security.auth_secret,
                issuer=security.issuer,
                audience=security.audience,
                clock_skew_seconds=security.clock_skew_seconds,
            )
            authorize(claims, "read:threats")
        except AuthError:
            await websocket.close(code=1008)
            return
        exp = float(claims.get("exp", 0))
        if not await live_hub.connect(websocket, exp=exp, subprotocol=accepted_subprotocol):
            return
        try:
            initial_stats, initial_threats = await asyncio.gather(
                asyncio.to_thread(store.stats),
                asyncio.to_thread(store.recent_threats, 25),
            )
            await websocket.send_json({
                "schema_version": "ws-event-v1",
                "type": "connected",
                "timestamp": time.time(),
                "subject": str(claims["sub"]),
                "stats": initial_stats,
                "recent_threats": initial_threats,
            })
            while True:
                try:
                    msg = await asyncio.wait_for(websocket.receive_text(), timeout=60.0)
                except asyncio.TimeoutError:
                    if exp and time.time() >= exp:
                        await websocket.close(code=1008)
                        break
                    await websocket.send_json({"schema_version": "ws-event-v1", "type": "ping", "timestamp": time.time()})
                    continue
                if exp and time.time() >= exp:
                    await websocket.close(code=1008)
                    break
                if msg.strip().lower() == "ping":
                    current_stats = await asyncio.to_thread(store.stats)
                    await websocket.send_json(
                        {"schema_version": "ws-event-v1", "type": "pong", "timestamp": time.time(), "stats": current_stats}
                    )
        except WebSocketDisconnect:
            live_hub.disconnect(websocket)
        except Exception:
            logger.exception("WebSocket session error for subject=%s", claims.get("sub"))
            live_hub.disconnect(websocket)

    return router
