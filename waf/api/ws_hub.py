"""Non-blocking async WebSocket broadcast hub for the Swavlamban SOC dashboard."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("swavlamban.waf.api.ws_hub")


class LiveBroadcastHub:
    """Async real-time fan-out hub with bounded queue backpressure, expiry checks, and send timeouts."""

    def __init__(
        self,
        max_clients: int = 100,
        send_timeout_seconds: float = 0.5,
        max_queue: int = 512,
    ) -> None:
        self._clients: dict[WebSocket, float] = {}
        self.max_clients = max_clients
        self.send_timeout_seconds = send_timeout_seconds
        self._max_queue = max_queue
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._worker: asyncio.Task[None] | None = None
        self.dropped_events: int = 0

    def start(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self._max_queue)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain_loop(), name="waf-ws-broadcast")

    async def _drain_loop(self) -> None:
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            try:
                await self.broadcast(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("WebSocket broadcast worker failed")
            finally:
                self._queue.task_done()

    def publish(self, event: dict[str, Any]) -> None:
        """Non-blocking enqueue of a broadcast event so HTTP handlers never stall on slow WS clients."""
        if not self._clients:
            return
        if self._queue is None or self._worker is None or self._worker.done():
            self.start()
        assert self._queue is not None
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            self.dropped_events += 1

    async def connect(self, ws: WebSocket, exp: float, subprotocol: str | None = None) -> bool:
        if len(self._clients) >= self.max_clients:
            await ws.close(code=1013)
            return False
        await ws.accept(subprotocol=subprotocol)
        self._clients[ws] = exp
        self.start()
        return True

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.pop(ws, None)

    async def _send_one(self, ws: WebSocket, payload: dict[str, Any]) -> WebSocket | None:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout=self.send_timeout_seconds)
            return None
        except Exception:
            return ws

    async def _close_one(self, ws: WebSocket, code: int) -> None:
        try:
            await asyncio.wait_for(ws.close(code=code), timeout=self.send_timeout_seconds)
        except Exception:
            pass

    async def broadcast(self, event: dict[str, Any]) -> None:
        if not self._clients:
            return
        now = time.time()
        payload = {"schema_version": "ws-event-v1", **event}
        active: list[WebSocket] = []
        expired: list[WebSocket] = []
        for ws, exp in list(self._clients.items()):
            if exp and now >= exp:
                expired.append(ws)
            else:
                active.append(ws)
        if expired:
            for ws in expired:
                self._clients.pop(ws, None)
            await asyncio.gather(*(self._close_one(ws, 1008) for ws in expired), return_exceptions=True)
        if not active:
            return
        results = await asyncio.gather(*(self._send_one(ws, payload) for ws in active), return_exceptions=True)
        for res in results:
            if isinstance(res, WebSocket):
                self._clients.pop(res, None)

    async def close_all(self) -> None:
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
        self._worker = None
        self._queue = None
        clients = list(self._clients.keys())
        self._clients.clear()
        if clients:
            await asyncio.gather(*(self._close_one(ws, 1001) for ws in clients), return_exceptions=True)

    @property
    def connected_count(self) -> int:
        return len(self._clients)
