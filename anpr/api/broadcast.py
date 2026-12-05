"""Thread-safe fan-out of events from camera threads to WebSocket clients."""
from __future__ import annotations

import asyncio
import json
import logging

log = logging.getLogger(__name__)


class Broadcaster:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue] = set()
        self.recent: list[dict] = []  # last events, sent to new clients

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def emit(self, msg: dict) -> None:
        """Callable from any thread."""
        if msg.get("type") in ("event", "speed", "detection"):
            self.recent.append(msg)
            del self.recent[:-50]
        if self.loop is None or self.loop.is_closed():
            return
        data = json.dumps(msg, default=str)
        self.loop.call_soon_threadsafe(self._fanout, data)

    def _fanout(self, data: str) -> None:
        for q in list(self.clients):
            if q.full():  # slow client: drop its oldest message instead of growing memory
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(data)
