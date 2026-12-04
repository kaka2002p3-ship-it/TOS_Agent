"""
Thread-safe In-Memory Notification Event Bus for Priority-2 Proactive Watcher (F3).
Bridges synchronous background worker (`AnotherMeWatcher`) to async FastAPI SSE
streams (`GET /api/v1/notifications/stream`) without blocking the event loop.
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timedelta, timezone
import threading
from typing import Any, Deque, Dict, List, Tuple
import uuid

_VN_TZ = timezone(timedelta(hours=7))


class NotificationEventBus:
    """Thread-safe ring-buffered pub/sub bus for proactive UI notifications."""

    def __init__(self, max_recent: int = 50) -> None:
        self._lock = threading.Lock()
        self._recent: Deque[Dict[str, Any]] = deque(maxlen=max(10, int(max_recent)))
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def publish(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Record an event in the ring buffer and push it to all active SSE subscribers."""
        payload = {
            "event_id": str(event.get("event_id") or f"evt-{uuid.uuid4().hex[:10]}"),
            "event_type": str(event.get("event_type") or "proactive_notice"),
            "topic_key": str(event.get("topic_key") or "general"),
            "message": str(event.get("message") or ""),
            "log_id": event.get("log_id"),
            "created_at": str(event.get("created_at") or datetime.now(_VN_TZ).isoformat()),
        }
        with self._lock:
            self._recent.append(payload)
            subscribers = list(self._subscribers)

        for loop, queue in subscribers:
            if loop.is_closed():
                continue

            def _enqueue(q: asyncio.Queue = queue, item: Dict[str, Any] = payload) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                pass
        return payload

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return up to `limit` most recent published events in chronological order."""
        capped = max(1, min(50, int(limit)))
        with self._lock:
            items = list(self._recent)
        return items[-capped:]

    def subscribe(self, max_queue: int = 32) -> Tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
        """Register an async SSE subscriber queue bound to the current running event loop."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=max(4, int(max_queue)))
        with self._lock:
            self._subscribers.append((loop, queue))
        return loop, queue

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
        """Remove an SSE subscriber queue when the client disconnects."""
        with self._lock:
            self._subscribers = [
                (lp, q) for lp, q in self._subscribers if not (lp is loop and q is queue)
            ]

    def clear(self) -> None:
        """Clear recent history (primarily for isolated tests)."""
        with self._lock:
            self._recent.clear()


_EVENT_BUS: NotificationEventBus | None = None
_EVENT_BUS_LOCK = threading.Lock()


def get_event_bus() -> NotificationEventBus:
    """Return the singleton NotificationEventBus instance."""
    global _EVENT_BUS
    if _EVENT_BUS is None:
        with _EVENT_BUS_LOCK:
            if _EVENT_BUS is None:
                _EVENT_BUS = NotificationEventBus()
    return _EVENT_BUS
