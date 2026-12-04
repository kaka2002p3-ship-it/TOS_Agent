"""
Single-VRAM Priority Scheduler for local Ollama (tos-v3 on 8 GB VRAM).
Coordinates BOTH synchronous callers (`wake/tutor_synthesis.py`) and async callers
through a single thread-safe min-heap priority queue:
  - Priority 0 (CRITICAL): Direct user chat & approval resolution
  - Priority 1 (NORMAL): Background TeamOrchestrator sub-agent tasks
  - Priority 2 (BACKGROUND): Sleep workers (WikiSynthesizer, DreamingEngine, info_digest, AnotherMeWatcher)
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Tuple

from app.logging_utils import get_logger, log_event

_LOGGER = get_logger("core.scheduler")

PRIORITY_USER_CHAT = 0
PRIORITY_SUBAGENT = 1
PRIORITY_SLEEP_BACKGROUND = 2


class _PriorityWaiter:
    __slots__ = ("priority", "seq", "label", "event", "cancelled")

    def __init__(self, priority: int, seq: int, label: str) -> None:
        self.priority = priority
        self.seq = seq
        self.label = label
        self.event = threading.Event()
        self.cancelled = False

    def __lt__(self, other: "_PriorityWaiter") -> bool:
        return (self.priority, self.seq) < (other.priority, other.seq)


class OllamaPriorityScheduler:
    """
    Thread-safe + async-compatible priority lock protecting single-GPU Ollama inference.
    Guarantees at most ONE LLM call runs on VRAM at a time, and queued Priority 0
    requests always preempt queued Priority 1/2 tasks.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy: bool = False
        self._active_priority: Optional[int] = None
        self._active_label: Optional[str] = None
        self._waiters: List[_PriorityWaiter] = []
        self._seq: int = 0
        self._total_completed: int = 0
        self._total_preemptions: int = 0

    def _wake_next_locked(self) -> None:
        while self._waiters:
            nxt = heapq.heappop(self._waiters)
            if not nxt.cancelled:
                self._busy = True
                self._active_priority = nxt.priority
                self._active_label = nxt.label
                nxt.event.set()
                return
        self._busy = False
        self._active_priority = None
        self._active_label = None

    def acquire_slot(
        self,
        priority: int = PRIORITY_USER_CHAT,
        label: str = "ollama",
        timeout: Optional[float] = None,
    ) -> Tuple[int, str]:
        """Acquire exclusive GPU/Ollama inference access respecting priority."""
        prio = max(0, min(2, int(priority)))
        waiter: Optional[_PriorityWaiter] = None
        with self._cond:
            if not self._busy and not self._waiters:
                self._busy = True
                self._active_priority = prio
                self._active_label = label
                return prio, label
            self._seq += 1
            waiter = _PriorityWaiter(prio, self._seq, label)
            heapq.heappush(self._waiters, waiter)

        acquired = waiter.event.wait(timeout=timeout)
        if not acquired:
            with self._cond:
                waiter.cancelled = True
                if waiter.event.is_set():
                    self._wake_next_locked()
            raise TimeoutError(f"OllamaPriorityScheduler timeout waiting for slot '{label}' (P{prio}).")
        return prio, label

    def release_slot(self) -> None:
        """Release the exclusive GPU/Ollama inference slot and wake the highest-priority waiter."""
        with self._cond:
            self._total_completed += 1
            self._wake_next_locked()

    @contextmanager
    def acquire_sync(
        self,
        priority: int = PRIORITY_USER_CHAT,
        label: str = "ollama_sync",
        timeout: Optional[float] = None,
    ) -> Iterator[None]:
        """Synchronous context manager for Wake/Sleep Ollama HTTP calls."""
        self.acquire_slot(priority=priority, label=label, timeout=timeout)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event(_LOGGER, logging.DEBUG, "scheduler_slot_released", label=label, priority=priority, elapsed_ms=elapsed_ms)
            self.release_slot()

    @asynccontextmanager
    async def acquire_async(
        self,
        priority: int = PRIORITY_USER_CHAT,
        label: str = "ollama_async",
        timeout: Optional[float] = None,
    ) -> AsyncIterator[None]:
        """Async context manager sharing the exact same single-VRAM heap lock."""
        await asyncio.to_thread(self.acquire_slot, priority, label, timeout)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event(_LOGGER, logging.DEBUG, "scheduler_async_slot_released", label=label, priority=priority, elapsed_ms=elapsed_ms)
            self.release_slot()

    def has_high_priority_waiting(self, max_priority: int = PRIORITY_USER_CHAT) -> bool:
        """Return True if a higher-priority (<= max_priority) task is currently waiting or active."""
        with self._cond:
            if self._busy and self._active_priority is not None and self._active_priority <= max_priority:
                return True
            return any(not w.cancelled and w.priority <= max_priority for w in self._waiters)

    def yield_if_high_priority(self, current_priority: int = PRIORITY_SLEEP_BACKGROUND) -> bool:
        """
        Cooperative preemption check for multi-step Sleep/SubAgent workers.
        Returns True if a higher-priority request is waiting so background workers should pause/yield.
        """
        if current_priority <= PRIORITY_USER_CHAT:
            return False
        should_yield = self.has_high_priority_waiting(max_priority=current_priority - 1)
        if should_yield:
            with self._cond:
                self._total_preemptions += 1
            log_event(_LOGGER, logging.INFO, "background_worker_yielding_to_high_priority", current_priority=current_priority)
        return should_yield

    def get_stats(self) -> Dict[str, Any]:
        """Return live scheduler diagnostics for `/api/v1/health` and UI."""
        with self._cond:
            active_waiters = [w for w in self._waiters if not w.cancelled]
            queued = {
                "p0_user": sum(1 for w in active_waiters if w.priority == 0),
                "p1_subagent": sum(1 for w in active_waiters if w.priority == 1),
                "p2_sleep": sum(1 for w in active_waiters if w.priority == 2),
            }
            return {
                "busy": self._busy,
                "active_priority": self._active_priority,
                "active_label": self._active_label,
                "queued": queued,
                "total_completed": self._total_completed,
                "total_preemptions": self._total_preemptions,
            }


_GLOBAL_SCHEDULER: Optional[OllamaPriorityScheduler] = None
_SCHED_INIT_LOCK = threading.Lock()


def get_ollama_scheduler() -> OllamaPriorityScheduler:
    """Return the process-wide OllamaPriorityScheduler singleton."""
    global _GLOBAL_SCHEDULER
    if _GLOBAL_SCHEDULER is None:
        with _SCHED_INIT_LOCK:
            if _GLOBAL_SCHEDULER is None:
                _GLOBAL_SCHEDULER = OllamaPriorityScheduler()
    return _GLOBAL_SCHEDULER
