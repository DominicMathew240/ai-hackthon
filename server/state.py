"""
Shared application state for the SenseByTUAI backend.
- SSE client registry for live sensor streaming
- Hardware bridge configuration
"""
import asyncio
from typing import Any, Dict, Optional, Set

# ── SSE broadcast registry ───────────────────────────────────────────────────
# Each connected browser tab has its own asyncio.Queue in this set.
sse_clients: Set[asyncio.Queue] = set()


def broadcast_sensor(data: dict) -> None:
    """
    Push a sensor payload to all connected SSE clients.
    Non-blocking (put_nowait). Slow / full queues are silently dropped.
    Safe to call from both the asyncio event loop and background threads
    because put_nowait does not suspend.
    """
    dead: list = []
    for q in sse_clients:
        try:
            q.put_nowait(data)
        except asyncio.QueueFull:
            dead.append(q)
    for q in dead:
        sse_clients.discard(q)


def broadcast_event(event: dict) -> None:
    """Convenience wrapper for broadcasting arbitrary events (connection, errors).

    Event payloads should be small JSON-serializable dicts. Kept for clarity in
    bridge and router code.
    """
    broadcast_sensor(event)


# ── Hardware bridge config ────────────────────────────────────────────────────
bridge_state: Dict[str, Any] = {
    "mode": "simulation",   # "simulation" | "wifi" | "usb"
    "wifi_ip": "",
    "serial_port": "",
    "connected": False,
    "last_reading": None,
    "last_successful_reading": None,
    "error_count": 0,
    "last_error": None,
    "last_changed_at": None,
}

# Signal the bridge loop to re-read bridge_state after a config change.
bridge_restart_event: Optional[asyncio.Event] = None

# ── Training log buffer (thread-safe append only) ────────────────────────────
from threading import Lock
training_logs: list[str] = []
training_cv_scores: list[float] = []
_training_lock = Lock()


def append_training_log(line: str) -> None:
    with _training_lock:
        training_logs.append(line)
        # bound memory
        if len(training_logs) > 500:
            training_logs.pop(0)


def append_training_cv(score: float) -> None:
    with _training_lock:
        training_cv_scores.append(score)


def get_training_logs() -> tuple[list[str], list[float]]:
    with _training_lock:
        return list(training_logs), list(training_cv_scores)


def clear_training_logs() -> None:
    with _training_lock:
        training_logs.clear()
        training_cv_scores.clear()
