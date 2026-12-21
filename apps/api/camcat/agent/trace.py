"""Keep failed-node receipts on Python exception notes without changing exception types."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_PREFIX = "camcat_node_trace="


def attach_failure_trace(error: Exception, trace: list[dict[str, Any]]) -> None:
    error.add_note(_PREFIX + json.dumps(trace, ensure_ascii=False))


def failure_node_trace(error: Exception) -> list[dict[str, Any]]:
    for note in reversed(getattr(error, "__notes__", [])):
        if note.startswith(_PREFIX):
            value = json.loads(note[len(_PREFIX) :])
            if isinstance(value, list) and all(isinstance(item, dict) for item in value):
                return value
    return []


_trace: ContextVar[list[dict[str, Any]] | None] = ContextVar("videostudio_calls", default=None)


@contextmanager
def capture_tools() -> Iterator[list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    token = _trace.set(calls)
    try:
        yield calls
    finally:
        _trace.reset(token)


def record_tool(name: str, status: str, duration_ms: float) -> None:
    calls = _trace.get()
    if calls is not None:
        calls.append({"tool": name, "status": status, "duration_ms": round(duration_ms, 2)})
