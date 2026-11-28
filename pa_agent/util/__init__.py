"""PA Agent utility package (lazy GUI imports for headless compatibility)."""
from __future__ import annotations

from typing import Any

from pa_agent.util.threading import CancelToken, OrchestratorEvent
from pa_agent.util.logging import configure_logging, update_api_key

__all__ = ["CancelToken", "OrchestratorEvent", "EventBus", "configure_logging", "update_api_key"]


def __getattr__(name: str) -> Any:
    if name == "EventBus":
        from pa_agent.util.event_bus import EventBus
        return EventBus
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
