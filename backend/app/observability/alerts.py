"""Structured operational alerting with cooldown deduplication and log/webhook sinks."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional, Protocol

import httpx

from app.core.config import get_settings
from app.core.logger import log

AlertSeverity = Literal["WARNING", "ERROR", "CRITICAL"]


@dataclass(frozen=True, slots=True)
class AlertEvent:
    """In-memory and wire representation of an operational alert."""

    id: str
    severity: AlertSeverity
    category: str
    title: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "category": self.category,
            "title": self.title,
            "message": self.message,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class AlertSink(Protocol):
    async def send(self, event: AlertEvent) -> None: ...


class LogAlertSink:
    """Emit structured Loguru records for every operational alert."""

    async def send(self, event: AlertEvent) -> None:
        bound = log.bind(
            alert_id=event.id,
            alert_severity=event.severity,
            alert_category=event.category,
            alert_details=event.details,
        )
        line = f"[ALERT:{event.severity}] {event.category} - {event.title}: {event.message}"
        if event.severity == "CRITICAL":
            bound.critical(line)
        elif event.severity == "ERROR":
            bound.error(line)
        else:
            bound.warning(line)


class WebhookAlertSink:
    """Best-effort JSON webhook delivery with managed async client."""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=5.0)
        return self._client

    async def send(self, event: AlertEvent) -> None:
        url = get_settings().alert_webhook_url
        if not url:
            return
        try:
            resp = await self._get_client().post(url, json=event.to_dict())
            if resp.status_code >= 400:
                log.warning(f"Alert webhook returned HTTP {resp.status_code} for {event.id}")
        except Exception as exc:
            log.warning(f"Alert webhook delivery failed for {event.id}: {exc}")

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


class AlertDispatcher:
    """Deduplicating operational alert dispatcher with bounded history buffer."""

    def __init__(self, max_history: int = 200) -> None:
        self._history: deque[AlertEvent] = deque(maxlen=max_history)
        self._last_sent_monotonic: dict[str, float] = {}
        self._log_sink = LogAlertSink()
        self._webhook_sink = WebhookAlertSink()
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._on_emit_callback: Optional[Any] = None

    def set_metric_callback(self, callback: Optional[Any]) -> None:
        self._on_emit_callback = callback

    def emit(
        self,
        *,
        severity: AlertSeverity,
        category: str,
        title: str,
        message: str,
        dedupe_key: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> Optional[AlertEvent]:
        """
        Record an operational alert if outside cooldown and schedule sink delivery.
        Returns the `AlertEvent` when emitted, or `None` when suppressed by cooldown.
        """
        settings = get_settings()
        now_mono = time.monotonic()
        full_key = f"{severity}:{category}:{dedupe_key or category}"
        last_sent = self._last_sent_monotonic.get(full_key)
        if (
            last_sent is not None
            and settings.alert_cooldown_seconds > 0
            and (now_mono - last_sent) < settings.alert_cooldown_seconds
        ):
            return None

        self._last_sent_monotonic[full_key] = now_mono
        if len(self._last_sent_monotonic) > 1000:
            oldest_key = min(
                self._last_sent_monotonic,
                key=lambda k: self._last_sent_monotonic[k],
            )
            self._last_sent_monotonic.pop(oldest_key, None)

        event = AlertEvent(
            id=f"alt_{uuid.uuid4().hex[:12]}",
            severity=severity,
            category=category,
            title=title,
            message=message,
            details=details or {},
        )
        self._history.appendleft(event)

        if self._on_emit_callback is not None:
            try:
                self._on_emit_callback(severity, category)
            except Exception:
                pass

        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._deliver_async(event))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        except RuntimeError:
            log.log(
                "CRITICAL" if severity == "CRITICAL" else severity,
                f"[ALERT:{severity}] {category} - {title}: {message}",
            )

        return event

    async def emit_async(
        self,
        *,
        severity: AlertSeverity,
        category: str,
        title: str,
        message: str,
        dedupe_key: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> Optional[AlertEvent]:
        """Async variant awaiting sink delivery directly."""
        event = self.emit(
            severity=severity,
            category=category,
            title=title,
            message=message,
            dedupe_key=dedupe_key,
            details=details,
        )
        return event

    async def _deliver_async(self, event: AlertEvent) -> None:
        await self._log_sink.send(event)
        await self._webhook_sink.send(event)

    def list_recent(
        self,
        *,
        limit: int = 50,
        severity: Optional[str] = None,
        category: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for ev in self._history:
            if severity and ev.severity != severity:
                continue
            if category and ev.category != category:
                continue
            results.append(ev.to_dict())
            if len(results) >= limit:
                break
        return results

    async def shutdown(self) -> None:
        pending = list(self._background_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._webhook_sink.aclose()

    def reset(self) -> None:
        self._history.clear()
        self._last_sent_monotonic.clear()


_dispatcher = AlertDispatcher()


def get_alert_dispatcher() -> AlertDispatcher:
    """Return the singleton operational AlertDispatcher."""
    return _dispatcher


def emit_alert(
    *,
    severity: AlertSeverity,
    category: str,
    title: str,
    message: str,
    dedupe_key: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
) -> Optional[AlertEvent]:
    """Convenience wrapper emitting an operational alert via the global dispatcher."""
    return _dispatcher.emit(
        severity=severity,
        category=category,
        title=title,
        message=message,
        dedupe_key=dedupe_key,
        details=details,
    )


def reset_alerts() -> None:
    """Clear recent alert history and cooldown state (for isolated unit tests)."""
    _dispatcher.reset()


async def shutdown_alerts() -> None:
    """Drain pending alert deliveries and close managed webhook clients."""
    await _dispatcher.shutdown()
