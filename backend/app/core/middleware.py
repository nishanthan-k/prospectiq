import json
import re
import time
import uuid
from typing import Callable, Optional

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import get_settings
from app.core.logger import log

_VALID_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")
_PROBE_PATHS = {"/health", "/ready"}

MetricsHook = Callable[[str, str, int, float], None]
_http_metrics_hook: Optional[MetricsHook] = None


def register_http_metrics_hook(hook: Optional[MetricsHook]) -> None:
    """Register an optional callback `(method, route_template, status_code, duration_s)`."""
    global _http_metrics_hook
    _http_metrics_hook = hook


def _resolve_route_template(scope: Scope) -> str:
    route = scope.get("route")
    route_path = getattr(route, "path", None) if route is not None else None
    if not route_path:
        return "unmatched"
    route_str = str(route_path)
    raw_path = str(scope.get("path", "") or "")
    raw_segs = [s for s in raw_path.split("/") if s]
    route_segs = [s for s in route_str.split("/") if s]
    if len(raw_segs) > len(route_segs) and route_segs:
        prefix_segs = raw_segs[: len(raw_segs) - len(route_segs)]
        return "/" + "/".join([*prefix_segs, *route_segs])
    return route_str


def _sanitize_request_id(raw: Optional[str]) -> str:
    if raw:
        candidate = raw.strip()
        if _VALID_REQ_ID_RE.match(candidate):
            return candidate
    return f"req_{uuid.uuid4().hex[:12]}"


def _host_matches(host: str, patterns: list[str]) -> bool:
    clean_host = host.split(":", 1)[0].strip().lower()
    if not clean_host:
        return False
    for pattern in patterns:
        p = pattern.strip().lower()
        if p == "*" or p == clean_host:
            return True
        if p.startswith("*.") and clean_host.endswith(p[1:]) and len(clean_host) > len(p[1:]):
            return True
    return False


class RequestCorrelationMiddleware:
    """
    Pure ASGI middleware assigning/propagating X-Request-Id headers and Loguru contextualization
    without buffering SSE streams or mutating async generator lifecycles.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        raw_req_id = headers.get(b"x-request-id")
        corr_id = _sanitize_request_id(raw_req_id.decode("latin1") if raw_req_id else None)

        state = scope.setdefault("state", {})
        state["request_id"] = corr_id

        t0 = time.perf_counter()
        status_code = 500

        async def _send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                mutable_headers = MutableHeaders(scope=message)
                mutable_headers["X-Request-Id"] = corr_id
            await send(message)

        try:
            with log.contextualize(http_request_id=corr_id):
                await self.app(scope, receive, _send_wrapper)
        finally:
            if _http_metrics_hook is not None:
                template = _resolve_route_template(scope)
                method = str(scope.get("method", "GET"))
                duration_s = max(0.0, time.perf_counter() - t0)
                _http_metrics_hook(method, template, status_code, duration_s)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware appending defensive HTTP security headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))

        async def _send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                mutable_headers = MutableHeaders(scope=message)
                mutable_headers.setdefault("X-Content-Type-Options", "nosniff")
                mutable_headers.setdefault("X-Frame-Options", "DENY")
                mutable_headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
                if path.startswith("/api"):
                    mutable_headers.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, receive, _send_wrapper)


class HostGuardMiddleware:
    """
    Pure ASGI Trusted Host guard checking dynamic Settings.trusted_hosts while
    exempting /health and /ready probes so local Docker HEALTHCHECK probes succeed.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        patterns = get_settings().trusted_hosts
        if path in _PROBE_PATHS or "*" in patterns:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        raw_host = headers.get(b"host")
        host_val = raw_host.decode("latin1") if raw_host else ""
        if _host_matches(host_val, patterns):
            await self.app(scope, receive, send)
            return

        body = json.dumps({"detail": "Invalid host header"}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("latin1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
