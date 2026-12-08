import hashlib
import math
import time
from collections import deque
from typing import Awaitable, Callable, Optional

from fastapi import Depends, HTTPException, Request

from app.core.config import get_settings

RateLimitHook = Callable[[str, str], None]
AbuseBurstHook = Callable[[str, int], None]

_rate_limit_hook: Optional[RateLimitHook] = None
_abuse_burst_hook: Optional[AbuseBurstHook] = None


def register_rate_limit_hooks(
    *,
    on_rate_limited: Optional[RateLimitHook] = None,
    on_abuse_burst: Optional[AbuseBurstHook] = None,
) -> None:
    """Register metrics/alert callbacks cleanly without creating circular imports."""
    global _rate_limit_hook, _abuse_burst_hook
    _rate_limit_hook = on_rate_limited
    _abuse_burst_hook = on_abuse_burst


class SlidingWindowLimiter:
    """Bounded in-memory 60-second sliding-window tracker with LRU key eviction."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def _evict_expired(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check_and_record(
        self, key: str, limit: int, max_tracked_keys: int = 10_000, now: Optional[float] = None
    ) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)`."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds

        bucket = self._buckets.pop(key, None)
        if bucket is None:
            bucket = deque()
        else:
            self._evict_expired(bucket, cutoff)

        if len(bucket) >= limit:
            oldest = bucket[0]
            retry_after = max(1, int(math.ceil((oldest + self.window_seconds) - ts)))
            self._buckets[key] = bucket
            return False, retry_after

        bucket.append(ts)
        self._buckets[key] = bucket

        while len(self._buckets) > max_tracked_keys:
            oldest_key = next(iter(self._buckets))
            self._buckets.pop(oldest_key, None)

        return True, 0

    def reset(self) -> None:
        self._buckets.clear()


_limiter = SlidingWindowLimiter(window_seconds=60.0)
_abuse_tracker = SlidingWindowLimiter(window_seconds=60.0)


def reset_rate_limiters() -> None:
    """Reset in-memory sliding-window state cleanly between unit tests."""
    _limiter.reset()
    _abuse_tracker.reset()


def record_security_event(request: Request, status_code: int) -> None:
    """Track 401/403/429 spikes per source key and emit abuse burst notifications."""
    client_host = request.client.host if request.client else "unknown"
    allowed, _ = _abuse_tracker.check_and_record(
        f"abuse:{client_host}",
        limit=10,
        max_tracked_keys=get_settings().rate_limit_max_tracked_keys,
    )
    if not allowed and _abuse_burst_hook is not None:
        _abuse_burst_hook(client_host, status_code)


def _derive_rate_limit_key(request: Request, scope_name: str) -> str:
    principal = getattr(request.state, "principal", None)
    if principal is not None and getattr(principal, "principal_id", None):
        return f"{scope_name}:user:{principal.principal_id}"
    raw_key = request.headers.get("x-api-key")
    if raw_key:
        digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
        return f"{scope_name}:apikey:{digest}"
    client_host = request.client.host if request.client else "unknown"
    return f"{scope_name}:ip:{client_host}"


def rate_limit(
    scope_name: str, *, tier: str = "standard", limit_per_minute: Optional[int] = None
) -> Callable[[Request], Awaitable[None]]:
    """
    FastAPI dependency enforcing dynamic per-caller sliding-window rate limits.
    Supports `tier="expensive"` (LLM/agent calls) and `tier="standard"` (CRUD/HITL reads).
    """

    async def _dependency(request: Request) -> None:
        settings = get_settings()
        if not settings.rate_limit_enabled:
            return

        effective_limit = (
            limit_per_minute
            if limit_per_minute is not None
            else (
                settings.rate_limit_expensive_rpm
                if tier == "expensive"
                else settings.rate_limit_standard_rpm
            )
        )
        key = _derive_rate_limit_key(request, scope_name)
        allowed, retry_after = _limiter.check_and_record(
            key,
            limit=effective_limit,
            max_tracked_keys=settings.rate_limit_max_tracked_keys,
        )
        if not allowed:
            if _rate_limit_hook is not None:
                _rate_limit_hook(scope_name, key)
            record_security_event(request, 429)
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for '{scope_name}'. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    return Depends(_dependency)
