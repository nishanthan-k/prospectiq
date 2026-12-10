"""Sliding-window rate limiters (bounded in-memory & atomic async Redis backends)."""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections import deque
from typing import Any, Callable, Optional, Protocol

from fastapi import Depends, HTTPException, Request
from redis.asyncio import Redis
from redis.asyncio import from_url as redis_from_url
from redis.exceptions import RedisError

from app.core.config import get_settings
from app.core.logger import log

RateLimitHook = Callable[[str, str], None]
AbuseBurstHook = Callable[[str, int], None]

_rate_limit_hook: Optional[RateLimitHook] = None
_abuse_burst_hook: Optional[AbuseBurstHook] = None

# Atomic Redis Lua sliding window using Redis server TIME + unique member IDs.
# KEYS[1] = rate-limit ZSET key
# ARGV[1] = window_us (int microseconds)
# ARGV[2] = limit (int max requests per window)
# ARGV[3] = unique member id (uuid hex so concurrent same-us calls never collide)
_REDIS_SLIDING_WINDOW_LUA = """
local now_parts = redis.call('TIME')
local now_us = (tonumber(now_parts[1]) * 1000000) + tonumber(now_parts[2])
local window_us = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local member = ARGV[3]
local cutoff = now_us - window_us

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', cutoff)
local count = redis.call('ZCARD', KEYS[1])

if count >= limit then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    local retry_after = 1
    if #oldest >= 2 then
        local oldest_us = tonumber(oldest[2])
        local wait_us = (oldest_us + window_us) - now_us
        if wait_us > 0 then
            retry_after = math.max(1, math.ceil(wait_us / 1000000))
        end
    end
    return {0, retry_after}
end

redis.call('ZADD', KEYS[1], now_us, member)
redis.call('PEXPIRE', KEYS[1], math.max(1000, math.ceil(window_us / 1000)))
return {1, 0}
"""


def register_rate_limit_hooks(
    *,
    on_rate_limited: Optional[RateLimitHook] = None,
    on_abuse_burst: Optional[AbuseBurstHook] = None,
) -> None:
    """Register metrics/alert callbacks cleanly without creating circular imports."""
    global _rate_limit_hook, _abuse_burst_hook
    _rate_limit_hook = on_rate_limited
    _abuse_burst_hook = on_abuse_burst


class RateLimiterBackend(Protocol):
    """Async rate-limiter backend contract shared by memory and Redis implementations."""

    async def check_and_record(
        self,
        key: str,
        *,
        limit: int,
        max_tracked_keys: int,
    ) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)`."""
        ...

    async def aclose(self) -> None: ...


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


class InMemoryRateLimiterBackend:
    """Async wrapper adapting bounded in-memory `SlidingWindowLimiter` to `RateLimiterBackend`."""

    def __init__(self, limiter: SlidingWindowLimiter) -> None:
        self._limiter = limiter

    async def check_and_record(
        self,
        key: str,
        *,
        limit: int,
        max_tracked_keys: int,
    ) -> tuple[bool, int]:
        return self._limiter.check_and_record(
            key,
            limit=limit,
            max_tracked_keys=max_tracked_keys,
        )

    async def aclose(self) -> None:
        return None


class RedisSlidingWindowLimiter:
    """
    Atomic Redis sorted-set sliding-window limiter with fail-open fallback to memory.
    Uses Redis server TIME and unique per-request UUID members so multi-worker bursts
    never collide on identical timestamps.
    """

    def __init__(
        self,
        *,
        redis_url: str,
        window_seconds: float = 60.0,
        key_prefix: str = "prospectiq:rl:",
        fallback: Optional[SlidingWindowLimiter] = None,
        client: Optional[Redis] = None,
    ) -> None:
        self.redis_url = redis_url
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix
        self._fallback = fallback or SlidingWindowLimiter(window_seconds=window_seconds)
        self._client: Optional[Redis] = client
        self._owns_client = client is None

    def _get_client(self) -> Redis:
        if self._client is None:
            self._client = redis_from_url(self.redis_url, decode_responses=True)
            self._owns_client = True
        return self._client

    async def check_and_record(
        self,
        key: str,
        *,
        limit: int,
        max_tracked_keys: int,
    ) -> tuple[bool, int]:
        window_us = int(self.window_seconds * 1_000_000)
        member = uuid.uuid4().hex
        redis_key = f"{self.key_prefix}{key}"
        try:
            client = self._get_client()
            raw = await client.eval(  # type: ignore[misc]
                _REDIS_SLIDING_WINDOW_LUA,
                1,
                redis_key,
                str(window_us),
                str(limit),
                member,
            )
            allowed = bool(int(raw[0]))
            retry_after = int(raw[1])
            return allowed, retry_after
        except (RedisError, OSError) as exc:
            log.warning(
                f"Redis rate limiter unavailable ({exc}); failing over to in-memory limiter"
            )
            return self._fallback.check_and_record(
                key,
                limit=limit,
                max_tracked_keys=max_tracked_keys,
            )

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


_limiter = SlidingWindowLimiter(window_seconds=60.0)
_abuse_tracker = SlidingWindowLimiter(window_seconds=60.0)
_memory_backend = InMemoryRateLimiterBackend(_limiter)
_redis_backend: Optional[RedisSlidingWindowLimiter] = None


def _get_active_backend() -> RateLimiterBackend:
    global _redis_backend
    settings = get_settings()
    redis_url = (settings.redis_url or "").strip()
    if settings.rate_limit_backend == "redis" and redis_url:
        if _redis_backend is None or _redis_backend.redis_url != redis_url:
            _redis_backend = RedisSlidingWindowLimiter(
                redis_url=redis_url,
                window_seconds=60.0,
                fallback=_limiter,
            )
        return _redis_backend
    return _memory_backend


def reset_rate_limiters() -> None:
    """Reset in-memory sliding-window state cleanly between unit tests."""
    _limiter.reset()
    _abuse_tracker.reset()


async def close_rate_limiters() -> None:
    """Release any open Redis rate-limiter client pool during shutdown."""
    global _redis_backend
    if _redis_backend is not None:
        await _redis_backend.aclose()
        _redis_backend = None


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
) -> Any:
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
        backend = _get_active_backend()
        allowed, retry_after = await backend.check_and_record(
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
