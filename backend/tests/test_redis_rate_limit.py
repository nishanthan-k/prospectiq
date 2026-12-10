"""Tests for async Redis sliding-window rate limiter, unique Lua members, and fail-open fallback."""

from __future__ import annotations

import pytest
from httpx import AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings, get_settings
from app.core.rate_limit import (
    _REDIS_SLIDING_WINDOW_LUA,
    RedisSlidingWindowLimiter,
    SlidingWindowLimiter,
    reset_rate_limiters,
)


class FakeAsyncRedis:
    """In-memory fake enforcing Lua ZSET uniqueness on simultaneous requests and limit quota."""

    def __init__(self, *, fail_eval: bool = False) -> None:
        self.fail_eval = fail_eval
        self.calls: list[tuple] = []
        self._members: dict[str, list[str]] = {}

    async def eval(
        self, script: str, numkeys: int, key: str, window_us: str, limit: str, member: str
    ):
        assert script == _REDIS_SLIDING_WINDOW_LUA
        assert numkeys == 1
        self.calls.append((key, window_us, limit, member))
        if self.fail_eval:
            raise RedisConnectionError("Simulated Redis connection loss")

        bucket = self._members.setdefault(key, [])
        if member not in bucket:
            if len(bucket) >= int(limit):
                return [0, 42]
            bucket.append(member)
        return [1, 0]

    async def aclose(self) -> None:
        return None


def test_settings_require_redis_url_for_redis_backend():
    """Configuring rate_limit_backend='redis' rejects an empty redis_url."""
    with pytest.raises(ValueError, match="redis_url"):
        Settings(rate_limit_backend="redis", redis_url="")

    ok = Settings(rate_limit_backend="redis", redis_url="redis://localhost:6379/0")
    assert ok.rate_limit_backend == "redis"


@pytest.mark.asyncio
async def test_redis_limiter_unique_members_and_fail_open_fallback():
    """
    RedisSlidingWindowLimiter generates distinct UUID members per call (no same-ms collision),
    enforces 429 retry_after, and fails open to bounded memory fallback on RedisError.
    """
    fake_redis = FakeAsyncRedis()
    fallback = SlidingWindowLimiter(window_seconds=60.0)
    limiter = RedisSlidingWindowLimiter(
        redis_url="redis://fake:6379/0",
        fallback=fallback,
        client=fake_redis,  # type: ignore[arg-type]
    )

    ok1, r1 = await limiter.check_and_record("scope:user:alice", limit=2, max_tracked_keys=100)
    ok2, r2 = await limiter.check_and_record("scope:user:alice", limit=2, max_tracked_keys=100)
    blocked, r3 = await limiter.check_and_record("scope:user:alice", limit=2, max_tracked_keys=100)

    assert (ok1, r1) == (True, 0)
    assert (ok2, r2) == (True, 0)
    assert (blocked, r3) == (False, 42)
    members = [c[3] for c in fake_redis.calls]
    assert len(set(members)) == 3

    # On RedisError, limiter falls back seamlessly to in-memory SlidingWindowLimiter
    down_redis = FakeAsyncRedis(fail_eval=True)
    resilient = RedisSlidingWindowLimiter(
        redis_url="redis://down:6379/0",
        fallback=SlidingWindowLimiter(window_seconds=60.0),
        client=down_redis,  # type: ignore[arg-type]
    )
    assert (await resilient.check_and_record("k1", limit=1, max_tracked_keys=50))[0] is True
    denied, retry_s = await resilient.check_and_record("k1", limit=1, max_tracked_keys=50)
    assert denied is False
    assert retry_s >= 1


@pytest.mark.asyncio
async def test_route_rate_limit_uses_redis_backend_when_configured(
    client: AsyncClient, monkeypatch
):
    """FastAPI `rate_limit` dependency invokes RedisSlidingWindowLimiter when RATE_LIMIT_BACKEND=redis."""
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("RATE_LIMIT_STANDARD_RPM", "1")
    get_settings.cache_clear()
    reset_rate_limiters()

    fake = FakeAsyncRedis()
    test_limiter = RedisSlidingWindowLimiter(
        redis_url="redis://localhost:6379/0",
        client=fake,  # type: ignore[arg-type]
    )
    monkeypatch.setattr("app.core.rate_limit._redis_backend", test_limiter)

    first = await client.get("/api/sessions")
    second = await client.get("/api/sessions")
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers.get("retry-after") == "42"
