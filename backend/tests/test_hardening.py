import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError

from app.core.config import Settings, get_settings
from app.core.rate_limit import SlidingWindowLimiter, reset_rate_limiters
from app.main import create_app


def test_settings_fail_closed_in_staging_and_production():
    """Production/staging Settings reject disabled auth, missing verifiers, placeholder Gemini key, and bad CORS."""
    with pytest.raises(ValueError, match="cors_allow_credentials"):
        Settings(
            environment="development",
            cors_allowed_origins=["*"],
            cors_allow_credentials=True,
        )

    with pytest.raises(ValueError, match="auth_enabled"):
        Settings(
            environment="production",
            auth_enabled=False,
            jwt_secret_key="sec",
            gemini_api_key="real-key",
        )

    with pytest.raises(ValueError, match="verifier"):
        Settings(
            environment="staging",
            auth_enabled=True,
            gemini_api_key="real-key",
        )

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Settings(
            environment="production",
            auth_enabled=True,
            jwt_secret_key="sec",
            gemini_api_key="your_gemini_api_key_here",
        )

    ok_prod = Settings(
        environment="production",
        auth_enabled=True,
        jwt_secret_key="prod-jwt-secret",
        gemini_api_key="AIzaRealProdKey",
    )
    assert ok_prod.docs_enabled is False


def test_create_app_disables_docs_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("JWT_SECRET_KEY", "prod-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaProdKey")
    get_settings.cache_clear()
    prod_app = create_app()
    assert isinstance(prod_app, FastAPI)
    assert prod_app.docs_url is None
    assert prod_app.openapi_url is None


@pytest.mark.asyncio
async def test_pure_asgi_middleware_sse_security_headers_cors_and_host_guard(
    client: AsyncClient, monkeypatch
):
    """Pure ASGI middleware preserves SSE streaming, propagates X-Request-Id, and enforces Host guard."""

    # 1. SSE stream works without buffering alongside X-Request-Id & security headers
    async def mock_stream():
        yield f"data: {json.dumps({'request_id': 'req_s1', 'delta': 'Hello'})}\n\n"
        yield f"event: done\ndata: {json.dumps({'request_id': 'req_s1', 'finish_reason': 'stop'})}\n\n"

    from fastapi.responses import StreamingResponse

    stream_resp_obj = StreamingResponse(
        mock_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )
    with patch("app.main.call_llm", new=AsyncMock(return_value=stream_resp_obj)):
        resp = await client.post(
            "/api/chat",
            json={"prompt": "Stream hello", "stream": True},
            headers={"X-Request-Id": "custom-trace-123", "Origin": "http://localhost:3000"},
        )
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "custom-trace-123"
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert '"delta": "Hello"' in resp.text

    # 2. Trusted host blocks untrusted host on /api/* while exempting /health and /ready
    monkeypatch.setenv("TRUSTED_HOSTS", '["api.prospectiq.example"]')
    get_settings.cache_clear()
    with patch("app.api.health.check_db_connection", new=AsyncMock(return_value=True)):
        probe = await client.get("/ready", headers={"Host": "127.0.0.1:8000"})
    assert probe.status_code == 200

    bad_host = await client.get("/api/tasks/missing", headers={"Host": "evil.example"})
    assert bad_host.status_code == 400
    assert bad_host.json()["detail"] == "Invalid host header"


@pytest.mark.asyncio
async def test_rate_limiter_enforces_429_and_evicts_bounded_keys(client: AsyncClient, monkeypatch):
    """Expensive routes return 429 + Retry-After and SlidingWindowLimiter bounds memory keys."""
    limiter = SlidingWindowLimiter(window_seconds=60.0)
    for i in range(15):
        allowed, _ = limiter.check_and_record(f"ip_{i}", limit=5, max_tracked_keys=5, now=100.0)
        assert allowed is True
    assert len(limiter._buckets) == 5

    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_EXPENSIVE_RPM", "2")
    get_settings.cache_clear()
    reset_rate_limiters()

    mock_llm_resp = AsyncMock(
        return_value={
            "request_id": "r1",
            "content": "ok",
            "finish_reason": "stop",
            "is_truncated": False,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "latency_ms": 1.0,
        }
    )
    from app.llm import LLMResponse

    with patch(
        "app.main.call_llm",
        new=AsyncMock(
            return_value=LLMResponse(request_id="r1", content="ok", finish_reason="stop")
        ),
    ):
        assert (await client.post("/api/chat", json={"prompt": "1"})).status_code == 200
        assert (await client.post("/api/chat", json={"prompt": "2"})).status_code == 200
        limited = await client.post("/api/chat", json={"prompt": "3"})
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert mock_llm_resp is not None


@pytest.mark.asyncio
async def test_sqlalchemy_and_unhandled_error_sanitization():
    """SQLAlchemyError -> sanitized 503 and unhandled Exception -> sanitized 500 with request_id."""
    test_app = create_app()

    @test_app.get("/api/_boom_db")
    async def _boom_db():
        raise OperationalError("SELECT secret_sql", {}, RuntimeError("pg down: dsn=postgres://pw"))

    @test_app.get("/api/_boom_unexpected")
    async def _boom_unexpected():
        raise RuntimeError("sensitive internal trace")

    transport = ASGITransport(app=test_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        db_resp = await ac.get("/api/_boom_db", headers={"X-Request-Id": "req-db-503"})
        assert db_resp.status_code == 503
        assert db_resp.json() == {
            "detail": "Database service unavailable",
            "request_id": "req-db-503",
        }
        assert "postgres://" not in db_resp.text

        err_resp = await ac.get("/api/_boom_unexpected", headers={"X-Request-Id": "req-err-500"})
        assert err_resp.status_code == 500
        assert err_resp.json() == {"detail": "Internal server error", "request_id": "req-err-500"}
        assert "sensitive internal trace" not in err_resp.text
