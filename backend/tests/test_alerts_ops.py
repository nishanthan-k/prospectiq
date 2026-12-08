import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.db import Base, Session, Task, TaskStep, ToolExecution, create_db_engine, get_db
from app.main import run_ops_watchdog_tick
from app.observability import emit_alert, get_alert_dispatcher, observe_llm_request


def _setup_ops_auth(monkeypatch, *, metrics_token: str = "prom-secret-token") -> None:
    keys = [
        {
            "key": "piq-viewer",
            "principal_id": "viewer@acme.test",
            "role": "viewer",
            "tenant_id": "default",
        },
        {
            "key": "piq-admin",
            "principal_id": "admin@acme.test",
            "role": "admin",
            "tenant_id": "default",
        },
    ]
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROSPECTIQ_API_KEYS", json.dumps(keys))
    monkeypatch.setenv("METRICS_TOKEN", metrics_token)
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_metrics_token_is_db_free_and_uses_matched_route_templates(
    client: AsyncClient, monkeypatch
):
    """
    `/metrics` authenticates `METRICS_TOKEN` without DB calls (survives DB outages)
    and records Prometheus metrics labeled by matched route template.
    """
    _setup_ops_auth(monkeypatch, metrics_token="prom-secret-token")

    # Wrong/missing metrics token returns 401
    assert (await client.get("/metrics")).status_code == 401
    assert (
        await client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
    ).status_code == 401

    # Generate an authenticated call to a parametrized route
    create_resp = await client.post(
        "/api/sessions",
        json={"title": "Metrics Session"},
        headers={"X-API-Key": "piq-admin"},
    )
    assert create_resp.status_code == 201
    sess_id = create_resp.json()["id"]
    detail_resp = await client.get(
        f"/api/sessions/{sess_id}",
        headers={"X-API-Key": "piq-admin"},
    )
    assert detail_resp.status_code == 200

    # Simulate DB engine failure while scraping `/metrics` with valid METRICS_TOKEN
    with patch(
        "app.api.ops.get_session_factory",
        side_effect=RuntimeError("Postgres unavailable"),
    ):
        metrics_resp = await client.get(
            "/metrics",
            headers={"Authorization": "Bearer prom-secret-token"},
        )
    assert metrics_resp.status_code == 200
    body = metrics_resp.text
    assert "prospectiq_http_requests_total" in body
    assert 'path="/api/sessions/{session_id}"' in body
    assert sess_id not in body

    # Without METRICS_TOKEN, `/metrics` requires admin API key (403 for viewer, 200 for admin)
    monkeypatch.setenv("METRICS_TOKEN", "")
    get_settings.cache_clear()
    assert (await client.get("/metrics", headers={"X-API-Key": "piq-viewer"})).status_code == 403


@pytest.mark.asyncio
async def test_alert_cooldown_abuse_burst_and_ops_endpoints(client: AsyncClient, monkeypatch):
    """AlertDispatcher enforces cooldown deduplication, abuse bursts emit WARNING, and /api/ops/* require admin."""
    _setup_ops_auth(monkeypatch)
    monkeypatch.setenv("ALERT_COOLDOWN_SECONDS", "300")
    get_settings.cache_clear()

    # Viewer gets 403 on ops endpoints
    assert (
        await client.get("/api/ops/status", headers={"X-API-Key": "piq-viewer"})
    ).status_code == 403
    assert (
        await client.get("/api/ops/alerts", headers={"X-API-Key": "piq-viewer"})
    ).status_code == 403

    # Cooldown suppresses identical dedupe_key alerts
    first = emit_alert(
        severity="WARNING",
        category="llm_timeout",
        title="Timeout",
        message="First occurrence",
        dedupe_key="gemini-2.5-flash",
    )
    second = emit_alert(
        severity="WARNING",
        category="llm_timeout",
        title="Timeout",
        message="Suppressed duplicate",
        dedupe_key="gemini-2.5-flash",
    )
    assert first is not None
    assert second is None

    # Exceeding the 10-per-60s security failure threshold triggers auth_abuse_burst alert
    for _ in range(11):
        r = await client.get("/api/sessions", headers={"X-API-Key": "bad-key"})
        assert r.status_code == 401

    alerts_resp = await client.get("/api/ops/alerts?limit=20", headers={"X-API-Key": "piq-admin"})
    assert alerts_resp.status_code == 200
    categories = [a["category"] for a in alerts_resp.json()]
    assert "llm_timeout" in categories
    assert "auth_abuse_burst" in categories

    observe_llm_request("gemini-test", "success")
    status_resp = await client.get("/api/ops/status", headers={"X-API-Key": "piq-admin"})
    assert status_resp.status_code == 200
    payload = status_resp.json()
    assert payload["db_connected"] is True
    assert payload["backlog"]["pending_approvals"] == 0
    assert payload["recent_alerts_count"] >= 2


@pytest.mark.asyncio
async def test_watchdog_tick_flags_unknown_tools_and_stale_approval_sla(tmp_path, monkeypatch):
    """
    `run_ops_watchdog_tick` sweeps expired leases -> flags non-idempotent IN_FLIGHT tools UNKNOWN,
    detects stale pending approvals past `approval_sla_seconds`, ignores soft-deleted sessions,
    and updates `/api/ops/status` & `/api/ops/alerts`.
    """
    _setup_ops_auth(monkeypatch)
    monkeypatch.setenv("APPROVAL_SLA_SECONDS", "60")
    get_settings.cache_clear()

    db_file = tmp_path / "watchdog.db"
    engine = create_db_engine(f"sqlite+aiosqlite:///{db_file}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(timezone.utc)
    stale_time = now - timedelta(minutes=10)
    expired_lease = now - timedelta(minutes=5)

    async with factory() as db:
        active_sess = Session(id="sess_active", title="Active Co", tenant_id="default")
        deleted_sess = Session(
            id="sess_deleted", title="Deleted Co", tenant_id="default", is_deleted=True
        )
        db.add_all([active_sess, deleted_sess])

        # Task 1: expired RUNNING lease with RUNNING non-idempotent tool -> flagged UNKNOWN
        t1 = Task(
            id="task_expired",
            session_id="sess_active",
            goal="Send email",
            status="RUNNING",
            locked_by="crashed-worker",
            lease_expires_at=expired_lease,
            steps_taken=1,
        )
        s1 = TaskStep(
            id="step_expired_1",
            task_id="task_expired",
            step_index=0,
            assistant_message={"role": "assistant", "content": None},
        )
        ex_unknown = ToolExecution(
            id="exec_inflight_write",
            task_id="task_expired",
            step_id="step_expired_1",
            idempotency_key="task_expired:0:c1",
            tool_name="send_outreach_email",
            tool_call_id="c1",
            status="RUNNING",
            is_idempotent=False,
            permission_level="WRITE_ACTION",
            approval_status="APPROVED",
        )

        # Task 2: active session with stale pending approval
        t2 = Task(
            id="task_stale_apr",
            session_id="sess_active",
            goal="Await review",
            status="WAITING_FOR_APPROVAL",
            steps_taken=1,
        )
        ex_stale = ToolExecution(
            id="exec_stale_apr",
            task_id="task_stale_apr",
            idempotency_key="task_stale_apr:0:c2",
            tool_name="send_outreach_email",
            tool_call_id="c2",
            status="PENDING_APPROVAL",
            is_idempotent=False,
            permission_level="WRITE_ACTION",
            approval_status="PENDING",
            created_at=stale_time,
        )

        # Task 3: soft-deleted session stale approval MUST be ignored
        t3 = Task(
            id="task_deleted_apr",
            session_id="sess_deleted",
            goal="Deleted",
            status="WAITING_FOR_APPROVAL",
            steps_taken=1,
        )
        ex_deleted = ToolExecution(
            id="exec_deleted_apr",
            task_id="task_deleted_apr",
            idempotency_key="task_deleted_apr:0:c3",
            tool_name="send_outreach_email",
            tool_call_id="c3",
            status="PENDING_APPROVAL",
            is_idempotent=False,
            permission_level="WRITE_ACTION",
            approval_status="PENDING",
            created_at=stale_time,
        )

        db.add_all([t1, s1, ex_unknown, t2, ex_stale, t3, ex_deleted])
        await db.commit()

    tick_summary = await run_ops_watchdog_tick(session_factory=factory)
    assert tick_summary["unknown_tools_flagged"] == 1
    assert tick_summary["pending_approvals"] == 1
    assert tick_summary["stale_pending_approvals"] == 1
    assert tick_summary["unknown_tools"] == 1

    alert_categories = [a["category"] for a in get_alert_dispatcher().list_recent(limit=20)]
    assert "unknown_tool" in alert_categories
    assert "approval_sla_breached" in alert_categories

    # Also verify /api/ops/status matches backlog counts directly over HTTP
    from httpx import ASGITransport

    from app.main import app as fastapi_app

    async def _override_db():
        async with factory() as s:
            yield s

    fastapi_app.dependency_overrides[get_db] = _override_db
    try:
        async with AsyncClient(
            transport=ASGITransport(app=fastapi_app), base_url="http://test"
        ) as ac:
            st = await ac.get("/api/ops/status", headers={"X-API-Key": "piq-admin"})
            assert st.status_code == 200
            backlog = st.json()["backlog"]
            assert backlog["pending_approvals"] == 1
            assert backlog["stale_pending_approvals"] == 1
            assert backlog["unknown_non_idempotent_tools"] == 1
            assert backlog["interrupted_tasks"] == 1
    finally:
        fastapi_app.dependency_overrides.clear()
        await engine.dispose()
