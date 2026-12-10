"""Tests for ICP profiles CRUD, AE brief synthesis/export, async task runs, and DB-tailed SSE stream."""

from __future__ import annotations

import asyncio
import inspect
import json
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient

from app.api.tasks import get_task_events
from app.core.config import get_settings
from app.db import TaskRepository, get_db
from app.llm import LLMResponse, ToolCallPayload
from app.main import app as fastapi_app


def _enable_multi_tenant_auth(monkeypatch) -> None:
    keys = [
        {
            "key": "op-a",
            "principal_id": "op-a@alpha.test",
            "role": "operator",
            "tenant_id": "alpha",
        },
        {"key": "vw-a", "principal_id": "vw-a@alpha.test", "role": "viewer", "tenant_id": "alpha"},
        {
            "key": "rev-a",
            "principal_id": "rev-a@alpha.test",
            "role": "reviewer",
            "tenant_id": "alpha",
        },
        {"key": "op-b", "principal_id": "op-b@beta.test", "role": "operator", "tenant_id": "beta"},
    ]
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROSPECTIQ_API_KEYS", json.dumps(keys))
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_icp_profiles_crud_validation_and_tenant_isolation(client: AsyncClient, monkeypatch):
    """ICP profile CRUD validates non-blank criteria, rejects duplicates (409), and isolates tenants."""
    _enable_multi_tenant_auth(monkeypatch)

    # Defaults available to viewer
    defaults = await client.get("/api/icp-profiles/defaults", headers={"X-API-Key": "vw-a"})
    assert defaults.status_code == 200
    assert len(defaults.json()["criteria"]) >= 1

    # Viewer cannot create (403)
    assert (
        await client.post(
            "/api/icp-profiles",
            json={"name": "Blocked", "criteria": ["B2B SaaS"]},
            headers={"X-API-Key": "vw-a"},
        )
    ).status_code == 403

    # Blank criteria rejected (422)
    assert (
        await client.post(
            "/api/icp-profiles",
            json={"name": "Bad", "criteria": ["   ", ""]},
            headers={"X-API-Key": "op-a"},
        )
    ).status_code == 422

    # Valid creation by alpha operator
    created = await client.post(
        "/api/icp-profiles",
        json={
            "name": "Enterprise Fintech",
            "description": "US/EU regulated fintechs",
            "criteria": ["Payment APIs or developer platform", "Series B+ scale"],
            "value_proposition": "Automated compliance + outbound research",
            "default_outreach_tone": "executive",
        },
        headers={"X-API-Key": "op-a"},
    )
    assert created.status_code == 201
    profile_id = created.json()["id"]
    assert created.json()["tenant_id"] == "alpha"

    # Duplicate name for same tenant returns 409
    dup = await client.post(
        "/api/icp-profiles",
        json={"name": "Enterprise Fintech", "criteria": ["Developer tools"]},
        headers={"X-API-Key": "op-a"},
    )
    assert dup.status_code == 409

    # Beta tenant cannot list or delete Alpha's ICP profile
    assert (await client.get("/api/icp-profiles", headers={"X-API-Key": "op-b"})).json() == []
    assert (
        await client.delete(f"/api/icp-profiles/{profile_id}", headers={"X-API-Key": "op-b"})
    ).status_code == 404

    # Alpha operator deletes cleanly
    deleted = await client.delete(f"/api/icp-profiles/{profile_id}", headers={"X-API-Key": "op-a"})
    assert deleted.status_code == 200
    assert (await client.get("/api/icp-profiles", headers={"X-API-Key": "vw-a"})).json() == []


@pytest.mark.asyncio
async def test_session_brief_json_and_markdown_export(client: AsyncClient, monkeypatch):
    """GET /api/sessions/{id}/brief synthesizes qualification, evidence, dispatches, and Markdown."""
    _enable_multi_tenant_auth(monkeypatch)

    # Run qualifying investigation that populates memories cleanly
    step1 = LLMResponse(
        request_id="r_br_1",
        content=None,
        tool_calls=[
            ToolCallPayload(
                id="c_br_1",
                name="evaluate_lead_fit",
                arguments={
                    "company_name": "Stripe",
                    "offerings_summary": "Stripe offers B2B SaaS developer APIs for global payments.",
                },
            )
        ],
        model="gemini-test",
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        latency_ms=5.0,
    )
    step2 = LLMResponse(
        request_id="r_br_2",
        content="Stripe qualifies strongly with global developer payments APIs.",
        tool_calls=[],
        model="gemini-test",
        prompt_tokens=15,
        completion_tokens=15,
        total_tokens=30,
        latency_ms=5.0,
    )

    with patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step1, step2])):
        run_resp = await client.post(
            "/api/agent/run",
            json={"goal": "Investigate and qualify Stripe", "company_name": "Stripe"},
            headers={"X-API-Key": "op-a"},
        )
    assert run_resp.status_code == 200
    sess_id = run_resp.json()["session_id"]

    brief_json = await client.get(f"/api/sessions/{sess_id}/brief", headers={"X-API-Key": "vw-a"})
    assert brief_json.status_code == 200
    payload = brief_json.json()
    assert payload["session_id"] == sess_id
    assert payload["qualification"]["is_fit"] is True
    assert "Account Executive Brief: Stripe" in payload["markdown"]

    brief_md = await client.get(
        f"/api/sessions/{sess_id}/brief?format=markdown", headers={"X-API-Key": "vw-a"}
    )
    assert brief_md.status_code == 200
    assert brief_md.headers["content-type"].startswith("text/markdown")
    assert "# Account Executive Brief: Stripe" in brief_md.text

    # Cross-tenant brief returns 404
    assert (
        await client.get(f"/api/sessions/{sess_id}/brief", headers={"X-API-Key": "op-b"})
    ).status_code == 404


@pytest.mark.asyncio
async def test_run_async_initial_messages_persisted_across_hitl_resume_and_sse_events(
    client: AsyncClient, monkeypatch
):
    """
    `POST /api/agent/run-async` queues task (202), preserves `initial_messages` across HITL
    pause/resume, streams step/tool/done SSE events cleanly without holding Depends(get_db),
    and supports cancelling QUEUED tasks before execution.
    """
    _enable_multi_tenant_auth(monkeypatch)
    monkeypatch.setenv("TASK_EVENT_POLL_INTERVAL_SECONDS", "0.1")
    get_settings.cache_clear()

    # Verify SSE endpoint handler does not capture Depends(get_db) over lifetime of stream
    sig = inspect.signature(get_task_events)
    assert "db" not in sig.parameters

    step_hitl_1 = LLMResponse(
        request_id="r_async_1",
        content=None,
        tool_calls=[
            ToolCallPayload(
                id="c_async_1",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "vp@acme.test",
                    "subject": "Partner up",
                    "body": "Tailored intro",
                    "channel": "email",
                },
            )
        ],
        model="gemini-test",
        prompt_tokens=20,
        completion_tokens=15,
        total_tokens=35,
        latency_ms=5.0,
    )
    step_hitl_2 = LLMResponse(
        request_id="r_async_2",
        content="Completed outreach follow-up cleanly.",
        tool_calls=[],
        model="gemini-test",
        prompt_tokens=25,
        completion_tokens=10,
        total_tokens=35,
        latency_ms=5.0,
    )

    with patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step_hitl_1])):
        queued = await client.post(
            "/api/agent/run-async",
            json={
                "goal": "Research Acme and send intro email",
                "company_name": "Acme",
                "context": "VIP enterprise target",
                "allow_write_tools": True,
            },
            headers={"X-API-Key": "op-a"},
        )
        assert queued.status_code == 202
        q_data = queued.json()
        task_id = q_data["task_id"]
        sess_id = q_data["session_id"]

        # Read SSE events until WAITING_FOR_APPROVAL done frame
        frames: list[str] = []
        async with client.stream(
            "GET",
            f"/api/tasks/{task_id}/events",
            headers={"X-API-Key": "vw-a"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            async for line in stream_resp.aiter_lines():
                if line:
                    frames.append(line)

    joined = "\n".join(frames)
    assert "event: step_recorded" in joined
    assert "event: tool_update" in joined
    assert "WAITING_FOR_APPROVAL" in joined

    # Cross-tenant /events returns 404
    assert (
        await client.get(f"/api/tasks/{task_id}/events", headers={"X-API-Key": "op-b"})
    ).status_code == 404

    # Verify initial_messages were persisted onto the pre-created Task BEFORE pause
    db_gen = fastapi_app.dependency_overrides[get_db]()
    db_sess = await anext(db_gen)
    try:
        repo = TaskRepository(db_sess)
        t_row = await repo.get_task(task_id)
        assert t_row is not None
        assert t_row.initial_messages is not None, (
            f"Task row attrs: status={t_row.status!r} steps={t_row.steps_taken} msgs={t_row.initial_messages!r} goal={t_row.goal!r}"
        )
        assert any("VIP enterprise target" in str(m) for m in t_row.initial_messages)
        execs = await repo.get_tool_executions(task_id)
        pending_exec_id = execs[0].id
    finally:
        await db_gen.aclose()

    # Resume via approve preserves initial_messages & completes cleanly
    with patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step_hitl_2])):
        apr = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": pending_exec_id},
            headers={"X-API-Key": "rev-a"},
        )
    assert apr.status_code == 200
    assert apr.json()["status"] == "COMPLETED"

    # Also verify QUEUED task can be cancelled via TaskRepository.cancel_task and refused by mark_running
    db_gen2 = fastapi_app.dependency_overrides[get_db]()
    db2 = await anext(db_gen2)
    try:
        repo2 = TaskRepository(db2)
        qt = await repo2.create_task(
            session_id=sess_id, goal="Queued cancel check", status="QUEUED"
        )
        await db2.commit()
        cancelled = await repo2.cancel_task(qt.id, reason="Aborted before start")
        assert cancelled is not None
        assert cancelled.status == "CANCELLED"
        with pytest.raises(ValueError, match="terminal state 'CANCELLED'"):
            await repo2.mark_running(qt.id, locked_by="worker-x")
    finally:
        await db_gen2.aclose()

    await asyncio.sleep(0)
