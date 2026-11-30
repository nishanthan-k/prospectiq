from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.tools.outreach import OutreachDeliveryResult
from app.db import (
    Base,
    OutreachDispatch,
    SessionRepository,
    TaskRepository,
    create_db_engine,
    get_db,
)
from app.llm import LLMResponse, ToolCallPayload
from app.main import app, lifespan
from app.research.models import ExtractedPage


@pytest_asyncio.fixture
async def recovery_api():
    """Isolated client + direct session factory for simulating mid-run worker crashes."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    async def _override_get_db():
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=app)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac, factory
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


@pytest.mark.asyncio
async def test_sigkill_after_step_unstarted_tool_sweep_and_resume(recovery_api):
    """Expired RUNNING task with unstarted step tools sweeps to INTERRUPTED and completes on /resume."""
    client, factory = recovery_api

    async with factory() as s:
        s_repo = SessionRepository(s)
        t_repo = TaskRepository(s)
        sess = await s_repo.create_session(title="Acme", company_name="Acme", domain="acme.io")

        crashed = await t_repo.create_task(
            session_id=sess.id,
            goal="Research Acme offerings",
            max_steps=4,
            locked_by="dead-worker",
            lease_seconds=1,
            allow_write_tools=True,
            initial_messages=[{"role": "user", "content": "Research Acme offerings"}],
        )
        crashed.status = "RUNNING"
        crashed.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=30)
        crashed.total_tokens = 45
        await t_repo.record_step(
            task_id=crashed.id,
            step_index=0,
            assistant_message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_unstarted_fetch",
                        "type": "function",
                        "function": {
                            "name": "fetch_webpage",
                            "arguments": '{"url": "https://acme.io"}',
                        },
                    }
                ],
            },
            prompt_tokens=30,
            completion_tokens=15,
            latency_ms=10.0,
        )

        # Sibling active task must stay untouched by sweep
        sibling = await t_repo.create_task(
            session_id=sess.id,
            goal="Active sibling",
            max_steps=3,
            locked_by="live-worker",
            lease_seconds=300,
        )
        await t_repo.mark_running(sibling.id, locked_by="live-worker", lease_seconds=300)
        await s.commit()

        crashed_id = crashed.id
        sibling_id = sibling.id

    sweep_resp = await client.post("/api/workflows/sweep-leases")
    assert sweep_resp.status_code == 200
    sweep = sweep_resp.json()
    assert sweep["interrupted_task_ids"] == [crashed_id]
    assert sweep["unknown_tools_flagged"] == 0
    assert (await client.get(f"/api/tasks/{sibling_id}")).json()["status"] == "RUNNING"

    mock_page = ExtractedPage(
        url="https://acme.io",
        title="Acme",
        content="Acme builds durable enterprise automation.",
        chunks=["Acme builds durable enterprise automation."],
        internal_links=[],
    )
    turn_resume = LLMResponse(
        request_id="r_res",
        content=(
            '{"is_fit": true, "fit_score": 0.9, "status": "QUALIFIED", '
            '"summary": "Acme delivers durable enterprise automation (https://acme.io)."}'
        ),
        finish_reason="stop",
        prompt_tokens=40,
        completion_tokens=20,
        total_tokens=60,
    )

    with (
        patch("app.agent.runner.call_llm", side_effect=[turn_resume]),
        patch("app.agent.tools.definitions.extract_page", new=AsyncMock(return_value=mock_page)),
    ):
        res_resp = await client.post(
            f"/api/tasks/{crashed_id}/resume", json={"worker_id": "recovery-worker"}
        )

    assert res_resp.status_code == 200
    data = res_resp.json()
    assert data["status"] == "COMPLETED"
    assert data["is_completed"] is True
    assert data["qualification"]["status"] == "QUALIFIED"
    assert data["total_tokens"] == 105
    assert any(tc["tool_name"] == "fetch_webpage" for tc in data["tool_calls"])


@pytest.mark.asyncio
async def test_sigkill_mid_write_tool_halts_until_reconcile(recovery_api):
    """Orphaned RUNNING write tool -> sweep flags UNKNOWN -> /resume halts -> /reconcile unlocks /resume."""
    client, factory = recovery_api
    sent_counter = []

    class RecordingChannel:
        async def send_email(self, **kwargs):
            sent_counter.append(kwargs)
            return OutreachDeliveryResult(
                provider_message_id="unexpected",
                recipient_email=kwargs["recipient_email"],
                subject=kwargs["subject"],
                channel=kwargs.get("channel", "email"),
                sent_at="2026-11-30T19:10:00+00:00",
            )

    recorder = RecordingChannel()

    async def _seed_mid_send_crash(tag: str) -> tuple[str, str]:
        async with factory() as s:
            s_repo = SessionRepository(s)
            t_repo = TaskRepository(s)
            sess = await s_repo.create_session(
                title=f"Crash {tag}", company_name="Beta", domain="beta.io"
            )
            task = await t_repo.create_task(
                session_id=sess.id,
                goal="Send intro to Beta",
                max_steps=4,
                locked_by="crashed-worker",
                lease_seconds=1,
                allow_write_tools=True,
                initial_messages=[{"role": "user", "content": "Send intro to Beta"}],
            )
            task.status = "RUNNING"
            task.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=20)
            step = await t_repo.record_step(
                task_id=task.id,
                step_index=0,
                assistant_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"tc_{tag}",
                            "type": "function",
                            "function": {
                                "name": "send_outreach_email",
                                "arguments": '{"recipient_email": "vp@beta.io", "subject": "Hi", "body": "Body", "channel": "email"}',
                            },
                        }
                    ],
                },
            )
            exec_row = await t_repo.start_tool_execution(
                task_id=task.id,
                step_id=step.id,
                tool_name="send_outreach_email",
                tool_call_id=f"tc_{tag}",
                input_arguments={
                    "recipient_email": "vp@beta.io",
                    "subject": "Hi",
                    "body": "Body",
                    "channel": "email",
                },
                is_idempotent=False,
                permission_level="write_action",
                approval_status="APPROVED",
            )
            await t_repo.acquire_outreach_dispatch(
                task_id=task.id,
                tool_execution_id=exec_row.id,
                idempotency_key=exec_row.idempotency_key,
                recipient_email="vp@beta.io",
                subject="Hi",
                body="Body",
                channel="email",
            )
            await s.commit()
            return task.id, exec_row.id

    # --- Case A: Sweep -> /resume halts -> /reconcile(CONFIRMED_SUCCEEDED) -> /resume completes ---
    task_a, exec_a = await _seed_mid_send_crash("A")
    sweep_a = (await client.post("/api/workflows/sweep-leases")).json()
    assert task_a in sweep_a["interrupted_task_ids"]
    assert sweep_a["unknown_tools_flagged"] == 1

    tools_a = (await client.get(f"/api/tasks/{task_a}/tools")).json()
    assert tools_a[0]["status"] == "UNKNOWN"

    with (
        patch("app.agent.runner.call_llm") as mock_llm,
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=recorder.send_email),
        ),
    ):
        halted = await client.post(f"/api/tasks/{task_a}/resume")
        assert halted.status_code == 200
        assert halted.json()["status"] == "WAITING_FOR_APPROVAL"
        assert halted.json()["pending_approvals"][0]["tool_execution_id"] == exec_a
        assert mock_llm.call_count == 0

    rec_a = await client.post(
        f"/api/tasks/{task_a}/reconcile",
        json={
            "tool_execution_id": exec_a,
            "outcome": "CONFIRMED_SUCCEEDED",
            "reviewer": "ops@prospectiq.ai",
            "note": "Confirmed delivered in SES logs",
            "external_id": "ses_999",
        },
    )
    assert rec_a.status_code == 200
    assert rec_a.json() == {
        "task_id": task_a,
        "tool_execution_id": exec_a,
        "tool_status": "COMPLETED",
        "task_status": "INTERRUPTED",
        "eligible_for_resume": True,
    }

    # Re-reconciling a resolved tool -> 409 Conflict
    rec_conflict = await client.post(
        f"/api/tasks/{task_a}/reconcile",
        json={
            "tool_execution_id": exec_a,
            "outcome": "CONFIRMED_NOT_EXECUTED",
            "note": "Oops",
        },
    )
    assert rec_conflict.status_code == 409

    with (
        patch(
            "app.agent.runner.call_llm",
            side_effect=[
                LLMResponse(request_id="r_a", content="Confirmed sent.", finish_reason="stop")
            ],
        ),
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=recorder.send_email),
        ),
    ):
        resumed_a = await client.post(f"/api/tasks/{task_a}/resume")
        assert resumed_a.status_code == 200
        assert resumed_a.json()["status"] == "COMPLETED"
        assert len(sent_counter) == 0

    async with factory() as s:
        disp_a = (
            await s.execute(select(OutreachDispatch).where(OutreachDispatch.task_id == task_a))
        ).scalar_one()
        assert disp_a.status == "SENT"
        assert disp_a.provider_message_id == "ses_999"

    # --- Case B: Direct /reconcile(CONFIRMED_NOT_EXECUTED) straight from INTERRUPTED -> /resume ---
    task_b, exec_b = await _seed_mid_send_crash("B")
    assert (await client.post("/api/workflows/sweep-leases")).status_code == 200

    rec_b = await client.post(
        f"/api/tasks/{task_b}/reconcile",
        json={
            "tool_execution_id": exec_b,
            "outcome": "CONFIRMED_NOT_EXECUTED",
            "reviewer": "ops@prospectiq.ai",
            "note": "Confirmed absent from SES outbox",
        },
    )
    assert rec_b.status_code == 200
    assert rec_b.json()["tool_status"] == "FAILED"
    assert rec_b.json()["task_status"] == "INTERRUPTED"

    with (
        patch(
            "app.agent.runner.call_llm",
            side_effect=[
                LLMResponse(
                    request_id="r_b",
                    content="Confirmed email was not dispatched; halting outreach.",
                    finish_reason="stop",
                )
            ],
        ) as mock_llm_b,
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=recorder.send_email),
        ),
    ):
        resumed_b = await client.post(f"/api/tasks/{task_b}/resume")
        assert resumed_b.status_code == 200
        assert resumed_b.json()["status"] == "COMPLETED"
        assert len(sent_counter) == 0
        msgs = mock_llm_b.call_args_list[0].args[0].messages
        tmsg = next(m for m in msgs if m.get("role") == "tool")
        assert "not_executed" in tmsg["content"]


@pytest.mark.asyncio
async def test_resume_preserves_cycle_detection_memories_and_write_config(recovery_api):
    """Cross-restart resume seeds call_signatures cycle breaker, citations, memories, and task config."""
    client, factory = recovery_api

    async with factory() as s:
        s_repo = SessionRepository(s)
        t_repo = TaskRepository(s)
        sess = await s_repo.create_session(title="Gamma", company_name="Gamma", domain="gamma.io")
        task = await t_repo.create_task(
            session_id=sess.id,
            goal="Evaluate Gamma",
            max_steps=5,
            locked_by="w1",
            lease_seconds=1,
            allow_write_tools=True,
            allowed_tools=["fetch_webpage", "send_outreach_email"],
            initial_messages=[{"role": "user", "content": "Evaluate Gamma"}],
        )
        task.status = "INTERRUPTED"
        task.lease_expires_at = None
        step = await t_repo.record_step(
            task_id=task.id,
            step_index=0,
            assistant_message={
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_loop_0",
                        "type": "function",
                        "function": {
                            "name": "fetch_webpage",
                            "arguments": '{"url": "https://gamma.io"}',
                        },
                    }
                ],
            },
            prompt_tokens=25,
            completion_tokens=10,
        )
        await t_repo.append_step_tool_message(
            step.id,
            {
                "role": "tool",
                "tool_call_id": "tc_loop_0",
                "name": "fetch_webpage",
                "content": '{"url": "https://gamma.io", "title": "Gamma"}',
            },
        )
        ex = await t_repo.start_tool_execution(
            task_id=task.id,
            step_id=step.id,
            tool_name="fetch_webpage",
            tool_call_id="tc_loop_0",
            input_arguments={"url": "https://gamma.io"},
        )
        await t_repo.complete_tool_execution(
            ex.id,
            {
                "url": "https://gamma.io",
                "title": "Gamma",
                "content": "Gamma provides Enterprise AI workflows for modern revenue teams.",
                "chunks": ["Gamma provides Enterprise AI workflows for modern revenue teams."],
            },
            latency_ms=12.0,
        )
        await s.commit()
        task_id = task.id
        sess_id = sess.id

    # Resumed Turn 1 repeats identical fetch_webpage(https://gamma.io) -> cycle breaker injected!
    turn_repeat = LLMResponse(
        request_id="r_rep",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="tc_loop_1", name="fetch_webpage", arguments={"url": "https://gamma.io"}
            )
        ],
    )
    turn_done = LLMResponse(
        request_id="r_fin",
        content=(
            '{"is_fit": true, "fit_score": 0.9, "status": "QUALIFIED", '
            '"citations": [{"claim": "Enterprise AI", "source_url": "https://gamma.io", '
            '"quote": "Gamma provides Enterprise AI workflows"}], '
            '"summary": "Gamma offers Enterprise AI."}'
        ),
        finish_reason="stop",
    )
    mock_page = ExtractedPage(
        url="https://gamma.io",
        title="Gamma",
        content="Enterprise AI platform",
        chunks=["Enterprise AI platform"],
        internal_links=[],
    )

    with (
        patch("app.agent.runner.call_llm", side_effect=[turn_repeat, turn_done]) as mock_llm,
        patch("app.agent.tools.definitions.extract_page", new=AsyncMock(return_value=mock_page)),
    ):
        resp = await client.post(f"/api/tasks/{task_id}/resume")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "COMPLETED"
    assert data["qualification"]["status"] == "QUALIFIED"
    assert [c["source_url"] for c in data["citations"]] == ["https://gamma.io"]

    # Turn 2 messages should include _system_note cycle breaker from seeded step 0 signature
    turn2_msgs = mock_llm.call_args_list[1].args[0].messages
    repeated_msg = next(m for m in turn2_msgs if m.get("tool_call_id") == "tc_loop_1")
    assert "_system_note" in repeated_msg["content"]

    # Qualification verdict persisted into SessionMemory
    mems = (await client.get(f"/api/sessions/{sess_id}/memories")).json()
    assert any(m["key"] == "qualification.latest" for m in mems)


@pytest.mark.asyncio
async def test_lifespan_startup_runs_and_handles_sweep_failure():
    """FastAPI lifespan triggers startup lease sweep and gracefully survives DB unavailability."""
    with patch(
        "app.main.sweep_expired_workflow_leases", new=AsyncMock(return_value={})
    ) as mock_sweep:
        async with lifespan(app):
            pass
        assert mock_sweep.await_count == 1

    with patch(
        "app.main.sweep_expired_workflow_leases",
        new=AsyncMock(side_effect=RuntimeError("db offline")),
    ):
        async with lifespan(app):
            pass
