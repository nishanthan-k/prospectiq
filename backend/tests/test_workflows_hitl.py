import asyncio
import json
from typing import Any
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
    Task,
    TaskStep,
    ToolExecution,
    create_db_engine,
    get_db,
)
from app.llm import LLMResponse, LLMTimeoutError, ToolCallPayload
from app.main import app
from app.research.models import ExtractedPage


class FakeOutreachChannel:
    """In-memory OutreachChannel recording all dispatches cleanly."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_email(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: str | None = None,
        channel: str = "email",
    ) -> OutreachDeliveryResult:
        msg_id = f"msg_test_{len(self.sent) + 1}"
        self.sent.append(
            {
                "recipient_email": recipient_email,
                "subject": subject,
                "body": body,
                "recipient_name": recipient_name,
                "channel": channel,
                "provider_message_id": msg_id,
            }
        )
        return OutreachDeliveryResult(
            provider_message_id=msg_id,
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at="2026-11-30T19:10:00+00:00",
        )


@pytest_asyncio.fixture
async def file_backed_api(tmp_path):
    """Client + direct async session factory backed by a temp SQLite file for concurrency & DB checks."""
    db_file = tmp_path / "hitl_api.db"
    engine = create_db_engine(f"sqlite+aiosqlite:///{db_file}")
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
async def test_hitl_draft_then_send_pause_pending_list_and_approve(client: AsyncClient):
    """Agent drafts email, pauses on send_outreach_email, surfaces /approvals/pending, and completes after /approve."""
    channel = FakeOutreachChannel()

    turn1 = LLMResponse(
        request_id="r_draft",
        content="",
        finish_reason="tool_calls",
        prompt_tokens=40,
        completion_tokens=15,
        total_tokens=55,
        tool_calls=[
            ToolCallPayload(
                id="tc_draft",
                name="draft_outreach_email",
                arguments={
                    "recipient_email": "cto@acme.io",
                    "recipient_name": "Dana",
                    "company_name": "Acme",
                    "subject": "Quick AI automation idea",
                    "body": "Hi Dana, Acme can cut manual triage by 50%.",
                    "citing_urls": ["https://acme.io"],
                },
            )
        ],
    )
    turn2 = LLMResponse(
        request_id="r_send",
        content="",
        finish_reason="tool_calls",
        prompt_tokens=60,
        completion_tokens=20,
        total_tokens=80,
        tool_calls=[
            ToolCallPayload(
                id="tc_send",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "cto@acme.io",
                    "subject": "Quick AI automation idea",
                    "body": "Hi Dana, here is a quick note on automating triage at Acme.",
                    "channel": "email",
                },
            )
        ],
    )
    turn3 = LLMResponse(
        request_id="r_done",
        content='{"is_fit": true, "fit_score": 0.9, "status": "QUALIFIED", "summary": "Outreach sent."}',
        finish_reason="stop",
        prompt_tokens=50,
        completion_tokens=20,
        total_tokens=70,
    )

    with (
        patch("app.agent.runner.call_llm", side_effect=[turn1, turn2, turn3]),
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=channel.send_email),
        ),
    ):
        run_resp = await client.post(
            "/api/agent/run",
            json={
                "goal": "Draft and send an outreach email to Acme",
                "company_name": "Acme",
                "domain": "acme.io",
                "allow_write_tools": True,
            },
        )

        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert run_data["status"] == "WAITING_FOR_APPROVAL"
        assert run_data["is_completed"] is False
        assert len(run_data["pending_approvals"]) == 1
        assert len(channel.sent) == 0

        task_id = run_data["task_id"]
        session_id = run_data["session_id"]
        exec_id = run_data["pending_approvals"][0]["tool_execution_id"]

        # GET /api/approvals/pending lists this approval and supports session_id filter
        pending_resp = await client.get(f"/api/approvals/pending?session_id={session_id}")
        assert pending_resp.status_code == 200
        pending_items = pending_resp.json()
        assert len(pending_items) == 1
        assert pending_items[0]["tool_execution_id"] == exec_id
        assert pending_items[0]["task_id"] == task_id
        assert pending_items[0]["step_index"] == 1
        assert pending_items[0]["company_name"] == "Acme"

        wrong_filter = await client.get("/api/approvals/pending?session_id=sess_nonexistent")
        assert wrong_filter.status_code == 200
        assert wrong_filter.json() == []

        # POST /api/tasks/{task_id}/approve executes send once and finishes workflow
        approve_resp = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={
                "tool_execution_id": exec_id,
                "reviewer": "ae@prospectiq.ai",
                "reason": "Copy looks good",
            },
        )

    assert approve_resp.status_code == 200
    done = approve_resp.json()
    assert done["status"] == "COMPLETED"
    assert done["is_completed"] is True
    assert done["qualification"]["status"] == "QUALIFIED"
    assert done["pending_approvals"] == []
    assert len(channel.sent) == 1
    assert channel.sent[0]["recipient_email"] == "cto@acme.io"

    # Pending queue is now empty and task tools show APPROVED + COMPLETED
    assert (await client.get("/api/approvals/pending")).json() == []
    tools_resp = await client.get(f"/api/tasks/{task_id}/tools")
    assert tools_resp.status_code == 200
    tools = {t["tool_name"]: t for t in tools_resp.json()}
    assert tools["draft_outreach_email"]["status"] == "COMPLETED"
    assert tools["send_outreach_email"]["approval_status"] == "APPROVED"
    assert tools["send_outreach_email"]["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_mixed_parallel_read_write_in_session_route_and_reject_flow(client: AsyncClient):
    """Session route with allow_write_tools=True executes reads alongside parked writes and handles /reject."""
    channel = FakeOutreachChannel()
    sess_resp = await client.post(
        "/api/sessions",
        json={"title": "Stripe HITL", "company_name": "Stripe", "domain": "stripe.com"},
    )
    assert sess_resp.status_code == 201
    session_id = sess_resp.json()["id"]

    turn1 = LLMResponse(
        request_id="r_mix",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="tc_fetch",
                name="fetch_webpage",
                arguments={"url": "https://stripe.com"},
            ),
            ToolCallPayload(
                id="tc_send",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "wrong@stripe.com",
                    "subject": "Hello Stripe",
                    "body": "Initial outreach draft.",
                    "channel": "email",
                },
            ),
        ],
    )
    turn2 = LLMResponse(
        request_id="r_after_reject",
        content="Understood, did not send email per reviewer feedback.",
        finish_reason="stop",
    )
    mock_page = ExtractedPage(
        url="https://stripe.com",
        title="Stripe",
        content="Financial infrastructure for the internet.",
        chunks=["Financial infrastructure for the internet."],
        internal_links=[],
    )

    with (
        patch("app.agent.runner.call_llm", side_effect=[turn1, turn2]) as mock_llm,
        patch("app.agent.tools.definitions.extract_page", new=AsyncMock(return_value=mock_page)),
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=channel.send_email),
        ),
    ):
        run_resp = await client.post(
            f"/api/sessions/{session_id}/agent/run",
            json={"goal": "Research Stripe and email leadership", "allow_write_tools": True},
        )
        assert run_resp.status_code == 200
        paused = run_resp.json()
        assert paused["status"] == "WAITING_FOR_APPROVAL"
        assert paused["session_id"] == session_id
        assert len(paused["pending_approvals"]) == 1

        task_id = paused["task_id"]
        exec_id = paused["pending_approvals"][0]["tool_execution_id"]

        # Verify read tool already persisted on step 0 while write tool is still missing from tool_messages
        steps = (await client.get(f"/api/tasks/{task_id}/steps")).json()
        assert len(steps) == 1
        assert [m["tool_call_id"] for m in steps[0]["tool_messages"]] == ["tc_fetch"]

        # Reject the email
        reject_resp = await client.post(
            f"/api/tasks/{task_id}/reject",
            json={
                "tool_execution_id": exec_id,
                "reviewer": "manager@prospectiq.ai",
                "reason": "Wrong recipient email",
            },
        )

    assert reject_resp.status_code == 200
    done = reject_resp.json()
    assert done["status"] == "COMPLETED"
    assert done["is_completed"] is True
    assert "did not send email" in done["final_answer"].lower()
    assert len(channel.sent) == 0

    # Verify LLM on Turn 2 received exact rejection payload for tc_send
    second_call_msgs = mock_llm.call_args_list[1].args[0].messages
    tool_msgs = [m for m in second_call_msgs if m.get("role") == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"tc_fetch", "tc_send"}
    rej_msg = next(m for m in tool_msgs if m["tool_call_id"] == "tc_send")
    assert json.loads(rej_msg["content"])["status"] == "rejected"


@pytest.mark.asyncio
async def test_multi_approval_edit_validation_duplicate_guard_and_504_durability(file_backed_api):
    """Covers 422 edit validation, multi-approval sequencing, 409 duplicate approve, and 504 commit durability."""
    client, db_factory = file_backed_api
    channel = FakeOutreachChannel()

    turn1 = LLMResponse(
        request_id="r_multi",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="tc_s1",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "one@acme.io",
                    "subject": "Note 1",
                    "body": "Original body one.",
                    "channel": "email",
                },
            ),
            ToolCallPayload(
                id="tc_s2",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "two@acme.io",
                    "subject": "Note 2",
                    "body": "Original body two.",
                    "channel": "email",
                },
            ),
        ],
    )
    turn2_ok = LLMResponse(
        request_id="r_final",
        content="Both approved outreach emails delivered.",
        finish_reason="stop",
    )

    with (
        patch(
            "app.agent.runner.call_llm",
            side_effect=[turn1, LLMTimeoutError("llm_504", 30.0), turn2_ok],
        ) as mock_llm,
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=channel.send_email),
        ),
    ):
        run_resp = await client.post(
            "/api/agent/run",
            json={"goal": "Email two contacts at Acme", "allow_write_tools": True},
        )
        assert run_resp.status_code == 200
        paused = run_resp.json()
        task_id = paused["task_id"]
        assert len(paused["pending_approvals"]) == 2
        exec_1 = paused["pending_approvals"][0]["tool_execution_id"]
        exec_2 = paused["pending_approvals"][1]["tool_execution_id"]

        # 1. Invalid modified_arguments -> HTTP 422 before mutating state
        bad_edit = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={
                "tool_execution_id": exec_1,
                "reviewer": "alice",
                "modified_arguments": {
                    "recipient_email": "invalid-email",
                    "subject": "x",
                    "body": "y",
                },
            },
        )
        assert bad_edit.status_code == 422
        assert (await client.get(f"/api/tasks/{task_id}")).json()[
            "status"
        ] == "WAITING_FOR_APPROVAL"

        # 2. Approve first tool with valid edit -> still WAITING_FOR_APPROVAL on exec_2
        ok_1 = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={
                "tool_execution_id": exec_1,
                "reviewer": "alice",
                "modified_arguments": {
                    "recipient_email": "edited1@acme.io",
                    "subject": "Edited Subject 1",
                    "body": "Edited body one.",
                    "channel": "email",
                },
            },
        )
        assert ok_1.status_code == 200
        ok_1_data = ok_1.json()
        assert ok_1_data["status"] == "WAITING_FOR_APPROVAL"
        assert [p["tool_execution_id"] for p in ok_1_data["pending_approvals"]] == [exec_2]
        assert mock_llm.call_count == 1  # Did NOT resume early
        assert len(channel.sent) == 1
        assert channel.sent[0]["recipient_email"] == "edited1@acme.io"

        # Verify original input_arguments kept + reviewed_arguments persisted
        async with db_factory() as s:
            ex1_row = (
                await s.execute(select(ToolExecution).where(ToolExecution.id == exec_1))
            ).scalar_one()
            assert ex1_row.input_arguments["recipient_email"] == "one@acme.io"
            assert ex1_row.reviewed_arguments["recipient_email"] == "edited1@acme.io"

        # 3. Duplicate approve on exec_1 while task waits on exec_2 -> HTTP 409 Conflict
        dup_resp = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": exec_1, "reviewer": "alice"},
        )
        assert dup_resp.status_code == 409
        assert len(channel.sent) == 1

        # 4. Approve exec_2 -> dispatch commits BEFORE resume() hits LLMTimeoutError -> HTTP 504
        timeout_resp = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": exec_2, "reviewer": "alice"},
        )
        assert timeout_resp.status_code == 504
        assert len(channel.sent) == 2

        # Both OutreachDispatches stay SENT and TaskStep holds both tool messages despite 504!
        async with db_factory() as s:
            dispatches = (await s.execute(select(OutreachDispatch))).scalars().all()
            assert len(dispatches) == 2
            assert all(d.status == "SENT" for d in dispatches)
            step = (
                await s.execute(select(TaskStep).where(TaskStep.task_id == task_id))
            ).scalar_one()
            assert len(step.tool_messages) == 2
            task_row = (await s.execute(select(Task).where(Task.id == task_id))).scalar_one()
            assert task_row.status == "FAILED"
            task_row.status = "INTERRUPTED"
            await s.commit()

        # 5. Resume after transient timeout finishes without re-sending either email
        resumed = await client.post(f"/api/tasks/{task_id}/resume")
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "COMPLETED"
        assert len(channel.sent) == 2


@pytest.mark.asyncio
async def test_concurrent_approve_race_and_cancel_endpoints(file_backed_api):
    """Concurrent /approve requests yield one 200 and one 409 with zero double-sends; /cancel enforces state."""
    client, _ = file_backed_api
    channel = FakeOutreachChannel()

    turn1 = LLMResponse(
        request_id="r_c1",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="tc_race",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "race@acme.io",
                    "subject": "Race test",
                    "body": "Race test body.",
                    "channel": "email",
                },
            )
        ],
    )
    turn2 = LLMResponse(request_id="r_c2", content="Done.", finish_reason="stop")

    with (
        patch("app.agent.runner.call_llm", side_effect=[turn1, turn2, turn1]),
        patch(
            "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
            new=AsyncMock(side_effect=channel.send_email),
        ),
    ):
        run1 = await client.post(
            "/api/agent/run",
            json={"goal": "Race send", "allow_write_tools": True},
        )
        task_id = run1.json()["task_id"]
        exec_id = run1.json()["pending_approvals"][0]["tool_execution_id"]

        r_a, r_b = await asyncio.gather(
            client.post(
                f"/api/tasks/{task_id}/approve",
                json={"tool_execution_id": exec_id, "reviewer": "revA"},
            ),
            client.post(
                f"/api/tasks/{task_id}/approve",
                json={"tool_execution_id": exec_id, "reviewer": "revB"},
            ),
        )
        statuses = sorted([r_a.status_code, r_b.status_code])
        assert statuses == [200, 409]
        assert len(channel.sent) == 1

        # Cancelling COMPLETED task -> 409 Conflict
        cancel_done = await client.post(f"/api/tasks/{task_id}/cancel", json={"reason": "too late"})
        assert cancel_done.status_code == 409

        # Cancelling missing task -> 404 Not Found
        assert (await client.post("/api/tasks/task_missing/cancel")).status_code == 404

        # Wrong tool_execution_id on /approve -> 404
        run2 = await client.post(
            "/api/agent/run",
            json={"goal": "Cancel me", "allow_write_tools": True},
        )
        task_id_2 = run2.json()["task_id"]
        bad_tool = await client.post(
            f"/api/tasks/{task_id_2}/approve",
            json={"tool_execution_id": "texec_does_not_exist"},
        )
        assert bad_tool.status_code == 404

        # Cancel WAITING_FOR_APPROVAL task -> 200 CANCELLED
        cancel_ok = await client.post(
            f"/api/tasks/{task_id_2}/cancel", json={"reason": "No longer needed"}
        )
        assert cancel_ok.status_code == 200
        assert cancel_ok.json()["status"] == "CANCELLED"
        assert cancel_ok.json()["error_message"] == "No longer needed"
