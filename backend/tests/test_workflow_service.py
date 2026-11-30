import json
from datetime import datetime, timedelta, timezone
from typing import Optional
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.models import AgentRunRequest
from app.agent.service import run_sales_agent
from app.agent.tools import (
    DraftOutreachEmailTool,
    OutreachDeliveryResult,
    SendOutreachEmailTool,
    ToolRegistry,
    get_default_registry,
)
from app.agent.workflows import (
    approve_tool_execution,
    cancel_workflow_task,
    reconcile_unknown_tool,
    reject_tool_execution,
    resume_interrupted_task,
    sweep_expired_workflow_leases,
)
from app.db import Base, TaskConflictError, TaskRepository, create_db_engine
from app.llm import LLMResponse, LLMTimeoutError, ToolCallPayload


class SpyChannel:
    """In-memory spy channel counting outbound email dispatches."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def send_email(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> OutreachDeliveryResult:
        self.calls.append(
            {
                "recipient_email": recipient_email,
                "subject": subject,
                "body": body,
                "recipient_name": recipient_name,
                "channel": channel,
            }
        )
        return OutreachDeliveryResult(
            provider_message_id=f"msg_spy_{len(self.calls)}",
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at="2026-11-30T15:00:00+00:00",
            simulated=False,
        )


def _registry_with_spy(spy: SpyChannel) -> ToolRegistry:
    reg = get_default_registry()
    reg.register(DraftOutreachEmailTool())
    reg.register(SendOutreachEmailTool(channel=spy))
    return reg


@pytest_asyncio.fixture
async def db_session():
    """Provide an isolated in-memory async SQLite session and its factory."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session, factory

    await engine.dispose()


@pytest.mark.asyncio
async def test_approve_validates_edits_dispatches_once_and_resumes_to_completion(db_session):
    """approve_tool_execution validates modified_arguments upfront, dispatches once, and resumes."""
    session, _ = db_session
    spy = SpyChannel()
    reg = _registry_with_spy(spy)

    # Pause via runner.run (using default registry or patched get_default_registry)
    turn1 = LLMResponse(
        request_id="r_pause",
        content="",
        finish_reason="tool_calls",
        prompt_tokens=60,
        completion_tokens=20,
        total_tokens=80,
        tool_calls=[
            ToolCallPayload(
                id="c_send",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "cto@retool.com",
                    "subject": "Original Subject",
                    "body": "Original Body",
                },
            )
        ],
    )
    with patch("app.agent.runner.call_llm", return_value=turn1):
        with patch("app.agent.runner.get_default_registry", return_value=reg):
            paused = await run_sales_agent(
                AgentRunRequest(
                    goal="Send outreach to Retool",
                    company_name="Retool",
                    allow_write_tools=True,
                ),
                db=session,
            )

    assert paused.status == "WAITING_FOR_APPROVAL"
    exec_id = paused.pending_approvals[0].tool_execution_id

    # 1. Invalid modified_arguments -> ValidationError BEFORE mutating Task status
    with pytest.raises(ValidationError):
        await approve_tool_execution(
            db=session,
            task_id=paused.task_id,
            tool_execution_id=exec_id,
            reviewer="ae@prospectiq.ai",
            modified_arguments={
                "recipient_email": "invalid-email",
                "subject": "Edited",
                "body": "Edited body",
            },
            registry=reg,
        )
    t_repo = TaskRepository(session)
    task = await t_repo.get_task(paused.task_id)
    assert task is not None and task.status == "WAITING_FOR_APPROVAL"
    assert len(spy.calls) == 0

    # 2. Valid modified_arguments -> dispatches once, records reviewed_arguments, resumes to COMPLETED
    turn2 = LLMResponse(
        request_id="r_done",
        content="Email dispatched cleanly to cto@retool.com.",
        finish_reason="stop",
        prompt_tokens=110,
        completion_tokens=20,
        total_tokens=130,
    )
    with patch("app.agent.runner.call_llm", return_value=turn2):
        resumed = await approve_tool_execution(
            db=session,
            task_id=paused.task_id,
            tool_execution_id=exec_id,
            reviewer="ae@prospectiq.ai",
            reason="Tightened subject",
            modified_arguments={
                "recipient_email": "cto@retool.com",
                "subject": "Edited Subject",
                "body": "Edited Body",
            },
            registry=reg,
        )

    assert resumed.status == "COMPLETED"
    assert resumed.is_completed is True
    assert len(spy.calls) == 1
    assert spy.calls[0]["subject"] == "Edited Subject"

    ex_row = await t_repo.get_tool_execution(exec_id)
    assert ex_row is not None
    assert ex_row.input_arguments["subject"] == "Original Subject"
    assert ex_row.reviewed_arguments is not None
    assert ex_row.reviewed_arguments["subject"] == "Edited Subject"

    dispatch = await t_repo.get_outreach_dispatch_by_key(ex_row.idempotency_key)
    assert dispatch is not None
    assert dispatch.status == "SENT"
    assert dispatch.subject == "Edited Subject"


@pytest.mark.asyncio
async def test_approve_commits_dispatch_before_resume_llm_timeout(db_session):
    """If resume LLM call raises LLMTimeoutError, OutreachDispatch(SENT) remains committed in DB."""
    session, factory = db_session
    spy = SpyChannel()
    reg = _registry_with_spy(spy)

    turn1 = LLMResponse(
        request_id="r_p",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="c_send",
                name="send_outreach_email",
                arguments={"recipient_email": "vp@stripe.com", "subject": "Sub", "body": "Body"},
            )
        ],
    )
    with patch("app.agent.runner.call_llm", return_value=turn1):
        with patch("app.agent.runner.get_default_registry", return_value=reg):
            paused = await run_sales_agent(
                AgentRunRequest(goal="Send outreach to Stripe", allow_write_tools=True),
                db=session,
            )

    exec_id = paused.pending_approvals[0].tool_execution_id

    with patch(
        "app.agent.runner.call_llm",
        side_effect=LLMTimeoutError("Timed out", timeout_seconds=30.0),
    ):
        with pytest.raises(LLMTimeoutError):
            await approve_tool_execution(
                db=session,
                task_id=paused.task_id,
                tool_execution_id=exec_id,
                reviewer="ae@prospectiq.ai",
                registry=reg,
            )

    # Simulate FastAPI get_db() outer rollback on exception, then inspect via fresh session
    await session.rollback()
    async with factory() as verify_sess:
        v_repo = TaskRepository(verify_sess)
        v_exec = await v_repo.get_tool_execution(exec_id)
        assert v_exec is not None
        assert v_exec.status == "COMPLETED"
        v_disp = await v_repo.get_outreach_dispatch_by_key(v_exec.idempotency_key)
        assert v_disp is not None and v_disp.status == "SENT"
        v_task = await v_repo.get_task(paused.task_id)
        assert v_task is not None and v_task.status == "FAILED"


@pytest.mark.asyncio
async def test_multi_approval_sequential_duplicate_guard_and_rejection(db_session):
    """Multi-approval steps stay WAITING_FOR_APPROVAL until all resolve; duplicate approve -> TaskConflictError."""
    session, _ = db_session
    spy = SpyChannel()
    reg = _registry_with_spy(spy)

    turn1 = LLMResponse(
        request_id="r_multi",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="c1",
                name="send_outreach_email",
                arguments={"recipient_email": "a@acme.com", "subject": "S1", "body": "B1"},
            ),
            ToolCallPayload(
                id="c2",
                name="send_outreach_email",
                arguments={"recipient_email": "b@acme.com", "subject": "S2", "body": "B2"},
            ),
        ],
    )
    with patch("app.agent.runner.call_llm", return_value=turn1):
        with patch("app.agent.runner.get_default_registry", return_value=reg):
            paused = await run_sales_agent(
                AgentRunRequest(goal="Send two emails", allow_write_tools=True),
                db=session,
            )

    assert len(paused.pending_approvals) == 2
    ex1_id = paused.pending_approvals[0].tool_execution_id
    ex2_id = paused.pending_approvals[1].tool_execution_id

    # 1. Approve first -> stays WAITING_FOR_APPROVAL for c2 (LLM not called yet)
    llm_mock = AsyncMock()
    with patch("app.agent.runner.call_llm", new=llm_mock):
        mid = await approve_tool_execution(
            db=session,
            task_id=paused.task_id,
            tool_execution_id=ex1_id,
            reviewer="ae@prospectiq.ai",
            registry=reg,
        )
    assert mid.status == "WAITING_FOR_APPROVAL"
    assert len(mid.pending_approvals) == 1
    assert mid.pending_approvals[0].tool_execution_id == ex2_id
    assert llm_mock.await_count == 0
    assert len(spy.calls) == 1

    # 2. Duplicate approve for ex1_id raises TaskConflictError without re-sending!
    with pytest.raises(TaskConflictError, match="no longer pending approval"):
        await approve_tool_execution(
            db=session,
            task_id=paused.task_id,
            tool_execution_id=ex1_id,
            reviewer="ae@prospectiq.ai",
            registry=reg,
        )
    assert len(spy.calls) == 1

    # 3. Reject second -> resumes LLM and completes
    turn2 = LLMResponse(
        request_id="r_rej_done",
        content="Sent email to a@acme.com; skipped b@acme.com per reviewer feedback.",
        finish_reason="stop",
    )
    with patch("app.agent.runner.call_llm", return_value=turn2):
        final = await reject_tool_execution(
            db=session,
            task_id=paused.task_id,
            tool_execution_id=ex2_id,
            reviewer="ae@prospectiq.ai",
            reason="Wrong contact",
            registry=reg,
        )

    assert final.status == "COMPLETED"
    assert final.is_completed is True
    assert len(spy.calls) == 1


@pytest.mark.asyncio
async def test_sweep_reconcile_resume_and_cancel_workflows(db_session):
    """Full recovery workflow: expired lease sweep -> direct reconcile -> resume, plus cancel."""
    session, _ = db_session
    spy = SpyChannel()
    reg = _registry_with_spy(spy)
    t_repo = TaskRepository(session)

    # Create a task, checkpoint step 0 with RUNNING non-idempotent send, and expire lease
    turn1 = LLMResponse(
        request_id="r_s0",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(
                id="c_send",
                name="send_outreach_email",
                arguments={"recipient_email": "ops@acme.com", "subject": "Hello", "body": "Body"},
            )
        ],
    )
    with patch("app.agent.runner.call_llm", return_value=turn1):
        with patch("app.agent.runner.get_default_registry", return_value=reg):
            paused = await run_sales_agent(
                AgentRunRequest(goal="Outreach ops", allow_write_tools=True),
                db=session,
            )

    task = await t_repo.get_task(paused.task_id)
    assert task is not None
    ex = await t_repo.get_tool_execution(paused.pending_approvals[0].tool_execution_id)
    assert ex is not None

    # Simulate worker approved & started RUNNING send, then died past lease TTL
    ex.approval_status = "APPROVED"
    ex.status = "RUNNING"
    task.status = "RUNNING"
    task.locked_by = "dead-pod"
    task.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    await session.commit()

    sweep = await sweep_expired_workflow_leases(db=session)
    assert sweep["interrupted_task_ids"] == [task.id]
    assert sweep["unknown_tools_flagged"] == 1

    # Direct reconcile from INTERRUPTED -> CONFIRMED_SUCCEEDED -> eligible_for_resume
    rec = await reconcile_unknown_tool(
        db=session,
        task_id=task.id,
        tool_execution_id=ex.id,
        outcome="CONFIRMED_SUCCEEDED",
        reviewer="ops@prospectiq.ai",
        note="Confirmed delivered in provider logs",
        external_id="ext_999",
    )
    assert rec["tool_status"] == "COMPLETED"
    assert rec["task_status"] == "INTERRUPTED"
    assert rec["eligible_for_resume"] is True

    # Resume -> LLM sees reconciled success and finishes
    turn2 = LLMResponse(
        request_id="r_resumed",
        content="Verified external delivery ext_999.",
        finish_reason="stop",
    )
    with patch("app.agent.runner.call_llm", return_value=turn2):
        resumed = await resume_interrupted_task(db=session, task_id=task.id, registry=reg)

    assert resumed.status == "COMPLETED"
    assert resumed.is_completed is True

    # Cancel test on a paused task
    with patch("app.agent.runner.call_llm", return_value=turn1):
        with patch("app.agent.runner.get_default_registry", return_value=reg):
            paused2 = await run_sales_agent(
                AgentRunRequest(goal="Second outreach", allow_write_tools=True),
                db=session,
            )
    cancelled = await cancel_workflow_task(
        db=session, task_id=paused2.task_id, reason="Lead disqualified offline"
    )
    assert cancelled.status == "CANCELLED"
    assert json.loads(json.dumps(cancelled.error_message)) == "Lead disqualified offline"
