import json
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.runner import AgentRunner, _resolve_heartbeat_factory
from app.db import Base, SessionRepository, TaskRepository, create_db_engine
from app.llm import LLMResponse, ToolCallPayload
from app.research.models import ExtractedPage


@pytest_asyncio.fixture
async def db_session():
    """Isolated in-memory async SQLite session for runner workflow tests."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session

    await engine.dispose()


@pytest.mark.asyncio
async def test_allow_write_tools_requires_db_and_sqlite_skips_bg_heartbeat(
    db_session: AsyncSession,
):
    """allow_write_tools=True raises ValueError when db=None; SQLite skips concurrent bg heartbeat."""
    runner = AgentRunner()
    with pytest.raises(ValueError, match="requires a database session"):
        await runner.run(goal="Send email", db=None, allow_write_tools=True)

    # SQLite bind skips concurrent background heartbeat factory to avoid StaticPool locks
    assert _resolve_heartbeat_factory(db_session, None) is None

    pg_engine = create_db_engine("postgresql+asyncpg://user:pass@localhost:5432/prospectiq")
    try:
        pg_session = AsyncSession(bind=pg_engine)
        resolved = _resolve_heartbeat_factory(pg_session, None)
        assert resolved is not None
        await pg_session.close()
    finally:
        await pg_engine.dispose()


@pytest.mark.asyncio
async def test_runner_mixed_parallel_read_and_approval_pause_and_resume(db_session: AsyncSession):
    """Mixed parallel read+write executes read, parks approval write, preserves state, and resumes."""
    runner = AgentRunner(max_steps=4)

    # Turn 0: invalid email args on send_outreach_email -> self-corrected back to LLM (not parked!)
    turn0 = LLMResponse(
        request_id="r0",
        content="",
        finish_reason="tool_calls",
        prompt_tokens=40,
        completion_tokens=15,
        total_tokens=55,
        tool_calls=[
            ToolCallPayload(
                id="c_bad",
                name="send_outreach_email",
                arguments={"recipient_email": "not-an-email", "subject": "Hi", "body": "Body"},
            )
        ],
    )
    # Turn 1: mixed parallel batch (fetch_webpage + valid send_outreach_email)
    turn1 = LLMResponse(
        request_id="r1",
        content="",
        finish_reason="tool_calls",
        prompt_tokens=80,
        completion_tokens=30,
        total_tokens=110,
        tool_calls=[
            ToolCallPayload(
                id="c_fetch",
                name="fetch_webpage",
                arguments={"url": "https://retool.com"},
            ),
            ToolCallPayload(
                id="c_send",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "cto@retool.com",
                    "subject": "Retool workflow automation",
                    "body": "Saw your internal tooling platform.",
                },
            ),
        ],
    )
    mock_page = ExtractedPage(
        url="https://retool.com",
        title="Retool",
        content="Build internal applications fast.",
        chunks=["Build internal applications fast."],
        internal_links=[],
    )

    with patch("app.agent.runner.call_llm", side_effect=[turn0, turn1]):
        with patch(
            "app.agent.tools.definitions.extract_page", new=AsyncMock(return_value=mock_page)
        ):
            paused = await runner.run(
                goal="Research Retool and send outreach",
                company_name="Retool",
                domain="retool.com",
                allowed_tools=["fetch_webpage", "send_outreach_email"],
                db=db_session,
                allow_write_tools=True,
            )

    assert paused.status == "WAITING_FOR_APPROVAL"
    assert paused.is_completed is False
    assert paused.steps_taken == 2
    assert paused.total_tokens == 165
    assert len(paused.pending_approvals) == 1
    assert paused.pending_approvals[0].tool_name == "send_outreach_email"
    assert paused.pending_approvals[0].tool_call_id == "c_send"

    t_repo = TaskRepository(db_session)
    task = await t_repo.get_task(paused.task_id)
    assert task is not None
    assert task.status == "WAITING_FOR_APPROVAL"
    assert task.lease_expires_at is None
    assert task.allow_write_tools is True
    assert task.allowed_tools == ["fetch_webpage", "send_outreach_email"]
    assert task.initial_messages is not None and len(task.initial_messages) == 2

    # Simulate human approving c_send and appending its tool response to step 1
    steps = await t_repo.get_steps(task.id)
    assert len(steps) == 2
    assert len(steps[1].tool_messages) == 1  # Only c_fetch ran!
    assert steps[1].tool_messages[0]["tool_call_id"] == "c_fetch"

    pending_id = paused.pending_approvals[0].tool_execution_id
    await t_repo.record_approval_decision(pending_id, "APPROVED", reviewer="ae@prospectiq.ai")
    await t_repo.complete_tool_execution(
        pending_id,
        output_payload={"status": "sent", "provider_message_id": "msg_123"},
        latency_ms=12.0,
    )
    await t_repo.append_step_tool_message(
        steps[1].id,
        {
            "role": "tool",
            "tool_call_id": "c_send",
            "name": "send_outreach_email",
            "content": json.dumps({"status": "sent", "provider_message_id": "msg_123"}),
        },
    )
    await t_repo.mark_interrupted(task.id, "Ready to resume")
    await db_session.commit()

    # Resume with a fresh AgentRunner instance (simulating post-restart process)
    fresh_runner = AgentRunner()
    turn2 = LLMResponse(
        request_id="r2",
        content="Researched Retool and dispatched approved outreach (msg_123).",
        finish_reason="stop",
        prompt_tokens=150,
        completion_tokens=25,
        total_tokens=175,
    )
    llm_mock = AsyncMock(return_value=turn2)
    with patch("app.agent.runner.call_llm", new=llm_mock):
        resumed = await fresh_runner.resume(task_id=task.id, db=db_session)

    assert resumed.status == "COMPLETED"
    assert resumed.is_completed is True
    assert resumed.steps_taken == 3
    assert resumed.total_tokens == 340  # 165 + 175 cumulative
    assert "msg_123" in resumed.final_answer

    # Rehydrated LLM request received all prior turns + read tool memory persisted on completion
    sent_req = llm_mock.call_args.args[0]
    tool_ids_sent = [m.get("tool_call_id") for m in sent_req.messages if m.get("role") == "tool"]
    assert tool_ids_sent == ["c_bad", "c_fetch", "c_send"]

    s_repo = SessionRepository(db_session)
    memories = await s_repo.get_memories(paused.session_id)
    assert any(m.source_url == "https://retool.com" for m in memories)


@pytest.mark.asyncio
async def test_resume_preflight_unknown_halt_reconciled_failed_and_unstarted_tools(
    db_session: AsyncSession,
):
    """resume() halts on UNKNOWN non-idempotent tool, emits error on reconciled FAILED, and runs unstarted tools."""
    s_repo = SessionRepository(db_session)
    t_repo = TaskRepository(db_session)

    sess = await s_repo.create_session(title="Crash Recovery Test")
    task = await t_repo.create_task(
        session_id=sess.id,
        goal="Recover from crash",
        max_steps=4,
        allow_write_tools=True,
        initial_messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
    )
    step = await t_repo.record_step(
        task_id=task.id,
        step_index=0,
        assistant_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c_unk",
                    "type": "function",
                    "function": {
                        "name": "send_outreach_email",
                        "arguments": json.dumps(
                            {
                                "recipient_email": "lead@acme.com",
                                "subject": "Hi",
                                "body": "Body",
                            }
                        ),
                    },
                },
                {
                    "id": "c_unstarted",
                    "type": "function",
                    "function": {
                        "name": "draft_outreach_email",
                        "arguments": json.dumps(
                            {
                                "recipient_email": "lead@acme.com",
                                "company_name": "Acme",
                                "subject": "Follow-up",
                                "body": "Draft body",
                            }
                        ),
                    },
                },
            ],
        },
        prompt_tokens=50,
        completion_tokens=20,
    )
    ex_unk = await t_repo.start_tool_execution(
        task_id=task.id,
        step_id=step.id,
        tool_name="send_outreach_email",
        tool_call_id="c_unk",
        input_arguments={"recipient_email": "lead@acme.com", "subject": "Hi", "body": "Body"},
        is_idempotent=False,
        permission_level="write_action",
    )
    await t_repo.fail_tool_execution(ex_unk.id, "Worker SIGKILL", status="UNKNOWN")
    await t_repo.mark_interrupted(task.id, "Lease expired")
    await db_session.commit()

    runner = AgentRunner()

    # 1. Resume halts WITHOUT calling LLM because c_unk is UNKNOWN non-idempotent
    llm_mock = AsyncMock()
    with patch("app.agent.runner.call_llm", new=llm_mock):
        halted = await runner.resume(task_id=task.id, db=db_session)

    assert halted.status == "WAITING_FOR_APPROVAL"
    assert halted.is_completed is False
    assert llm_mock.await_count == 0

    # 2. Operator reconciles c_unk as CONFIRMED_NOT_EXECUTED -> transitions to INTERRUPTED
    await t_repo.reconcile_tool_execution(
        ex_unk.id,
        outcome="CONFIRMED_NOT_EXECUTED",
        reviewer="ops@prospectiq.ai",
        note="Verified not sent",
    )
    await t_repo.mark_interrupted(task.id, "Reconciled")
    await db_session.commit()

    # 3. Resume emits error tool_message for c_unk, executes unstarted c_unstarted, and calls LLM for step 1
    llm_step1 = AsyncMock(
        return_value=LLMResponse(
            request_id="r_done",
            content="Acknowledged send failure and prepared follow-up draft.",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )
    )
    with patch("app.agent.runner.call_llm", new=llm_step1):
        completed = await runner.resume(task_id=task.id, db=db_session)

    assert completed.status == "COMPLETED"
    assert completed.is_completed is True
    sent_messages = llm_step1.call_args.args[0].messages
    tool_msgs = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in sent_messages
        if m.get("role") == "tool"
    }
    assert tool_msgs["c_unk"]["status"] == "not_executed"
    assert tool_msgs["c_unstarted"]["status"] == "drafted"
