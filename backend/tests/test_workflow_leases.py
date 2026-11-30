import asyncio
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import (
    Base,
    SessionRepository,
    TaskConflictError,
    TaskRepository,
    create_db_engine,
)


@pytest_asyncio.fixture
async def db_session():
    """Provide an isolated in-memory async SQLite session and its factory for concurrency tests."""
    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session, factory

    await engine.dispose()


@pytest.mark.asyncio
async def test_split_atomic_claim_predicates_and_concurrent_race(db_session):
    """Atomic claims enforce exact state predicates and allow exactly one concurrent winner."""
    session, factory = db_session
    s_repo = SessionRepository(session)
    t_repo = TaskRepository(session)

    sess = await s_repo.create_session(title="Claim Test")
    task = await t_repo.create_task(
        session_id=sess.id,
        goal="Send outreach",
        allow_write_tools=True,
        allowed_tools=["draft_outreach_email", "send_outreach_email"],
        model="gemini-3.1-flash-lite",
        initial_messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}],
    )
    assert task.allow_write_tools is True
    assert task.allowed_tools == ["draft_outreach_email", "send_outreach_email"]
    assert task.initial_messages is not None

    # Cannot claim PENDING task for approval or resume
    with pytest.raises(TaskConflictError):
        await t_repo.claim_task_for_approval(task.id, locked_by="w1")
    with pytest.raises(TaskConflictError):
        await t_repo.claim_task_for_resume(task.id, locked_by="w1")
    assert await t_repo.claim_task_for_approval("task_missing", locked_by="w1") is None

    # RUNNING task with NULL lease_expires_at cannot be claimed for resume
    task.status = "RUNNING"
    task.lease_expires_at = None
    await session.commit()
    with pytest.raises(TaskConflictError):
        await t_repo.claim_task_for_resume(task.id, locked_by="w2")

    # Active RUNNING task (future lease) cannot be claimed for resume
    await t_repo.mark_running(task.id, locked_by="w1", lease_seconds=120)
    await session.commit()
    with pytest.raises(TaskConflictError):
        await t_repo.claim_task_for_resume(task.id, locked_by="w2")

    # Concurrent approval race: pause task first, then race two separate sessions
    await t_repo.mark_waiting_for_approval(
        task.id, steps_taken=2, total_tokens=320, latency_ms=150.5
    )
    await session.commit()
    await session.refresh(task)
    assert task.status == "WAITING_FOR_APPROVAL"
    assert task.steps_taken == 2
    assert task.total_tokens == 320

    async def try_claim(worker_name: str):
        async with factory() as s:
            repo = TaskRepository(s)
            try:
                claimed = await repo.claim_task_for_approval(task.id, locked_by=worker_name)
                return ("WIN", claimed.locked_by if claimed else None)
            except TaskConflictError:
                return ("CONFLICT", worker_name)

    r1, r2 = await asyncio.gather(try_claim("worker-a"), try_claim("worker-b"))
    outcomes = sorted([r1[0], r2[0]])
    assert outcomes == ["CONFLICT", "WIN"]


@pytest.mark.asyncio
async def test_refresh_heartbeat_and_expire_stale_leases(db_session):
    """expire_stale_leases interrupts expired tasks, promotes non-idempotent RUNNING -> UNKNOWN, and protects active siblings."""
    session, _ = db_session
    s_repo = SessionRepository(session)
    t_repo = TaskRepository(session)

    sess = await s_repo.create_session(title="Lease Sweep Test")
    t_expired = await t_repo.create_task(session_id=sess.id, goal="Expired worker task")
    t_active = await t_repo.create_task(session_id=sess.id, goal="Healthy sibling task")

    await t_repo.mark_running(t_expired.id, locked_by="dead-worker", lease_seconds=30)
    await t_repo.mark_running(t_active.id, locked_by="healthy-worker", lease_seconds=300)

    # Active worker owns heartbeat; wrong worker cannot steal heartbeat
    assert await t_repo.refresh_heartbeat(t_active.id, locked_by="wrong-worker") is None
    refreshed = await t_repo.refresh_heartbeat(
        t_active.id, locked_by="healthy-worker", lease_seconds=300
    )
    assert refreshed is not None and refreshed.locked_by == "healthy-worker"

    # Simulate dead-worker lease expired 2 minutes ago with 1 non-idempotent + 1 idempotent RUNNING tool
    t_expired.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=2)
    step = await t_repo.record_step(t_expired.id, 0, {"role": "assistant", "tool_calls": []})
    ex_non_idem = await t_repo.start_tool_execution(
        task_id=t_expired.id,
        step_id=step.id,
        tool_name="send_outreach_email",
        tool_call_id="c_write",
        input_arguments={"recipient_email": "a@b.com"},
        is_idempotent=False,
        permission_level="write_action",
    )
    ex_idem = await t_repo.start_tool_execution(
        task_id=t_expired.id,
        step_id=step.id,
        tool_name="search_company",
        tool_call_id="c_read",
        input_arguments={"query": "Acme"},
        is_idempotent=True,
        permission_level="read_only",
    )
    await session.commit()

    sweep = await t_repo.expire_stale_leases()
    await session.commit()

    assert sweep["interrupted_task_ids"] == [t_expired.id]
    assert sweep["unknown_tools_flagged"] == 1

    await session.refresh(t_expired)
    await session.refresh(t_active)
    await session.refresh(ex_non_idem)
    await session.refresh(ex_idem)

    assert t_expired.status == "INTERRUPTED"
    assert t_expired.lease_expires_at is None
    assert t_active.status == "RUNNING"  # Untouched sibling worker!
    assert ex_non_idem.status == "UNKNOWN"
    assert ex_idem.status == "FAILED"

    # Reconcile claim works directly on INTERRUPTED; resume claim works too
    claimed_rec = await t_repo.claim_task_for_reconcile(t_expired.id, locked_by="ops-1")
    assert claimed_rec is not None and claimed_rec.status == "RUNNING"


@pytest.mark.asyncio
async def test_append_step_tool_message_persists_json_and_deduplicates(db_session):
    """append_step_tool_message reassigns JSON list cleanly and deduplicates by tool_call_id."""
    session, factory = db_session
    s_repo = SessionRepository(session)
    t_repo = TaskRepository(session)

    sess = await s_repo.create_session(title="JSON Persist Test")
    task = await t_repo.create_task(sess.id, "Run")
    step = await t_repo.record_step(task.id, 0, {"role": "assistant", "tool_calls": []})
    await session.commit()

    await t_repo.append_step_tool_message(
        step.id, {"role": "tool", "tool_call_id": "c1", "name": "fetch_webpage", "content": "ok"}
    )
    await t_repo.append_step_tool_message(
        step.id, {"role": "tool", "tool_call_id": "c1", "name": "fetch_webpage", "content": "v2"}
    )
    await t_repo.append_step_tool_message(
        step.id,
        {"role": "tool", "tool_call_id": "c2", "name": "send_outreach_email", "content": "sent"},
    )
    await session.commit()

    # Verify via an independent AsyncSession that SQLAlchemy persisted the JSON mutation
    async with factory() as verify_sess:
        verify_repo = TaskRepository(verify_sess)
        steps = await verify_repo.get_steps(task.id)
        assert len(steps) == 1
        assert len(steps[0].tool_messages) == 2
        assert steps[0].tool_messages[0]["content"] == "v2"
        assert steps[0].tool_messages[1]["tool_call_id"] == "c2"


@pytest.mark.asyncio
async def test_outreach_dispatch_idempotency_and_state_transitions(db_session):
    """OutreachDispatch prevents duplicate sends across SENDING, SENT, and FAILED -> SENDING retries."""
    session, _ = db_session
    s_repo = SessionRepository(session)
    t_repo = TaskRepository(session)

    sess = await s_repo.create_session(title="Outbox Test")
    task = await t_repo.create_task(sess.id, "Send email", allow_write_tools=True)
    step = await t_repo.record_step(task.id, 0, {"role": "assistant"})
    exec_row = await t_repo.create_pending_tool_execution(
        task_id=task.id,
        step_id=step.id,
        tool_name="send_outreach_email",
        tool_call_id="c_send",
        input_arguments={"recipient_email": "cto@retool.com", "subject": "Draft", "body": "Hi"},
    )
    await session.commit()

    # 1. Acquire initial send lock -> SENDING
    disp1, state1 = await t_repo.acquire_outreach_dispatch(
        task_id=task.id,
        tool_execution_id=exec_row.id,
        idempotency_key=exec_row.idempotency_key,
        recipient_email="cto@retool.com",
        subject="Edited Subject",
        body="Hi",
    )
    assert state1 == "ACQUIRED"
    assert disp1.status == "SENDING"

    # 2. Second attempt while SENDING -> IN_FLIGHT_UNKNOWN (never re-send!)
    _, state_inflight = await t_repo.acquire_outreach_dispatch(
        task_id=task.id,
        tool_execution_id=exec_row.id,
        idempotency_key=exec_row.idempotency_key,
        recipient_email="cto@retool.com",
        subject="Edited Subject",
        body="Hi",
    )
    assert state_inflight == "IN_FLIGHT_UNKNOWN"

    # 3. Mark FAILED -> retry transitions FAILED -> SENDING cleanly without IntegrityError
    await t_repo.fail_outreach_dispatch(disp1.id, "Pre-send validation error")
    await session.flush()
    disp_retry, state_retry = await t_repo.acquire_outreach_dispatch(
        task_id=task.id,
        tool_execution_id=exec_row.id,
        idempotency_key=exec_row.idempotency_key,
        recipient_email="cto@retool.com",
        subject="Retried Subject",
        body="Hi",
    )
    assert state_retry == "ACQUIRED"
    assert disp_retry.id == disp1.id
    assert disp_retry.subject == "Retried Subject"

    # 4. Complete dispatch -> ALREADY_SENT blocks all subsequent sends
    await t_repo.complete_outreach_dispatch(disp1.id, provider_message_id="msg_final_1")
    await session.commit()

    disp_dup, state_dup = await t_repo.acquire_outreach_dispatch(
        task_id=task.id,
        tool_execution_id=exec_row.id,
        idempotency_key=exec_row.idempotency_key,
        recipient_email="cto@retool.com",
        subject="Retried Subject",
        body="Hi",
    )
    assert state_dup == "ALREADY_SENT"
    assert disp_dup.provider_message_id == "msg_final_1"


@pytest.mark.asyncio
async def test_pending_approvals_inbox_reconcile_and_cancel(db_session):
    """Repository supports approval inbox filtering, decision recording, reconcile, and cancel."""
    session, _ = db_session
    s_repo = SessionRepository(session)
    t_repo = TaskRepository(session)

    sess_active = await s_repo.create_session(title="Active Prospect", company_name="Stripe")
    sess_deleted = await s_repo.create_session(title="Deleted Prospect")

    t1 = await t_repo.create_task(sess_active.id, "Outreach 1", allow_write_tools=True)
    t2 = await t_repo.create_task(sess_deleted.id, "Outreach 2", allow_write_tools=True)

    await t_repo.mark_waiting_for_approval(t1.id, 1, 100, 50.0)
    await t_repo.mark_waiting_for_approval(t2.id, 1, 100, 50.0)

    ex1 = await t_repo.create_pending_tool_execution(
        t1.id, None, "send_outreach_email", "c1", {"recipient_email": "a@stripe.com"}
    )
    await t_repo.create_pending_tool_execution(
        t2.id, None, "send_outreach_email", "c2", {"recipient_email": "b@del.com"}
    )
    await s_repo.soft_delete_session(sess_deleted.id)
    await session.commit()

    # Soft-deleted session excluded from pending approvals inbox
    inbox = await t_repo.list_all_pending_approvals()
    assert len(inbox) == 1
    assert inbox[0][0].id == ex1.id
    assert inbox[0][2].id == sess_active.id

    # Approval decision & reconcile validation
    await t_repo.record_approval_decision(
        ex1.id,
        decision="APPROVED",
        reviewer="ae@prospectiq.ai",
        reviewed_arguments={"recipient_email": "a@stripe.com", "subject": "Edited"},
    )
    assert ex1.approval_status == "APPROVED"
    assert ex1.reviewed_arguments == {"recipient_email": "a@stripe.com", "subject": "Edited"}

    # Reconcile UNKNOWN tool
    ex_unk = await t_repo.start_tool_execution(
        t1.id,
        None,
        "send_outreach_email",
        "c_unk",
        {"recipient_email": "c@stripe.com"},
        is_idempotent=False,
    )
    await t_repo.fail_tool_execution(ex_unk.id, "Lost connection", status="UNKNOWN")
    await t_repo.reconcile_tool_execution(
        ex_unk.id,
        outcome="CONFIRMED_NOT_EXECUTED",
        reviewer="ops@prospectiq.ai",
        note="Verified no send in provider dashboard",
    )
    assert ex_unk.status == "FAILED"
    assert ex_unk.error_message == "Verified no send in provider dashboard"

    # Cancel WAITING_FOR_APPROVAL task
    cancelled = await t_repo.cancel_task(t1.id, reason="Prospect requested no contact")
    assert cancelled is not None
    assert cancelled.status == "CANCELLED"
    with pytest.raises(TaskConflictError):
        await t_repo.cancel_task(t1.id)
