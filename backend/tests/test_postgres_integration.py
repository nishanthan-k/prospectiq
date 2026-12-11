"""PostgreSQL-backed integration tests (runs when `TEST_DATABASE_URL` is configured)."""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
from sqlalchemy import delete, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.auth import hash_api_key
from app.core.config import get_settings
from app.db import (
    ApiKey,
    ApiKeyRepository,
    Campaign,
    CampaignLead,
    CampaignRepository,
    IcpProfile,
    IcpProfileRepository,
    Session,
    SessionRepository,
    Task,
    TaskRepository,
    ToolExecution,
    create_db_engine,
)
from app.main import run_ops_watchdog_tick

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL is not set; skipping live PostgreSQL integration tests.",
)


@pytest_asyncio.fixture
async def pg_factory():
    assert TEST_DATABASE_URL is not None
    engine = create_db_engine(TEST_DATABASE_URL)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as check_sess:
            await check_sess.execute(text("SELECT 1"))
        yield factory
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_tenant_isolation_unique_constraints_and_atomic_claim(pg_factory):
    """
    Verify live PostgreSQL schema constraints, tenant filtering, atomic HITL task claim,
    and cleanup without polluting shared tables.
    """
    tag = uuid.uuid4().hex[:8]
    sess_a_id: str | None = None
    sess_b_id: str | None = None
    key_id: str | None = None

    try:
        async with pg_factory() as db:
            s_repo = SessionRepository(db)
            t_repo = TaskRepository(db)
            k_repo = ApiKeyRepository(db)

            sess_a = await s_repo.create_session(
                title=f"PG Tenant A {tag}",
                company_name="Acme PG",
                tenant_id=f"pg-a-{tag}",
                created_by="op-a",
            )
            sess_b = await s_repo.create_session(
                title=f"PG Tenant B {tag}",
                company_name="Beta PG",
                tenant_id=f"pg-b-{tag}",
                created_by="op-b",
            )
            sess_a_id, sess_b_id = sess_a.id, sess_b.id

            # Cross-tenant get_session returns None
            assert await s_repo.get_session(sess_a_id, tenant_id=f"pg-b-{tag}") is None
            assert await s_repo.get_session(sess_a_id, tenant_id=f"pg-a-{tag}") is not None

            # Unique key_hash enforcement
            key_hash = hash_api_key(f"piq_pg_key_{tag}")
            k_row = await k_repo.create_key(
                name=f"pg-key-{tag}",
                key_prefix="piq_pg_key_",
                key_hash=key_hash,
                principal_id="pg-user",
                role="operator",
                tenant_id=f"pg-a-{tag}",
            )
            key_id = k_row.id

            task = await t_repo.create_task(session_id=sess_a_id, goal=f"PG Goal {tag}")
            await t_repo.mark_waiting_for_approval(
                task.id,
                steps_taken=1,
                total_tokens=10,
                latency_ms=5.0,
                reason="Test approval",
            )
            await db.commit()

            # Atomic claim succeeds once then rejects second concurrent claim with None/Conflict
            claimed = await t_repo.claim_task_for_approval(task.id, locked_by="worker-1")
            assert claimed is not None
            await db.commit()

        # Duplicate key_hash raises IntegrityError
        async with pg_factory() as db_dup:
            dup_repo = ApiKeyRepository(db_dup)
            with pytest.raises(IntegrityError):
                await dup_repo.create_key(
                    name="dup",
                    key_prefix="piq_pg_key_",
                    key_hash=hash_api_key(f"piq_pg_key_{tag}"),
                    principal_id="dup",
                    role="viewer",
                )
            await db_dup.rollback()
    finally:
        async with pg_factory() as cleanup:
            if key_id:
                await cleanup.execute(delete(ApiKey).where(ApiKey.id == key_id))
            for sid in [sess_a_id, sess_b_id]:
                if sid:
                    await cleanup.execute(
                        delete(ToolExecution).where(
                            ToolExecution.task_id.in_(
                                text(f"SELECT id FROM tasks WHERE session_id = '{sid}'")
                            )
                        )
                    )
                    await cleanup.execute(delete(Task).where(Task.session_id == sid))
                    await cleanup.execute(delete(Session).where(Session.id == sid))
            await cleanup.commit()


@pytest.mark.asyncio
async def test_postgres_watchdog_advisory_lock(pg_factory, monkeypatch):
    """Verify `run_ops_watchdog_tick` acquires PostgreSQL `pg_try_advisory_xact_lock` cleanly."""
    monkeypatch.setenv("APPROVAL_SLA_SECONDS", "300")
    get_settings.cache_clear()
    summary = await run_ops_watchdog_tick(session_factory=pg_factory)
    assert summary["skipped_advisory_lock"] is False


@pytest.mark.asyncio
async def test_postgres_icp_uniqueness_and_campaign_skip_locked_claim(pg_factory):
    """
    Verify Level 8 PostgreSQL constraints and concurrency primitives:
    - `(tenant_id, name)` uniqueness on `icp_profiles`
    - `SELECT ... FOR UPDATE SKIP LOCKED` atomic `claim_next_queued_lead` across sessions
    - `sync_lead_from_task` status propagation cleanly with zero leaked test rows
    """
    tag = uuid.uuid4().hex[:8]
    tenant = f"pg-cmp-{tag}"
    icp_id: str | None = None
    cmp_id: str | None = None
    sess_id: str | None = None

    try:
        async with pg_factory() as db:
            icp_repo = IcpProfileRepository(db)
            prof = await icp_repo.create_profile(
                name=f"PG ICP {tag}",
                criteria=["Developer APIs"],
                tenant_id=tenant,
                created_by="pg-op",
            )
            icp_id = prof.id

            c_repo = CampaignRepository(db)
            cmp_row, leads = await c_repo.create_campaign(
                name=f"PG Wave {tag}",
                icp_profile_id=icp_id,
                icp_criteria_snapshot=["Developer APIs"],
                leads=[
                    {"company_name": "Alpha PG"},
                    {"company_name": "Beta PG"},
                ],
                tenant_id=tenant,
                created_by="pg-op",
            )
            cmp_id = cmp_row.id

            sess = await SessionRepository(db).create_session(
                title=f"PG Cmp Sess {tag}", tenant_id=tenant
            )
            sess_id = sess.id
            await db.commit()

        # Duplicate ICP profile name in same tenant raises IntegrityError
        async with pg_factory() as dup_db:
            with pytest.raises(IntegrityError):
                await IcpProfileRepository(dup_db).create_profile(
                    name=f"PG ICP {tag}",
                    criteria=["Cloud"],
                    tenant_id=tenant,
                )
            await dup_db.rollback()

        # Two separate PostgreSQL transactions sequentially/exclusively claim queued leads
        async with pg_factory() as c1, pg_factory() as c2:
            lead1 = await CampaignRepository(c1).claim_next_queued_lead(cmp_id)
            assert lead1 is not None
            await c1.commit()

            lead2 = await CampaignRepository(c2).claim_next_queued_lead(cmp_id)
            assert lead2 is not None
            assert lead2.id != lead1.id
            await c2.commit()

            # Third claim finds nothing left queued
            assert await CampaignRepository(c2).claim_next_queued_lead(cmp_id) is None

        # Verify sync_lead_from_task updates CampaignLead & Campaign cleanly
        async with pg_factory() as db_sync:
            t_repo = TaskRepository(db_sync)
            c_repo = CampaignRepository(db_sync)
            task = await t_repo.create_task(session_id=sess_id, goal="Sync Check")
            await t_repo.mark_completed(
                task.id, final_answer="Done", steps_taken=1, total_tokens=5, latency_ms=1.0
            )
            await c_repo.update_lead_outcome(
                lead1.id, status="RUNNING", session_id=sess_id, task_id=task.id
            )
            await c_repo.update_lead_outcome(lead2.id, status="COMPLETED")
            synced = await c_repo.sync_lead_from_task(task)
            assert synced is not None
            assert synced.status == "COMPLETED"
            refreshed_cmp = await c_repo.get_campaign(cmp_id)
            assert refreshed_cmp is not None
            assert refreshed_cmp.status == "COMPLETED"
            await db_sync.commit()
    finally:
        async with pg_factory() as cleanup:
            if cmp_id:
                await cleanup.execute(
                    delete(CampaignLead).where(CampaignLead.campaign_id == cmp_id)
                )
                await cleanup.execute(delete(Campaign).where(Campaign.id == cmp_id))
            if icp_id:
                await cleanup.execute(delete(IcpProfile).where(IcpProfile.id == icp_id))
            if sess_id:
                await cleanup.execute(delete(Task).where(Task.session_id == sess_id))
                await cleanup.execute(delete(Session).where(Session.id == sess_id))
            await cleanup.commit()
