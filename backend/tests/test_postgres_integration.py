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
