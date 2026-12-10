"""Lifespan-managed async background execution supervisor and DB-tailed SSE stream."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.models import AgentRunRequest
from app.agent.service import run_sales_agent
from app.core.config import get_settings
from app.core.logger import log
from app.db import SessionRepository, TaskRepository, get_db, get_session_factory

_TERMINAL_OR_PAUSED_STATUSES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "WAITING_FOR_APPROVAL",
    "INTERRUPTED",
}


class BackgroundTaskSupervisor:
    """Tracks in-process background runs cleanly so shutdown never leaks orphan tasks."""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()
        self._wake_events: dict[str, asyncio.Event] = {}

    def notify_task(self, task_id: str) -> None:
        ev = self._wake_events.get(task_id)
        if ev is not None:
            ev.set()

    def register_listener(self, task_id: str) -> asyncio.Event:
        ev = self._wake_events.get(task_id)
        if ev is None:
            ev = asyncio.Event()
            self._wake_events[task_id] = ev
        return ev

    def unregister_listener(self, task_id: str) -> None:
        self._wake_events.pop(task_id, None)

    def spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def shutdown(self) -> None:
        pending = list(self._tasks)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._wake_events.clear()


_supervisor = BackgroundTaskSupervisor()


def get_background_supervisor() -> BackgroundTaskSupervisor:
    """Return the singleton background execution supervisor."""
    return _supervisor


@asynccontextmanager
async def open_short_lived_session(
    fastapi_app: Optional[FastAPI] = None,
) -> AsyncIterator[AsyncSession]:
    """
    Open a short-lived AsyncSession honoring FastAPI `get_db` overrides in tests
    without holding pooled connections open across long-lived SSE loops.
    """
    override: Optional[Callable[[], Any]] = None
    if fastapi_app is not None:
        override = fastapi_app.dependency_overrides.get(get_db)

    if override is not None:
        gen = override()
        try:
            sess = await anext(gen)
            yield sess
        except BaseException as exc:
            try:
                await gen.athrow(exc)
            except StopAsyncIteration:
                pass
            raise
        else:
            try:
                await anext(gen)
            except StopAsyncIteration:
                pass
        finally:
            await gen.aclose()
        return

    factory = get_session_factory()
    async with factory() as sess:
        yield sess


async def enqueue_agent_run(
    *,
    request: AgentRunRequest,
    db: AsyncSession,
    fastapi_app: Optional[FastAPI],
    tenant_id: Optional[str],
    create_tenant_id: str,
    created_by: Optional[str],
    user_id: Optional[str],
    icp_criteria: Optional[list[str]] = None,
    value_proposition: Optional[str] = None,
    outreach_tone: Optional[str] = None,
) -> dict[str, str]:
    """
    Create Session (if needed) + QUEUED Task upfront, commit on request DB, and spawn
    background execution under an isolated session factory.
    """
    s_repo = SessionRepository(db)
    t_repo = TaskRepository(db)

    effective_goal = request.goal or (
        f"Investigate {request.company_name} and qualify fit for platform outreach"
        if request.company_name
        else "Sales intelligence investigation"
    )

    if request.session_id is not None:
        sess = await s_repo.get_session(request.session_id, tenant_id=tenant_id)
        if sess is None:
            raise ValueError(f"Session '{request.session_id}' not found")
        session_id = sess.id
    else:
        title = f"Research {request.company_name}" if request.company_name else effective_goal[:80]
        sess = await s_repo.create_session(
            title=title,
            company_name=request.company_name,
            domain=request.domain,
            context={"notes": request.context} if request.context else {},
            tenant_id=create_tenant_id,
            created_by=created_by,
        )
        session_id = sess.id

    queued_task = await t_repo.create_task(
        session_id=session_id,
        goal=effective_goal,
        max_steps=request.max_steps,
        allow_write_tools=request.allow_write_tools,
        allowed_tools=request.allowed_tools,
        status="QUEUED",
    )
    task_id = queued_task.id
    await db.commit()

    scoped_req = request.model_copy(update={"session_id": session_id, "goal": effective_goal})

    async def _run_in_background() -> None:
        try:
            async with open_short_lived_session(fastapi_app) as bg_db:
                check = await TaskRepository(bg_db).get_task(task_id)
                if check is None or check.status == "CANCELLED":
                    return
                await run_sales_agent(
                    scoped_req,
                    db=bg_db,
                    tenant_id=tenant_id,
                    create_tenant_id=create_tenant_id,
                    created_by=created_by,
                    user_id=user_id,
                    task_id=task_id,
                    icp_criteria=icp_criteria,
                    value_proposition=value_proposition,
                    outreach_tone=outreach_tone,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception(f"Background task '{task_id}' failed: {exc}")
            try:
                async with open_short_lived_session(fastapi_app) as err_db:
                    repo = TaskRepository(err_db)
                    row = await repo.get_task(task_id)
                    if row is not None and row.status not in _TERMINAL_OR_PAUSED_STATUSES:
                        await repo.mark_failed(
                            task_id=task_id,
                            error_message=str(exc),
                            steps_taken=row.steps_taken,
                            total_tokens=row.total_tokens,
                            latency_ms=row.latency_ms,
                        )
                        await err_db.commit()
            except Exception:
                pass
        finally:
            _supervisor.notify_task(task_id)

    _supervisor.spawn(_run_in_background())
    return {"task_id": task_id, "session_id": session_id, "status": "QUEUED"}


def _format_sse(event: str, data: dict[str, Any], event_id: Optional[str] = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data)}")
    return "\n".join(lines) + "\n\n"


async def stream_task_events(
    *,
    task_id: str,
    fastapi_app: Optional[FastAPI],
    tenant_id: Optional[str],
    max_duration_seconds: float = 300.0,
) -> AsyncIterator[str]:
    """
    Yield authenticated SSE frames for `task_id` by incrementally tailing DB state
    across short-lived sessions (multi-worker safe; never holds a pool connection open).
    """
    poll_interval = get_settings().task_event_poll_interval_seconds
    wake_ev = _supervisor.register_listener(task_id)
    last_task_status: Optional[str] = None
    emitted_steps: set[int] = set()
    emitted_tools: dict[str, tuple[str, str]] = {}
    elapsed = 0.0

    try:
        while elapsed <= max_duration_seconds:
            async with open_short_lived_session(fastapi_app) as db:
                t_repo = TaskRepository(db)
                s_repo = SessionRepository(db)
                task = await t_repo.get_task(task_id)
                if task is None:
                    yield _format_sse("done", {"task_id": task_id, "status": "NOT_FOUND"})
                    return
                sess = await s_repo.get_session(
                    task.session_id, include_deleted=False, tenant_id=tenant_id
                )
                if sess is None:
                    yield _format_sse("done", {"task_id": task_id, "status": "NOT_FOUND"})
                    return

                if task.status != last_task_status:
                    last_task_status = task.status
                    yield _format_sse(
                        "task_status",
                        {
                            "task_id": task.id,
                            "session_id": task.session_id,
                            "status": task.status,
                            "steps_taken": task.steps_taken,
                            "total_tokens": task.total_tokens,
                            "latency_ms": task.latency_ms,
                            "error_message": task.error_message,
                        },
                        event_id=f"status:{task.status}",
                    )

                steps = await t_repo.get_steps(task.id)
                for step in steps:
                    if step.step_index not in emitted_steps:
                        emitted_steps.add(step.step_index)
                        yield _format_sse(
                            "step_recorded",
                            {
                                "task_id": task.id,
                                "step_index": step.step_index,
                                "prompt_tokens": step.prompt_tokens,
                                "completion_tokens": step.completion_tokens,
                                "latency_ms": step.latency_ms,
                                "has_tool_calls": bool(step.assistant_message.get("tool_calls")),
                            },
                            event_id=f"step:{step.step_index}",
                        )

                execs = await t_repo.get_tool_executions(task.id)
                for ex in execs:
                    sig = (ex.status, ex.approval_status)
                    if emitted_tools.get(ex.id) != sig:
                        emitted_tools[ex.id] = sig
                        yield _format_sse(
                            "tool_update",
                            {
                                "id": ex.id,
                                "task_id": task.id,
                                "tool_name": ex.tool_name,
                                "status": ex.status,
                                "approval_status": ex.approval_status,
                                "latency_ms": ex.latency_ms,
                                "error_message": ex.error_message,
                            },
                            event_id=f"tool:{ex.id}:{ex.status}:{ex.approval_status}",
                        )

                if task.status in _TERMINAL_OR_PAUSED_STATUSES:
                    yield _format_sse(
                        "done",
                        {
                            "task_id": task.id,
                            "session_id": task.session_id,
                            "status": task.status,
                            "steps_taken": task.steps_taken,
                            "total_tokens": task.total_tokens,
                            "final_answer": task.final_answer,
                        },
                    )
                    return

            wake_ev.clear()
            try:
                await asyncio.wait_for(wake_ev.wait(), timeout=poll_interval)
            except asyncio.TimeoutError:
                elapsed += poll_interval
                yield ": keepalive\n\n"
    finally:
        _supervisor.unregister_listener(task_id)
