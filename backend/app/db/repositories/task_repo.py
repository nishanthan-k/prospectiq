import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import OutreachDispatch, Session, Task, TaskStep, ToolExecution


class TaskConflictError(Exception):
    """Raised when an atomic task claim or state transition conflicts with current task state."""


class TaskRepository:
    """Repository for task lifecycle, step checkpointing, and idempotent tool execution."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    @staticmethod
    def compute_idempotency_key(task_id: str, tool_name: str, args: dict[str, Any]) -> str:
        """Compute deterministic SHA-256 idempotency key for a tool invocation."""
        canonical_args = json.dumps(args, sort_keys=True, separators=(",", ":"))
        raw = f"{task_id}:{tool_name}:{canonical_args}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    async def create_task(
        self,
        session_id: str,
        goal: str,
        max_steps: int = 6,
        locked_by: Optional[str] = None,
        lease_seconds: int = 60,
        allow_write_tools: bool = False,
        allowed_tools: Optional[list[str]] = None,
        model: Optional[str] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
        status: str = "PENDING",
    ) -> Task:
        """Create a new task in PENDING/QUEUED state with optional initial worker lease and execution config."""
        now = datetime.now(timezone.utc)
        lease_expires = now + timedelta(seconds=lease_seconds) if locked_by else None
        task = Task(
            session_id=session_id,
            goal=goal,
            status=status,
            max_steps=max_steps,
            allow_write_tools=allow_write_tools,
            allowed_tools=allowed_tools,
            model=model,
            initial_messages=initial_messages,
            locked_by=locked_by,
            lease_expires_at=lease_expires,
            heartbeat_at=now if locked_by else None,
        )
        self.db.add(task)
        await self.db.flush()
        return task

    async def get_task(self, task_id: str) -> Optional[Task]:
        """Fetch a task by ID."""
        stmt = select(Task).where(Task.id == task_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_tasks_for_session(self, session_id: str) -> list[Task]:
        """List all tasks belonging to a session in chronological order."""
        stmt = select(Task).where(Task.session_id == session_id).order_by(Task.created_at.asc())
        return list((await self.db.execute(stmt)).scalars().all())

    async def mark_running(
        self, task_id: str, locked_by: str, lease_seconds: int = 60
    ) -> Optional[Task]:
        """Transition a task to RUNNING and acquire/refresh its worker lease."""
        task = await self.get_task(task_id)
        if task is None:
            return None
        if task.status in ("COMPLETED", "FAILED", "CANCELLED"):
            raise ValueError(f"Task '{task_id}' is already in terminal state '{task.status}'")

        now = datetime.now(timezone.utc)
        if (
            task.status == "RUNNING"
            and task.locked_by
            and task.locked_by != locked_by
            and task.lease_expires_at is not None
        ):
            lease_exp = (
                task.lease_expires_at.replace(tzinfo=timezone.utc)
                if task.lease_expires_at.tzinfo is None
                else task.lease_expires_at
            )
            if lease_exp > now:
                raise ValueError(
                    f"Task '{task_id}' holds an active lease owned by '{task.locked_by}'"
                )

        task.status = "RUNNING"
        task.locked_by = locked_by
        task.heartbeat_at = now
        task.lease_expires_at = now + timedelta(seconds=lease_seconds)
        task.updated_at = now
        await self.db.flush()
        return task

    async def refresh_heartbeat(
        self, task_id: str, locked_by: str, lease_seconds: int = 60
    ) -> Optional[Task]:
        """Atomically extend the worker lease only if this worker still owns the RUNNING task."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(Task)
            .where(
                Task.id == task_id,
                Task.status == "RUNNING",
                Task.locked_by == locked_by,
            )
            .values(
                heartbeat_at=now,
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                updated_at=now,
            )
        )
        res = await self.db.execute(stmt)
        if res.rowcount != 1:
            return None
        task = await self.get_task(task_id)
        if task is not None:
            await self.db.refresh(task)
        return task

    async def _atomic_claim_task(
        self,
        task_id: str,
        where_clause: Any,
        locked_by: str,
        lease_seconds: int = 60,
        conflict_detail: str = "Task cannot be claimed in its current state",
    ) -> Optional[Task]:
        """Atomically transition a task to RUNNING under a new lease, or raise TaskConflictError."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(Task)
            .where(Task.id == task_id, where_clause)
            .values(
                status="RUNNING",
                locked_by=locked_by,
                heartbeat_at=now,
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                updated_at=now,
            )
        )
        res = await self.db.execute(stmt)
        if res.rowcount != 1:
            existing = await self.get_task(task_id)
            if existing is None:
                return None
            raise TaskConflictError(
                f"{conflict_detail} (task='{task_id}', status='{existing.status}', locked_by='{existing.locked_by}')"
            )
        await self.db.commit()
        task = await self.get_task(task_id)
        if task is not None:
            await self.db.refresh(task)
        return task

    async def claim_task_for_approval(
        self, task_id: str, locked_by: str, lease_seconds: int = 60
    ) -> Optional[Task]:
        """Atomically claim a WAITING_FOR_APPROVAL task for approve/reject processing."""
        return await self._atomic_claim_task(
            task_id=task_id,
            where_clause=(Task.status == "WAITING_FOR_APPROVAL"),
            locked_by=locked_by,
            lease_seconds=lease_seconds,
            conflict_detail="Task is not awaiting approval",
        )

    async def claim_task_for_reconcile(
        self, task_id: str, locked_by: str, lease_seconds: int = 60
    ) -> Optional[Task]:
        """Atomically claim a WAITING_FOR_APPROVAL or INTERRUPTED task for reconciliation."""
        return await self._atomic_claim_task(
            task_id=task_id,
            where_clause=Task.status.in_(["WAITING_FOR_APPROVAL", "INTERRUPTED"]),
            locked_by=locked_by,
            lease_seconds=lease_seconds,
            conflict_detail="Task is not eligible for reconciliation",
        )

    async def claim_task_for_resume(
        self,
        task_id: str,
        locked_by: str,
        lease_seconds: int = 60,
        now: Optional[datetime] = None,
    ) -> Optional[Task]:
        """Atomically claim an INTERRUPTED or expired-lease RUNNING task for resume."""
        check_now = now or datetime.now(timezone.utc)
        where_clause = or_(
            Task.status == "INTERRUPTED",
            and_(
                Task.status == "RUNNING",
                Task.lease_expires_at.is_not(None),
                Task.lease_expires_at < check_now,
            ),
        )
        return await self._atomic_claim_task(
            task_id=task_id,
            where_clause=where_clause,
            locked_by=locked_by,
            lease_seconds=lease_seconds,
            conflict_detail="Task is not interrupted and does not have an expired lease",
        )

    async def cancel_task(self, task_id: str, reason: Optional[str] = None) -> Optional[Task]:
        """Atomically cancel a QUEUED, PENDING, WAITING_FOR_APPROVAL, or INTERRUPTED task."""
        now = datetime.now(timezone.utc)
        stmt = (
            update(Task)
            .where(
                Task.id == task_id,
                Task.status.in_(["QUEUED", "PENDING", "WAITING_FOR_APPROVAL", "INTERRUPTED"]),
            )
            .values(
                status="CANCELLED",
                error_message=reason or "Task cancelled by user",
                locked_by=None,
                lease_expires_at=None,
                completed_at=now,
                updated_at=now,
            )
        )
        res = await self.db.execute(stmt)
        if res.rowcount != 1:
            existing = await self.get_task(task_id)
            if existing is None:
                return None
            raise TaskConflictError(f"Cannot cancel task '{task_id}' in status '{existing.status}'")
        await self.db.commit()
        task = await self.get_task(task_id)
        if task is not None:
            await self.db.refresh(task)
        return task

    async def mark_waiting_for_approval(
        self,
        task_id: str,
        steps_taken: int,
        total_tokens: int,
        latency_ms: float,
        reason: Optional[str] = None,
    ) -> Optional[Task]:
        """Transition a task to WAITING_FOR_APPROVAL, releasing lease and saving cumulative metrics."""
        task = await self.get_task(task_id)
        if task is None:
            return None
        now = datetime.now(timezone.utc)
        task.status = "WAITING_FOR_APPROVAL"
        task.steps_taken = steps_taken
        task.total_tokens = total_tokens
        task.latency_ms = latency_ms
        if reason is not None:
            task.error_message = reason
        task.locked_by = None
        task.lease_expires_at = None
        task.updated_at = now
        await self.db.flush()
        return task

    async def mark_interrupted(self, task_id: str, reason: Optional[str] = None) -> Optional[Task]:
        """Transition a task to INTERRUPTED and release its worker lease."""
        task = await self.get_task(task_id)
        if task is None:
            return None
        now = datetime.now(timezone.utc)
        task.status = "INTERRUPTED"
        if reason is not None:
            task.error_message = reason
        task.locked_by = None
        task.lease_expires_at = None
        task.updated_at = now
        await self.db.flush()
        return task

    async def expire_stale_leases(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """
        Sweep only RUNNING tasks whose lease_expires_at < now().
        Marks expired tasks INTERRUPTED and promotes orphaned RUNNING ToolExecutions:
        - non-idempotent -> UNKNOWN
        - idempotent -> FAILED
        """
        check_now = now or datetime.now(timezone.utc)
        stmt = select(Task).where(
            Task.status == "RUNNING",
            Task.lease_expires_at.is_not(None),
            Task.lease_expires_at < check_now,
        )
        expired_tasks = list((await self.db.execute(stmt)).scalars().all())
        interrupted_ids: list[str] = []
        unknown_flagged = 0

        for task in expired_tasks:
            task.status = "INTERRUPTED"
            task.locked_by = None
            task.lease_expires_at = None
            task.error_message = (
                "Worker lease expired before completion; task is eligible for resume."
            )
            task.updated_at = check_now
            interrupted_ids.append(task.id)

            exec_stmt = select(ToolExecution).where(
                ToolExecution.task_id == task.id,
                ToolExecution.status == "RUNNING",
            )
            running_execs = list((await self.db.execute(exec_stmt)).scalars().all())
            for ex in running_execs:
                if not ex.is_idempotent:
                    ex.status = "UNKNOWN"
                    ex.error_message = "Worker terminated mid-execution of non-idempotent tool."
                    unknown_flagged += 1
                else:
                    ex.status = "FAILED"
                    ex.error_message = "Worker terminated mid-execution."
                ex.completed_at = check_now

        await self.db.flush()
        return {
            "interrupted_task_ids": interrupted_ids,
            "unknown_tools_flagged": unknown_flagged,
            "swept_at": check_now,
        }

    async def mark_completed(
        self,
        task_id: str,
        final_answer: str,
        steps_taken: int,
        total_tokens: int,
        latency_ms: float,
    ) -> Optional[Task]:
        """Transition a task to COMPLETED with final synthesis metrics."""
        task = await self.get_task(task_id)
        if task is None:
            return None
        now = datetime.now(timezone.utc)
        task.status = "COMPLETED"
        task.final_answer = final_answer
        task.steps_taken = steps_taken
        task.total_tokens = total_tokens
        task.latency_ms = latency_ms
        task.completed_at = now
        task.updated_at = now
        task.lease_expires_at = None
        await self.db.flush()
        return task

    async def mark_failed(
        self,
        task_id: str,
        error_message: str,
        steps_taken: int = 0,
        total_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> Optional[Task]:
        """Transition a task to FAILED with diagnostic error message."""
        task = await self.get_task(task_id)
        if task is None:
            return None
        now = datetime.now(timezone.utc)
        task.status = "FAILED"
        task.error_message = error_message
        task.steps_taken = steps_taken
        task.total_tokens = total_tokens
        task.latency_ms = latency_ms
        task.completed_at = now
        task.updated_at = now
        task.lease_expires_at = None
        await self.db.flush()
        return task

    async def record_step(
        self,
        task_id: str,
        step_index: int,
        assistant_message: dict[str, Any],
        tool_messages: Optional[list[dict[str, Any]]] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> TaskStep:
        """Persist a TaskStep checkpoint with exact LLM/tool protocol messages."""
        step = TaskStep(
            task_id=task_id,
            step_index=step_index,
            assistant_message=assistant_message,
            tool_messages=tool_messages or [],
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
        self.db.add(step)
        await self.db.flush()
        return step

    async def update_step_tool_messages(
        self, step_id: str, tool_messages: list[dict[str, Any]]
    ) -> Optional[TaskStep]:
        """Update the 1:1 tool response messages on an existing TaskStep."""
        stmt = select(TaskStep).where(TaskStep.id == step_id)
        step = (await self.db.execute(stmt)).scalar_one_or_none()
        if step is None:
            return None
        step.tool_messages = list(tool_messages)
        await self.db.flush()
        return step

    async def append_step_tool_message(
        self, step_id: str, tool_message: dict[str, Any]
    ) -> Optional[TaskStep]:
        """
        Append or replace a single tool response message on TaskStep by tool_call_id,
        reassigning a fresh list copy so SQLAlchemy JSON change tracking fires reliably.
        """
        stmt = select(TaskStep).where(TaskStep.id == step_id)
        step = (await self.db.execute(stmt)).scalar_one_or_none()
        if step is None:
            return None
        call_id = tool_message.get("tool_call_id")
        existing = [dict(m) for m in (step.tool_messages or [])]
        filtered = [m for m in existing if not call_id or m.get("tool_call_id") != call_id]
        filtered.append(dict(tool_message))
        step.tool_messages = filtered
        await self.db.flush()
        return step

    async def get_steps(self, task_id: str) -> list[TaskStep]:
        """Fetch all reasoning steps for a task ordered by step_index."""
        stmt = (
            select(TaskStep).where(TaskStep.task_id == task_id).order_by(TaskStep.step_index.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def _insert_tool_execution(
        self,
        *,
        task_id: str,
        step_id: Optional[str],
        tool_name: str,
        tool_call_id: str,
        input_arguments: dict[str, Any],
        status: str,
        is_idempotent: bool,
        permission_level: str,
        approval_status: str,
    ) -> ToolExecution:
        idem_key = self.compute_idempotency_key(task_id, tool_name, input_arguments)
        execution = ToolExecution(
            task_id=task_id,
            step_id=step_id,
            idempotency_key=idem_key,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            status=status,
            is_idempotent=is_idempotent,
            input_arguments=input_arguments,
            permission_level=permission_level,
            approval_status=approval_status,
        )
        self.db.add(execution)
        await self.db.flush()
        return execution

    async def start_tool_execution(
        self,
        task_id: str,
        step_id: Optional[str],
        tool_name: str,
        tool_call_id: str,
        input_arguments: dict[str, Any],
        is_idempotent: bool = True,
        permission_level: str = "read_only",
        approval_status: str = "NONE",
    ) -> ToolExecution:
        """Insert a ToolExecution record in RUNNING state before tool dispatch."""
        return await self._insert_tool_execution(
            task_id=task_id,
            step_id=step_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            input_arguments=input_arguments,
            status="RUNNING",
            is_idempotent=is_idempotent,
            permission_level=permission_level,
            approval_status=approval_status,
        )

    async def create_pending_tool_execution(
        self,
        task_id: str,
        step_id: Optional[str],
        tool_name: str,
        tool_call_id: str,
        input_arguments: dict[str, Any],
        is_idempotent: bool = False,
        permission_level: str = "write_action",
    ) -> ToolExecution:
        """Park an approval-gated ToolExecution in PENDING state awaiting human review."""
        return await self._insert_tool_execution(
            task_id=task_id,
            step_id=step_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            input_arguments=input_arguments,
            status="PENDING",
            is_idempotent=is_idempotent,
            permission_level=permission_level,
            approval_status="PENDING",
        )

    async def get_tool_execution(self, execution_id: str) -> Optional[ToolExecution]:
        """Fetch a single ToolExecution by ID."""
        stmt = select(ToolExecution).where(ToolExecution.id == execution_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_pending_tool_executions(
        self, task_id: str, step_id: Optional[str] = None
    ) -> list[ToolExecution]:
        """List all ToolExecutions still awaiting approval for a task (optionally scoped to a step)."""
        stmt = select(ToolExecution).where(
            ToolExecution.task_id == task_id,
            ToolExecution.approval_status == "PENDING",
        )
        if step_id is not None:
            stmt = stmt.where(ToolExecution.step_id == step_id)
        stmt = stmt.order_by(ToolExecution.created_at.asc())
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_all_pending_approvals(
        self,
        session_id: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
        tenant_id: Optional[str] = None,
    ) -> list[tuple[ToolExecution, Task, Session]]:
        """List pending approvals joined with active (non-deleted) Sessions and Tasks."""
        stmt = (
            select(ToolExecution, Task, Session)
            .join(Task, ToolExecution.task_id == Task.id)
            .join(Session, Task.session_id == Session.id)
            .where(
                ToolExecution.approval_status == "PENDING",
                Task.status == "WAITING_FOR_APPROVAL",
                Session.is_deleted.is_(False),
            )
        )
        if session_id is not None:
            stmt = stmt.where(Task.session_id == session_id)
        if tenant_id is not None:
            stmt = stmt.where(Session.tenant_id == tenant_id)
        stmt = stmt.order_by(ToolExecution.created_at.desc()).limit(limit).offset(offset)
        rows = (await self.db.execute(stmt)).all()
        return [(row[0], row[1], row[2]) for row in rows]

    async def record_approval_decision(
        self,
        execution_id: str,
        decision: str,
        reviewer: Optional[str] = None,
        reason: Optional[str] = None,
        reviewed_arguments: Optional[dict[str, Any]] = None,
    ) -> Optional[ToolExecution]:
        """Record APPROVED or REJECTED audit metadata on a ToolExecution."""
        if decision not in ("APPROVED", "REJECTED"):
            raise ValueError(
                f"Invalid approval decision '{decision}'; expected APPROVED or REJECTED"
            )
        execution = await self.get_tool_execution(execution_id)
        if execution is None:
            return None
        now = datetime.now(timezone.utc)
        execution.approval_status = decision
        execution.approved_by = reviewer
        execution.approved_at = now
        if reviewed_arguments is not None:
            execution.reviewed_arguments = reviewed_arguments
        if decision == "REJECTED":
            execution.rejection_reason = reason
            execution.status = "FAILED"
            execution.error_message = f"Rejected by reviewer: {reason or 'No reason provided'}"
            execution.completed_at = now
        await self.db.flush()
        return execution

    async def reconcile_tool_execution(
        self,
        execution_id: str,
        outcome: str,
        reviewer: Optional[str],
        note: str,
        external_id: Optional[str] = None,
    ) -> Optional[ToolExecution]:
        """Resolve an UNKNOWN non-idempotent ToolExecution after human verification."""
        if outcome not in ("CONFIRMED_SUCCEEDED", "CONFIRMED_NOT_EXECUTED"):
            raise ValueError(
                f"Invalid reconcile outcome '{outcome}'; expected CONFIRMED_SUCCEEDED or CONFIRMED_NOT_EXECUTED"
            )
        execution = await self.get_tool_execution(execution_id)
        if execution is None:
            return None
        now = datetime.now(timezone.utc)
        execution.approved_by = reviewer
        execution.approved_at = now
        execution.completed_at = now
        if outcome == "CONFIRMED_SUCCEEDED":
            execution.status = "COMPLETED"
            execution.error_message = None
            execution.output_payload = {
                "status": "confirmed_succeeded",
                "external_id": external_id,
                "note": note,
            }
        else:
            execution.status = "FAILED"
            execution.error_message = note
        await self.db.flush()
        return execution

    async def get_outreach_dispatch_by_key(
        self, idempotency_key: str
    ) -> Optional[OutreachDispatch]:
        """Fetch an OutreachDispatch record by its unique idempotency_key."""
        stmt = select(OutreachDispatch).where(OutreachDispatch.idempotency_key == idempotency_key)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def acquire_outreach_dispatch(
        self,
        *,
        task_id: str,
        tool_execution_id: str,
        idempotency_key: str,
        recipient_email: str,
        subject: str,
        body: str,
        channel: str = "email",
    ) -> tuple[OutreachDispatch, str]:
        """
        Atomically acquire an OutreachDispatch send lock for `idempotency_key`.
        Returns `(dispatch, state)` where `state` is:
          - 'ACQUIRED': safe to invoke external transport (newly created or FAILED -> SENDING).
          - 'ALREADY_SENT': already SENT; caller must reuse stored metadata without sending.
          - 'IN_FLIGHT_UNKNOWN': currently SENDING from an earlier crash; caller must halt/reconcile.
        """
        existing = await self.get_outreach_dispatch_by_key(idempotency_key)
        if existing is not None:
            if existing.status == "SENT":
                return existing, "ALREADY_SENT"
            if existing.status == "SENDING":
                return existing, "IN_FLIGHT_UNKNOWN"
            # Transition FAILED -> SENDING atomically without hitting UNIQUE(idempotency_key)
            stmt = (
                update(OutreachDispatch)
                .where(
                    OutreachDispatch.id == existing.id,
                    OutreachDispatch.status == "FAILED",
                )
                .values(
                    status="SENDING",
                    recipient_email=recipient_email,
                    subject=subject,
                    body=body,
                    channel=channel,
                    error_message=None,
                )
            )
            res = await self.db.execute(stmt)
            if res.rowcount != 1:
                refreshed = await self.get_outreach_dispatch_by_key(idempotency_key)
                if refreshed and refreshed.status == "SENT":
                    return refreshed, "ALREADY_SENT"
                return (refreshed or existing), "IN_FLIGHT_UNKNOWN"
            await self.db.flush()
            await self.db.refresh(existing)
            return existing, "ACQUIRED"

        dispatch = OutreachDispatch(
            task_id=task_id,
            tool_execution_id=tool_execution_id,
            idempotency_key=idempotency_key,
            recipient_email=recipient_email,
            subject=subject,
            body=body,
            channel=channel,
            status="SENDING",
        )
        try:
            async with self.db.begin_nested():
                self.db.add(dispatch)
                await self.db.flush()
            return dispatch, "ACQUIRED"
        except IntegrityError:
            winner = await self.get_outreach_dispatch_by_key(idempotency_key)
            assert winner is not None
            if winner.status == "SENT":
                return winner, "ALREADY_SENT"
            return winner, "IN_FLIGHT_UNKNOWN"

    async def complete_outreach_dispatch(
        self,
        dispatch_id: str,
        provider_message_id: str,
        sent_at: Optional[datetime] = None,
    ) -> Optional[OutreachDispatch]:
        """Mark an OutreachDispatch as SENT with delivery metadata."""
        stmt = select(OutreachDispatch).where(OutreachDispatch.id == dispatch_id)
        dispatch = (await self.db.execute(stmt)).scalar_one_or_none()
        if dispatch is None:
            return None
        dispatch.status = "SENT"
        dispatch.provider_message_id = provider_message_id
        dispatch.sent_at = sent_at or datetime.now(timezone.utc)
        dispatch.error_message = None
        await self.db.flush()
        return dispatch

    async def fail_outreach_dispatch(
        self, dispatch_id: str, error_message: str
    ) -> Optional[OutreachDispatch]:
        """Mark an OutreachDispatch as FAILED on deterministic pre-send failure or reconciliation."""
        stmt = select(OutreachDispatch).where(OutreachDispatch.id == dispatch_id)
        dispatch = (await self.db.execute(stmt)).scalar_one_or_none()
        if dispatch is None:
            return None
        dispatch.status = "FAILED"
        dispatch.error_message = error_message
        await self.db.flush()
        return dispatch

    async def complete_tool_execution(
        self, execution_id: str, output_payload: Any, latency_ms: float
    ) -> Optional[ToolExecution]:
        """Mark a ToolExecution as COMPLETED with its structured output."""
        stmt = select(ToolExecution).where(ToolExecution.id == execution_id)
        execution = (await self.db.execute(stmt)).scalar_one_or_none()
        if execution is None:
            return None
        execution.status = "COMPLETED"
        execution.output_payload = output_payload
        execution.latency_ms = latency_ms
        execution.completed_at = datetime.now(timezone.utc)
        await self.db.flush()
        return execution

    async def fail_tool_execution(
        self,
        execution_id: str,
        error_message: str,
        latency_ms: float = 0.0,
        status: str = "FAILED",
    ) -> Optional[ToolExecution]:
        """Mark a ToolExecution as FAILED or UNKNOWN on error/crash."""
        if status not in ("FAILED", "UNKNOWN"):
            raise ValueError(f"Invalid failure status '{status}'; expected FAILED or UNKNOWN")
        stmt = select(ToolExecution).where(ToolExecution.id == execution_id)
        execution = (await self.db.execute(stmt)).scalar_one_or_none()
        if execution is None:
            return None
        execution.status = status
        execution.error_message = error_message
        execution.latency_ms = latency_ms
        execution.completed_at = datetime.now(timezone.utc)
        await self.db.flush()
        return execution

    async def find_completed_by_idempotency_key(
        self, idempotency_key: str
    ) -> Optional[ToolExecution]:
        """Look up a previously COMPLETED ToolExecution matching an idempotency key."""
        stmt = (
            select(ToolExecution)
            .where(
                ToolExecution.idempotency_key == idempotency_key,
                ToolExecution.status == "COMPLETED",
            )
            .order_by(ToolExecution.created_at.desc())
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def find_unknown_non_idempotent_by_key(
        self, idempotency_key: str
    ) -> Optional[ToolExecution]:
        """Look up a prior UNKNOWN non-idempotent ToolExecution matching an idempotency key."""
        stmt = (
            select(ToolExecution)
            .where(
                ToolExecution.idempotency_key == idempotency_key,
                ToolExecution.status == "UNKNOWN",
                ToolExecution.is_idempotent.is_(False),
            )
            .order_by(ToolExecution.created_at.desc())
            .limit(1)
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_tool_executions(self, task_id: str) -> list[ToolExecution]:
        """Fetch all tool execution audit records for a task."""
        stmt = (
            select(ToolExecution)
            .where(ToolExecution.task_id == task_id)
            .order_by(ToolExecution.created_at.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_outreach_dispatches(
        self,
        *,
        tenant_id: Optional[str] = None,
        status: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[tuple[OutreachDispatch, Task, Session]]:
        """List OutreachDispatch audit records joined to active non-deleted sessions."""
        stmt = (
            select(OutreachDispatch, Task, Session)
            .join(Task, Task.id == OutreachDispatch.task_id)
            .join(Session, Session.id == Task.session_id)
            .where(Session.is_deleted.is_(False))
        )
        if tenant_id is not None:
            stmt = stmt.where(Session.tenant_id == tenant_id)
        if status is not None:
            stmt = stmt.where(OutreachDispatch.status == status)
        if session_id is not None:
            stmt = stmt.where(Session.id == session_id)
        stmt = stmt.order_by(OutreachDispatch.created_at.desc()).limit(limit).offset(offset)
        rows = (await self.db.execute(stmt)).all()
        return [(d, t, s) for d, t, s in rows]
