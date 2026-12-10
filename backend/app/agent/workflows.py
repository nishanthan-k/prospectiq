import json
import os
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.models import AgentRunResponse, AgentRunResult, PendingApprovalSummary
from app.agent.runner import AgentRunner, _rehydrate_tool_call_trace, _to_pending_summary
from app.agent.service import finalize_agent_run_response
from app.agent.tools.base import ToolPermissionLevel
from app.agent.tools.outreach import (
    reset_dispatch_idempotency_key,
    set_dispatch_idempotency_key,
)
from app.agent.tools.registry import ToolRegistry, get_default_registry
from app.core.logger import log
from app.db import (
    CampaignRepository,
    SessionRepository,
    Task,
    TaskConflictError,
    TaskRepository,
    ToolExecution,
    get_session_factory,
)
from app.observability import (
    bind_trace_attributes,
    emit_alert,
    emit_score,
    observe_outreach_dispatch,
    observe_span,
    seed_trace_id,
)


class WorkflowNotFoundError(Exception):
    """Raised when a target task, session, or tool execution does not exist."""


async def _get_active_task_and_company(
    db: AsyncSession,
    task_id: str,
    tenant_id: Optional[str] = None,
) -> tuple[Task, Optional[str]]:
    t_repo = TaskRepository(db)
    s_repo = SessionRepository(db)
    task = await t_repo.get_task(task_id)
    if task is None:
        raise WorkflowNotFoundError(f"Task '{task_id}' not found")
    sess = await s_repo.get_session(
        task.session_id,
        include_deleted=False,
        tenant_id=tenant_id,
    )
    if sess is None:
        raise WorkflowNotFoundError(f"Task '{task_id}' not found")
    return task, sess.company_name


async def _claim_for_approval_decision(
    db: AsyncSession,
    task_id: str,
    tool_execution_id: str,
    worker_id: str,
    tenant_id: Optional[str] = None,
) -> tuple[Task, ToolExecution, Optional[str]]:
    """
    Atomically claim a WAITING_FOR_APPROVAL task and perform post-claim TOCTOU verification
    on the target ToolExecution. Releases the claim if verification fails.
    """
    t_repo = TaskRepository(db)
    _, company_name = await _get_active_task_and_company(db, task_id, tenant_id=tenant_id)

    exec_row = await t_repo.get_tool_execution(tool_execution_id)
    if exec_row is None or exec_row.task_id != task_id:
        raise WorkflowNotFoundError(
            f"ToolExecution '{tool_execution_id}' not found on task '{task_id}'"
        )

    claimed = await t_repo.claim_task_for_approval(task_id, locked_by=worker_id)
    if claimed is None:
        raise WorkflowNotFoundError(f"Task '{task_id}' not found")

    await db.refresh(exec_row)
    if exec_row.approval_status != "PENDING":
        await t_repo.mark_waiting_for_approval(
            claimed.id,
            steps_taken=claimed.steps_taken,
            total_tokens=claimed.total_tokens,
            latency_ms=claimed.latency_ms,
        )
        await db.commit()
        raise TaskConflictError(
            f"ToolExecution '{tool_execution_id}' is no longer pending approval "
            f"(approval_status='{exec_row.approval_status}')"
        )

    return claimed, exec_row, company_name


async def _build_paused_response(
    *,
    db: AsyncSession,
    task: Task,
    request_id: str,
    message: str,
    pending_rows: list[ToolExecution],
    company_name: Optional[str],
) -> AgentRunResponse:
    t_repo = TaskRepository(db)
    steps = await t_repo.get_steps(task.id)
    step_idx_by_id = {s.id: s.step_index for s in steps}
    all_execs = await t_repo.get_tool_executions(task.id)
    trace = _rehydrate_tool_call_trace(steps, all_execs)

    pending_summaries: list[PendingApprovalSummary] = [
        _to_pending_summary(ex, step_idx_by_id.get(ex.step_id or "", 0)) for ex in pending_rows
    ]
    result = AgentRunResult(
        final_answer=message,
        steps_taken=max(1, task.steps_taken or len(steps)),
        is_completed=False,
        status="WAITING_FOR_APPROVAL",
        pending_approvals=pending_summaries,
        tool_calls=trace,
        total_tokens=task.total_tokens,
        latency_ms=task.latency_ms,
        session_id=task.session_id,
        task_id=task.id,
    )
    return await finalize_agent_run_response(
        request_id=request_id,
        goal=task.goal,
        result=result,
        total_latency_ms=task.latency_ms,
        company_name=company_name,
        db=db,
    )


async def _dispatch_approved_send_email(
    *,
    db: AsyncSession,
    t_repo: TaskRepository,
    task: Task,
    exec_row: ToolExecution,
    clean_args: dict[str, Any],
    reg: ToolRegistry,
) -> tuple[bool, dict[str, Any], Optional[str]]:
    """
    Execute send_outreach_email protected by the OutreachDispatch unique-key lock.
    Returns `(halted_for_reconcile, payload, error_message)`.
    """
    async with observe_span(
        "outreach.dispatch",
        input={
            "recipient_email": clean_args.get("recipient_email"),
            "subject": clean_args.get("subject"),
        },
        metadata={
            "task_id": task.id,
            "tool_execution_id": exec_row.id,
            "channel": clean_args.get("channel", "email"),
        },
    ) as disp_span:
        dispatch, state = await t_repo.acquire_outreach_dispatch(
            task_id=task.id,
            tool_execution_id=exec_row.id,
            idempotency_key=exec_row.idempotency_key,
            recipient_email=clean_args["recipient_email"],
            subject=clean_args["subject"],
            body=clean_args["body"],
            channel=clean_args.get("channel", "email"),
        )
        if state == "ALREADY_SENT":
            payload = {
                "status": "sent",
                "provider_message_id": dispatch.provider_message_id,
                "recipient_email": dispatch.recipient_email,
                "subject": dispatch.subject,
                "channel": dispatch.channel,
                "sent_at": dispatch.sent_at.isoformat() if dispatch.sent_at else None,
                "deduplicated": True,
            }
            await t_repo.complete_tool_execution(exec_row.id, payload, latency_ms=0.0)
            observe_outreach_dispatch("deduplicated")
            disp_span.update(output={"deduplicated": True, "status": "ALREADY_SENT"})
            return False, payload, None

        if state == "IN_FLIGHT_UNKNOWN":
            err = "OutreachDispatch is already in SENDING state from an earlier crash; requires reconciliation."
            await t_repo.fail_tool_execution(exec_row.id, err, latency_ms=0.0, status="UNKNOWN")
            observe_outreach_dispatch("unknown")
            emit_alert(
                severity="CRITICAL",
                category="unknown_tool",
                title="Outreach dispatch stuck in SENDING state",
                message=err,
                dedupe_key=exec_row.idempotency_key,
                details={"task_id": task.id, "tool_execution_id": exec_row.id},
            )
            disp_span.update(output={"status": "IN_FLIGHT_UNKNOWN"})
            return True, {"error": err}, err

        # Commit SENDING lock prior to external transport
        await db.commit()

        t0 = time.perf_counter()
        idem_token = set_dispatch_idempotency_key(exec_row.idempotency_key)
        try:
            out = await reg.execute_tool(
                name=exec_row.tool_name,
                args=clean_args,
                authorized_permission_level=ToolPermissionLevel.WRITE_ACTION,
                is_approved=True,
            )
        except BaseException as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            observe_outreach_dispatch("unknown")
            emit_alert(
                severity="CRITICAL",
                category="unknown_tool",
                title="Outreach dispatch interrupted in-flight",
                message=f"send_outreach_email crashed for task {task.id}; manual reconciliation required.",
                dedupe_key=exec_row.id,
                details={
                    "task_id": task.id,
                    "tool_execution_id": exec_row.id,
                    "error": str(exc)[:300],
                },
            )
            await t_repo.fail_tool_execution(
                exec_row.id, error_message=str(exc), latency_ms=dur_ms, status="UNKNOWN"
            )
            await t_repo.mark_waiting_for_approval(
                task.id,
                steps_taken=task.steps_taken,
                total_tokens=task.total_tokens,
                latency_ms=task.latency_ms,
                reason="External outreach send interrupted; requires reconciliation.",
            )
            await db.commit()
            raise
        finally:
            reset_dispatch_idempotency_key(idem_token)

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if out.success:
            payload = dict(out.data or {})
            sent_at_raw = payload.get("sent_at")
            sent_dt = datetime.fromisoformat(sent_at_raw) if isinstance(sent_at_raw, str) else None
            await t_repo.complete_outreach_dispatch(
                dispatch.id,
                provider_message_id=str(payload.get("provider_message_id") or f"msg_{exec_row.id}"),
                sent_at=sent_dt,
            )
            await t_repo.complete_tool_execution(exec_row.id, payload, latency_ms=dur_ms)
            observe_outreach_dispatch("sent")
            disp_span.update(
                output={
                    "deduplicated": False,
                    "simulated": payload.get("simulated"),
                    "status": "SENT",
                }
            )
            return False, payload, None

        err_msg = out.error or "Outreach dispatch failed"
        await t_repo.fail_outreach_dispatch(dispatch.id, err_msg)
        await t_repo.fail_tool_execution(exec_row.id, err_msg, latency_ms=dur_ms, status="FAILED")
        observe_outreach_dispatch("failed")
        emit_alert(
            severity="ERROR",
            category="outreach_dispatch_failed",
            title="Approved outreach dispatch failed",
            message=f"Task {task.id} outreach dispatch failed: {err_msg}",
            dedupe_key=task.id,
            details={"task_id": task.id, "tool_execution_id": exec_row.id, "error": err_msg[:300]},
        )
        disp_span.update(level="ERROR", status_message=err_msg)
        return False, {"error": err_msg}, err_msg


async def approve_tool_execution(
    *,
    db: AsyncSession,
    task_id: str,
    tool_execution_id: str,
    reviewer: Optional[str] = None,
    reason: Optional[str] = None,
    modified_arguments: Optional[dict[str, Any]] = None,
    worker_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    registry: Optional[ToolRegistry] = None,
    runner: Optional[AgentRunner] = None,
) -> AgentRunResponse:
    """
    Validate optional argument edits, atomically claim task, idempotently execute the approved tool,
    commit checkpoints BEFORE resuming, and either pause for remaining step approvals or resume loop.
    """
    req_id = f"apr_{uuid.uuid4().hex[:8]}"
    effective_worker = worker_id or f"worker-{os.getpid()}"
    reg = registry or get_default_registry()
    t_repo = TaskRepository(db)
    trace_id = seed_trace_id(task_id)

    await _get_active_task_and_company(db, task_id, tenant_id=tenant_id)

    # 1. Pre-claim schema validation of modified_arguments (422 before mutating state)
    preview_exec = await t_repo.get_tool_execution(tool_execution_id)
    if preview_exec is None or preview_exec.task_id != task_id:
        raise WorkflowNotFoundError(
            f"ToolExecution '{tool_execution_id}' not found on task '{task_id}'"
        )

    tool_obj = reg.get(preview_exec.tool_name)
    if tool_obj is None:
        raise ValueError(f"Registered tool '{preview_exec.tool_name}' not found")

    raw_effective = (
        dict(modified_arguments)
        if modified_arguments is not None
        else dict(preview_exec.input_arguments or {})
    )
    validated = tool_obj.args_schema.model_validate(raw_effective)
    clean_args = validated.model_dump()

    # 2. Atomic claim + post-claim TOCTOU verification
    task, exec_row, company_name = await _claim_for_approval_decision(
        db, task_id, tool_execution_id, effective_worker, tenant_id=tenant_id
    )

    with bind_trace_attributes(session_id=task.session_id, tags=["workflow", "approve"]):
        async with observe_span(
            "workflow.approve",
            trace_id=trace_id,
            input={
                "task_id": task_id,
                "tool_execution_id": tool_execution_id,
                "reviewer": reviewer,
                "modified": modified_arguments is not None,
            },
            metadata={"request_id": req_id, "tool_name": exec_row.tool_name},
        ) as wf_span:
            await t_repo.record_approval_decision(
                exec_row.id,
                decision="APPROVED",
                reviewer=reviewer,
                reason=reason,
                reviewed_arguments=clean_args if modified_arguments is not None else None,
            )
            await db.commit()
            emit_score("hitl_decision", "APPROVED", trace_id=trace_id, data_type="CATEGORICAL")

            # 3. Execute approved tool (OutreachDispatch protected for send_outreach_email)
            if exec_row.tool_name == "send_outreach_email":
                halted, tool_payload, _ = await _dispatch_approved_send_email(
                    db=db,
                    t_repo=t_repo,
                    task=task,
                    exec_row=exec_row,
                    clean_args=clean_args,
                    reg=reg,
                )
                if halted:
                    await t_repo.mark_waiting_for_approval(
                        task.id,
                        steps_taken=task.steps_taken,
                        total_tokens=task.total_tokens,
                        latency_ms=task.latency_ms,
                        reason="OutreachDispatch is in SENDING state; requires reconciliation.",
                    )
                    await db.commit()
                    return await _build_paused_response(
                        db=db,
                        task=task,
                        request_id=req_id,
                        message="Non-idempotent send is in SENDING/UNKNOWN state and requires reconciliation.",
                        pending_rows=[exec_row],
                        company_name=company_name,
                    )
            else:
                t0 = time.perf_counter()
                out = await reg.execute_tool(
                    name=exec_row.tool_name,
                    args=clean_args,
                    authorized_permission_level=ToolPermissionLevel.WRITE_ACTION,
                    is_approved=True,
                )
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if out.success:
                    tool_payload = out.data if isinstance(out.data, dict) else {"result": out.data}
                    await t_repo.complete_tool_execution(
                        exec_row.id, tool_payload, latency_ms=dur_ms
                    )
                else:
                    tool_payload = {"error": out.error}
                    await t_repo.fail_tool_execution(
                        exec_row.id, out.error or "Tool failed", latency_ms=dur_ms, status="FAILED"
                    )

            # 4. Append tool message to TaskStep & COMMIT BEFORE calling resume()
            if exec_row.step_id is not None:
                await t_repo.append_step_tool_message(
                    exec_row.step_id,
                    {
                        "role": "tool",
                        "tool_call_id": exec_row.tool_call_id,
                        "name": exec_row.tool_name,
                        "content": json.dumps(tool_payload),
                    },
                )
            await db.commit()

            # 5. Stay paused if sibling pending approvals remain on this step
            remaining_pending = await t_repo.get_pending_tool_executions(
                task.id, step_id=exec_row.step_id
            )
            if remaining_pending:
                pause_msg = "Workflow paused awaiting remaining human approval(s)."
                await t_repo.mark_waiting_for_approval(
                    task.id,
                    steps_taken=task.steps_taken,
                    total_tokens=task.total_tokens,
                    latency_ms=task.latency_ms,
                    reason=pause_msg,
                )
                await db.commit()
                wf_span.update(
                    output={"status": "WAITING_FOR_APPROVAL", "remaining": len(remaining_pending)}
                )
                return await _build_paused_response(
                    db=db,
                    task=task,
                    request_id=req_id,
                    message=pause_msg,
                    pending_rows=remaining_pending,
                    company_name=company_name,
                )

            # 6. All approvals resolved -> resume AgentRunner loop
            t_resume = time.perf_counter()
            active_runner = runner or AgentRunner(registry=reg)
            resumed = await active_runner.resume(
                task_id=task.id, db=db, worker_id=effective_worker, request_id=req_id
            )
            wall_ms = round(task.latency_ms + (time.perf_counter() - t_resume) * 1000.0, 2)
            wf_span.update(output={"status": resumed.status, "steps_taken": resumed.steps_taken})
            return await finalize_agent_run_response(
                request_id=req_id,
                goal=task.goal,
                result=resumed,
                total_latency_ms=wall_ms,
                company_name=company_name,
                db=db,
            )


async def reject_tool_execution(
    *,
    db: AsyncSession,
    task_id: str,
    tool_execution_id: str,
    reviewer: Optional[str] = None,
    reason: str = "Rejected by reviewer",
    worker_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    registry: Optional[ToolRegistry] = None,
    runner: Optional[AgentRunner] = None,
) -> AgentRunResponse:
    """
    Atomically claim task, mark ToolExecution REJECTED, commit rejection tool message,
    and either stay paused for sibling approvals or resume loop so LLM adapts/concludes.
    """
    req_id = f"rej_{uuid.uuid4().hex[:8]}"
    effective_worker = worker_id or f"worker-{os.getpid()}"
    reg = registry or get_default_registry()
    t_repo = TaskRepository(db)
    trace_id = seed_trace_id(task_id)

    task, exec_row, company_name = await _claim_for_approval_decision(
        db, task_id, tool_execution_id, effective_worker, tenant_id=tenant_id
    )

    with bind_trace_attributes(session_id=task.session_id, tags=["workflow", "reject"]):
        async with observe_span(
            "workflow.reject",
            trace_id=trace_id,
            input={
                "task_id": task_id,
                "tool_execution_id": tool_execution_id,
                "reviewer": reviewer,
                "reason": reason,
            },
            metadata={"request_id": req_id, "tool_name": exec_row.tool_name},
        ) as wf_span:
            await t_repo.record_approval_decision(
                exec_row.id, decision="REJECTED", reviewer=reviewer, reason=reason
            )
            if exec_row.step_id is not None:
                await t_repo.append_step_tool_message(
                    exec_row.step_id,
                    {
                        "role": "tool",
                        "tool_call_id": exec_row.tool_call_id,
                        "name": exec_row.tool_name,
                        "content": json.dumps(
                            {
                                "status": "rejected",
                                "error": f"Human reviewer rejected action: {reason}",
                            }
                        ),
                    },
                )
            await db.commit()
            emit_score(
                "hitl_decision",
                "REJECTED",
                trace_id=trace_id,
                data_type="CATEGORICAL",
                comment=reason,
            )

            remaining_pending = await t_repo.get_pending_tool_executions(
                task.id, step_id=exec_row.step_id
            )
            if remaining_pending:
                pause_msg = "Workflow paused awaiting remaining human approval(s)."
                await t_repo.mark_waiting_for_approval(
                    task.id,
                    steps_taken=task.steps_taken,
                    total_tokens=task.total_tokens,
                    latency_ms=task.latency_ms,
                    reason=pause_msg,
                )
                await db.commit()
                wf_span.update(
                    output={"status": "WAITING_FOR_APPROVAL", "remaining": len(remaining_pending)}
                )
                return await _build_paused_response(
                    db=db,
                    task=task,
                    request_id=req_id,
                    message=pause_msg,
                    pending_rows=remaining_pending,
                    company_name=company_name,
                )

            t_resume = time.perf_counter()
            active_runner = runner or AgentRunner(registry=reg)
            resumed = await active_runner.resume(
                task_id=task.id, db=db, worker_id=effective_worker, request_id=req_id
            )
            wall_ms = round(task.latency_ms + (time.perf_counter() - t_resume) * 1000.0, 2)
            wf_span.update(output={"status": resumed.status, "steps_taken": resumed.steps_taken})
            return await finalize_agent_run_response(
                request_id=req_id,
                goal=task.goal,
                result=resumed,
                total_latency_ms=wall_ms,
                company_name=company_name,
                db=db,
            )


async def resume_interrupted_task(
    *,
    db: AsyncSession,
    task_id: str,
    worker_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    registry: Optional[ToolRegistry] = None,
    runner: Optional[AgentRunner] = None,
) -> AgentRunResponse:
    """Atomically claim an INTERRUPTED (or expired-lease RUNNING) task and resume execution."""
    req_id = f"rsm_{uuid.uuid4().hex[:8]}"
    effective_worker = worker_id or f"worker-{os.getpid()}"
    reg = registry or get_default_registry()
    t_repo = TaskRepository(db)
    trace_id = seed_trace_id(task_id)

    _, company_name = await _get_active_task_and_company(db, task_id, tenant_id=tenant_id)
    claimed = await t_repo.claim_task_for_resume(task_id, locked_by=effective_worker)
    if claimed is None:
        raise WorkflowNotFoundError(f"Task '{task_id}' not found")

    with bind_trace_attributes(session_id=claimed.session_id, tags=["workflow", "resume"]):
        async with observe_span(
            "workflow.resume",
            trace_id=trace_id,
            input={"task_id": task_id, "worker_id": effective_worker},
            metadata={"request_id": req_id},
        ) as wf_span:
            t0 = time.perf_counter()
            active_runner = runner or AgentRunner(registry=reg)
            resumed = await active_runner.resume(
                task_id=claimed.id, db=db, worker_id=effective_worker, request_id=req_id
            )
            wall_ms = round(claimed.latency_ms + (time.perf_counter() - t0) * 1000.0, 2)
            wf_span.update(output={"status": resumed.status, "steps_taken": resumed.steps_taken})
            return await finalize_agent_run_response(
                request_id=req_id,
                goal=claimed.goal,
                result=resumed,
                total_latency_ms=wall_ms,
                company_name=company_name,
                db=db,
            )


async def reconcile_unknown_tool(
    *,
    db: AsyncSession,
    task_id: str,
    tool_execution_id: str,
    outcome: str,
    reviewer: Optional[str],
    note: str,
    external_id: Optional[str] = None,
    worker_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Resolve an UNKNOWN non-idempotent ToolExecution (and any SENDING OutreachDispatch),
    append its diagnostic/success tool_message, and transition task to INTERRUPTED or WAITING_FOR_APPROVAL.
    """
    effective_worker = worker_id or f"ops-{os.getpid()}"
    t_repo = TaskRepository(db)
    trace_id = seed_trace_id(task_id)

    task_before, _ = await _get_active_task_and_company(db, task_id, tenant_id=tenant_id)
    prev_status = task_before.status

    exec_row = await t_repo.get_tool_execution(tool_execution_id)
    if exec_row is None or exec_row.task_id != task_id:
        raise WorkflowNotFoundError(
            f"ToolExecution '{tool_execution_id}' not found on task '{task_id}'"
        )

    claimed = await t_repo.claim_task_for_reconcile(task_id, locked_by=effective_worker)
    if claimed is None:
        raise WorkflowNotFoundError(f"Task '{task_id}' not found")

    with bind_trace_attributes(session_id=claimed.session_id, tags=["workflow", "reconcile"]):
        async with observe_span(
            "workflow.reconcile",
            trace_id=trace_id,
            input={
                "task_id": task_id,
                "tool_execution_id": tool_execution_id,
                "outcome": outcome,
                "reviewer": reviewer,
            },
        ) as wf_span:
            await db.refresh(exec_row)
            if exec_row.status != "UNKNOWN" or exec_row.is_idempotent:
                if prev_status == "INTERRUPTED":
                    await t_repo.mark_interrupted(claimed.id, reason=claimed.error_message)
                else:
                    await t_repo.mark_waiting_for_approval(
                        claimed.id, claimed.steps_taken, claimed.total_tokens, claimed.latency_ms
                    )
                await db.commit()
                raise TaskConflictError(
                    f"ToolExecution '{tool_execution_id}' is not an UNKNOWN non-idempotent execution "
                    f"(status='{exec_row.status}', is_idempotent={exec_row.is_idempotent})"
                )

            await t_repo.reconcile_tool_execution(
                exec_row.id, outcome=outcome, reviewer=reviewer, note=note, external_id=external_id
            )

            dispatch = await t_repo.get_outreach_dispatch_by_key(exec_row.idempotency_key)
            if dispatch is not None and dispatch.status == "SENDING":
                if outcome == "CONFIRMED_SUCCEEDED":
                    await t_repo.complete_outreach_dispatch(
                        dispatch.id, provider_message_id=external_id or f"reconciled_{exec_row.id}"
                    )
                else:
                    await t_repo.fail_outreach_dispatch(dispatch.id, error_message=note)

            if exec_row.step_id is not None:
                if outcome == "CONFIRMED_SUCCEEDED":
                    tool_msg_content = json.dumps(exec_row.output_payload)
                else:
                    tool_msg_content = json.dumps({"status": "not_executed", "error": note})
                await t_repo.append_step_tool_message(
                    exec_row.step_id,
                    {
                        "role": "tool",
                        "tool_call_id": exec_row.tool_call_id,
                        "name": exec_row.tool_name,
                        "content": tool_msg_content,
                    },
                )

            # Check if any other PENDING or UNKNOWN non-idempotent executions remain on this task
            all_execs = await t_repo.get_tool_executions(claimed.id)
            unresolved = [
                ex
                for ex in all_execs
                if ex.approval_status == "PENDING"
                or (not ex.is_idempotent and ex.status == "UNKNOWN")
            ]
            if unresolved:
                await t_repo.mark_waiting_for_approval(
                    claimed.id,
                    claimed.steps_taken,
                    claimed.total_tokens,
                    claimed.latency_ms,
                    reason="Additional approvals or unknown tool reconciliations remain.",
                )
                eligible = False
            else:
                await t_repo.mark_interrupted(
                    claimed.id,
                    reason="All unknown tool executions reconciled; eligible for resume.",
                )
                eligible = True

            await db.commit()
            await db.refresh(claimed)
            result_summary = {
                "task_id": claimed.id,
                "tool_execution_id": exec_row.id,
                "tool_status": exec_row.status,
                "task_status": claimed.status,
                "eligible_for_resume": eligible,
            }
            wf_span.update(output=result_summary)
            emit_score(
                "hitl_decision",
                outcome,
                trace_id=trace_id,
                data_type="CATEGORICAL",
                comment=note,
            )
            return result_summary


async def cancel_workflow_task(
    *,
    db: AsyncSession,
    task_id: str,
    reason: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> Task:
    """Cancel a WAITING_FOR_APPROVAL or INTERRUPTED task cleanly."""
    task, _ = await _get_active_task_and_company(db, task_id, tenant_id=tenant_id)
    trace_id = seed_trace_id(task_id)
    with bind_trace_attributes(session_id=task.session_id, tags=["workflow", "cancel"]):
        async with observe_span(
            "workflow.cancel",
            trace_id=trace_id,
            input={"task_id": task_id, "reason": reason},
        ) as wf_span:
            t_repo = TaskRepository(db)
            cancelled = await t_repo.cancel_task(task_id, reason=reason)
            if cancelled is None:
                raise WorkflowNotFoundError(f"Task '{task_id}' not found")
            await CampaignRepository(db).sync_lead_from_task(cancelled)
            await db.commit()
            wf_span.update(output={"task_status": cancelled.status})
            emit_score(
                "hitl_decision",
                "CANCELLED",
                trace_id=trace_id,
                data_type="CATEGORICAL",
                comment=reason,
            )
            return cancelled


async def sweep_expired_workflow_leases(db: Optional[AsyncSession] = None) -> dict[str, Any]:
    """
    Sweep RUNNING tasks whose lease_expires_at < now().
    When `db` is None (e.g., startup lifespan), opens a short-lived session via get_session_factory().
    """
    if db is not None:
        t_repo = TaskRepository(db)
        summary = await t_repo.expire_stale_leases()
        await db.commit()
        return summary

    factory = get_session_factory()
    async with factory() as session:
        t_repo = TaskRepository(session)
        summary = await t_repo.expire_stale_leases()
        await session.commit()
        log.info(
            f"Startup lease sweep completed: interrupted={len(summary['interrupted_task_ids'])}, "
            f"unknown_flagged={summary['unknown_tools_flagged']}"
        )
        return summary
