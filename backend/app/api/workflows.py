from datetime import datetime
from typing import Any, Literal, NoReturn, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.models import AgentRunResponse
from app.agent.workflows import (
    WorkflowNotFoundError,
    approve_tool_execution,
    cancel_workflow_task,
    reconcile_unknown_tool,
    reject_tool_execution,
    resume_interrupted_task,
    sweep_expired_workflow_leases,
)
from app.api.tasks import TaskResponse, to_task_response
from app.core.auth import AuthPrincipal, require_role, scoped_tenant_for
from app.core.rate_limit import rate_limit
from app.db import TaskConflictError, TaskRepository, TaskStep, get_db

router = APIRouter(tags=["workflows"])


class ApprovalRequest(BaseModel):
    """Payload to approve (and optionally revise) a paused write tool invocation."""

    tool_execution_id: str = Field(..., min_length=1)
    reviewer: Optional[str] = Field(default=None, max_length=255)
    reason: Optional[str] = Field(default=None, max_length=1000)
    modified_arguments: Optional[dict[str, Any]] = None
    worker_id: Optional[str] = Field(default=None, max_length=255)


class RejectRequest(BaseModel):
    """Payload to reject a paused write tool invocation."""

    tool_execution_id: str = Field(..., min_length=1)
    reviewer: Optional[str] = Field(default=None, max_length=255)
    reason: str = Field(default="Rejected by reviewer", min_length=1, max_length=1000)
    worker_id: Optional[str] = Field(default=None, max_length=255)


class ResumeRequest(BaseModel):
    """Optional payload when manually resuming an interrupted workflow task."""

    worker_id: Optional[str] = Field(default=None, max_length=255)


class ReconcileUnknownRequest(BaseModel):
    """Manual operator resolution for an UNKNOWN non-idempotent tool execution."""

    tool_execution_id: str = Field(..., min_length=1)
    outcome: Literal["CONFIRMED_SUCCEEDED", "CONFIRMED_NOT_EXECUTED"]
    reviewer: Optional[str] = Field(default=None, max_length=255)
    note: str = Field(..., min_length=1, max_length=1000)
    external_id: Optional[str] = Field(default=None, max_length=255)
    worker_id: Optional[str] = Field(default=None, max_length=255)


class CancelRequest(BaseModel):
    """Optional cancellation metadata for a paused or interrupted workflow task."""

    reason: Optional[str] = Field(default=None, max_length=1000)


class PendingApprovalDetailResponse(BaseModel):
    """Detailed view of a tool execution awaiting human review."""

    tool_execution_id: str
    task_id: str
    session_id: str
    session_title: str
    company_name: Optional[str] = None
    task_goal: str
    tool_name: str
    tool_call_id: str
    input_arguments: dict[str, Any]
    permission_level: str
    approval_status: str
    step_index: Optional[int] = None
    created_at: datetime


class ReconcileToolResponse(BaseModel):
    """Result of reconciling an UNKNOWN non-idempotent tool execution."""

    task_id: str
    tool_execution_id: str
    tool_status: str
    task_status: str
    eligible_for_resume: bool


class LeaseSweepResponse(BaseModel):
    """Summary returned after sweeping expired worker leases."""

    interrupted_task_ids: list[str]
    unknown_tools_flagged: int
    swept_at: datetime


def _handle_workflow_error(exc: Exception) -> NoReturn:
    if isinstance(exc, WorkflowNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, TaskConflictError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, ValidationError):
        raise HTTPException(status_code=422, detail=jsonable_encoder(exc.errors())) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise exc


@router.get(
    "/approvals/pending",
    response_model=list[PendingApprovalDetailResponse],
    dependencies=[rate_limit("approvals_pending", tier="standard")],
)
async def list_pending_approvals(
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: AuthPrincipal = Depends(require_role("viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[PendingApprovalDetailResponse]:
    """List pending HITL tool approvals joined with active task and session context."""
    repo = TaskRepository(db)
    rows = await repo.list_all_pending_approvals(
        session_id=session_id,
        tenant_id=scoped_tenant_for(principal),
        limit=limit,
        offset=offset,
    )

    step_ids = {ex.step_id for ex, _, _ in rows if ex.step_id is not None}
    step_index_by_id: dict[str, int] = {}
    if step_ids:
        step_rows = (
            await db.execute(
                select(TaskStep.id, TaskStep.step_index).where(TaskStep.id.in_(step_ids))
            )
        ).all()
        step_index_by_id = {sid: idx for sid, idx in step_rows}

    return [
        PendingApprovalDetailResponse(
            tool_execution_id=ex.id,
            task_id=task.id,
            session_id=sess.id,
            session_title=sess.title,
            company_name=sess.company_name,
            task_goal=task.goal,
            tool_name=ex.tool_name,
            tool_call_id=ex.tool_call_id,
            input_arguments=ex.input_arguments,
            permission_level=ex.permission_level,
            approval_status=ex.approval_status,
            step_index=step_index_by_id.get(ex.step_id) if ex.step_id else None,
            created_at=ex.created_at,
        )
        for ex, task, sess in rows
    ]


@router.post(
    "/tasks/{task_id}/approve",
    response_model=AgentRunResponse,
    dependencies=[rate_limit("task_approve", tier="standard")],
)
async def approve_task_tool(
    task_id: str,
    request: ApprovalRequest,
    principal: AuthPrincipal = Depends(require_role("reviewer")),
    db: AsyncSession = Depends(get_db),
) -> AgentRunResponse:
    """Approve a pending tool call, execute it idempotently, commit, and resume the workflow."""
    authoritative_reviewer = request.reviewer if principal.is_anonymous else principal.principal_id
    try:
        return await approve_tool_execution(
            db=db,
            task_id=task_id,
            tool_execution_id=request.tool_execution_id,
            reviewer=authoritative_reviewer,
            reason=request.reason,
            modified_arguments=request.modified_arguments,
            worker_id=request.worker_id,
            tenant_id=scoped_tenant_for(principal),
        )
    except (WorkflowNotFoundError, TaskConflictError, ValidationError, ValueError) as exc:
        _handle_workflow_error(exc)


@router.post(
    "/tasks/{task_id}/reject",
    response_model=AgentRunResponse,
    dependencies=[rate_limit("task_reject", tier="standard")],
)
async def reject_task_tool(
    task_id: str,
    request: RejectRequest,
    principal: AuthPrincipal = Depends(require_role("reviewer")),
    db: AsyncSession = Depends(get_db),
) -> AgentRunResponse:
    """Reject a pending tool call, record the decision, and resume the workflow so the agent adapts."""
    authoritative_reviewer = request.reviewer if principal.is_anonymous else principal.principal_id
    try:
        return await reject_tool_execution(
            db=db,
            task_id=task_id,
            tool_execution_id=request.tool_execution_id,
            reviewer=authoritative_reviewer,
            reason=request.reason,
            worker_id=request.worker_id,
            tenant_id=scoped_tenant_for(principal),
        )
    except (WorkflowNotFoundError, TaskConflictError, ValidationError, ValueError) as exc:
        _handle_workflow_error(exc)


@router.post(
    "/tasks/{task_id}/resume",
    response_model=AgentRunResponse,
    dependencies=[rate_limit("task_resume", tier="standard")],
)
async def resume_task(
    task_id: str,
    request: Optional[ResumeRequest] = Body(default=None),
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> AgentRunResponse:
    """Claim an INTERRUPTED (or lease-expired RUNNING) workflow task and resume execution."""
    try:
        return await resume_interrupted_task(
            db=db,
            task_id=task_id,
            worker_id=request.worker_id if request else None,
            tenant_id=scoped_tenant_for(principal),
        )
    except (WorkflowNotFoundError, TaskConflictError, ValidationError, ValueError) as exc:
        _handle_workflow_error(exc)


@router.post(
    "/tasks/{task_id}/reconcile",
    response_model=ReconcileToolResponse,
    dependencies=[rate_limit("task_reconcile", tier="standard")],
)
async def reconcile_task_tool(
    task_id: str,
    request: ReconcileUnknownRequest,
    principal: AuthPrincipal = Depends(require_role("reviewer")),
    db: AsyncSession = Depends(get_db),
) -> ReconcileToolResponse:
    """Resolve an UNKNOWN non-idempotent tool execution so the task can be resumed safely."""
    authoritative_reviewer = request.reviewer if principal.is_anonymous else principal.principal_id
    try:
        summary = await reconcile_unknown_tool(
            db=db,
            task_id=task_id,
            tool_execution_id=request.tool_execution_id,
            outcome=request.outcome,
            reviewer=authoritative_reviewer,
            note=request.note,
            external_id=request.external_id,
            worker_id=request.worker_id,
            tenant_id=scoped_tenant_for(principal),
        )
        return ReconcileToolResponse(**summary)
    except (WorkflowNotFoundError, TaskConflictError, ValidationError, ValueError) as exc:
        _handle_workflow_error(exc)


@router.post(
    "/tasks/{task_id}/cancel",
    response_model=TaskResponse,
    dependencies=[rate_limit("task_cancel", tier="standard")],
)
async def cancel_task(
    task_id: str,
    request: Optional[CancelRequest] = Body(default=None),
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> TaskResponse:
    """Cancel a WAITING_FOR_APPROVAL or INTERRUPTED workflow task."""
    try:
        cancelled = await cancel_workflow_task(
            db=db,
            task_id=task_id,
            reason=request.reason if request else None,
            tenant_id=scoped_tenant_for(principal),
        )
        return to_task_response(cancelled)
    except (WorkflowNotFoundError, TaskConflictError, ValidationError, ValueError) as exc:
        _handle_workflow_error(exc)


@router.post(
    "/workflows/sweep-leases",
    response_model=LeaseSweepResponse,
    dependencies=[rate_limit("workflow_sweep", tier="standard")],
)
async def sweep_workflow_leases(
    _principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> LeaseSweepResponse:
    """Sweep RUNNING tasks with expired leases to INTERRUPTED and flag orphaned write tools."""
    summary = await sweep_expired_workflow_leases(db=db)
    return LeaseSweepResponse(**summary)
