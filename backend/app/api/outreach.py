"""Tenant-scoped outreach dispatch audit endpoint."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthPrincipal, require_role, scoped_tenant_for
from app.core.rate_limit import rate_limit
from app.db import TaskRepository, get_db

router = APIRouter(prefix="/outreach", tags=["outreach"])


class OutreachDispatchResponse(BaseModel):
    """Persisted outbound email dispatch record with session/task metadata."""

    id: str
    task_id: str
    session_id: str
    company_name: Optional[str] = None
    tool_execution_id: str
    idempotency_key: str
    recipient_email: str
    subject: str
    body: str
    channel: str
    status: str
    provider_message_id: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    sent_at: Optional[datetime] = None


@router.get(
    "/dispatches",
    response_model=list[OutreachDispatchResponse],
    dependencies=[rate_limit("outreach_dispatches", tier="standard")],
)
async def list_outreach_dispatches(
    status: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: AuthPrincipal = Depends(require_role("viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[OutreachDispatchResponse]:
    """List outbound outreach dispatch records scoped to the caller's tenant."""
    repo = TaskRepository(db)
    rows = await repo.list_outreach_dispatches(
        tenant_id=scoped_tenant_for(principal),
        status=status,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return [
        OutreachDispatchResponse(
            id=d.id,
            task_id=d.task_id,
            session_id=s.id,
            company_name=s.company_name,
            tool_execution_id=d.tool_execution_id,
            idempotency_key=d.idempotency_key,
            recipient_email=d.recipient_email,
            subject=d.subject,
            body=d.body,
            channel=d.channel,
            status=d.status,
            provider_message_id=d.provider_message_id,
            error_message=d.error_message,
            created_at=d.created_at,
            sent_at=d.sent_at,
        )
        for d, _t, s in rows
    ]
