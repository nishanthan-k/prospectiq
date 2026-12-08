"""Operational visibility endpoints: Prometheus `/metrics`, `/api/ops/status`, and `/api/ops/alerts`."""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthPrincipal, get_current_principal, require_role
from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit
from app.db.models import Session, Task, ToolExecution
from app.db.session import get_db, get_session_factory
from app.observability.alerts import get_alert_dispatcher
from app.observability.metrics import (
    render_prometheus_metrics,
    set_workflow_backlog_gauges,
)

router = APIRouter(tags=["Ops"])

_bearer_scheme = HTTPBearer(auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_metrics_auth(
    request: Request,
    bearer: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    x_api_key: Optional[str] = Depends(_api_key_header),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Authenticate Prometheus `/metrics` scrapes:
    - When `METRICS_TOKEN` is set, validates Bearer token strictly without touching the DB
      so scraping succeeds even during PostgreSQL outages.
    - Otherwise, falls back to admin authentication when `AUTH_ENABLED=true`.
    """
    if settings.metrics_token:
        presented = bearer.credentials.strip() if bearer and bearer.credentials else ""
        if presented and hmac.compare_digest(presented, settings.metrics_token):
            return
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing metrics bearer token.",
        )

    if not settings.auth_enabled:
        return

    factory = get_session_factory()
    async with factory() as db_session:
        principal = await get_current_principal(
            request=request,
            x_api_key=x_api_key,
            bearer=bearer,
            db=db_session,
            settings=settings,
        )
    if principal.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions: requires role 'admin'.",
        )


@router.get("/metrics", dependencies=[Depends(require_metrics_auth)])
async def prometheus_metrics() -> Response:
    """Expose Prometheus scrape endpoint."""
    payload, content_type = render_prometheus_metrics()
    return Response(content=payload, media_type=content_type)


@router.get(
    "/api/ops/status",
    dependencies=[rate_limit("ops_status", tier="standard")],
)
async def get_ops_status(
    _principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Return runtime health, workflow backlog counts, SLA breaches, and alert summary."""
    now = datetime.now(timezone.utc)
    sla_cutoff = now - timedelta(seconds=settings.approval_sla_seconds)

    pending_count = int(
        (
            await db.scalar(
                select(func.count(ToolExecution.id))
                .join(Task, Task.id == ToolExecution.task_id)
                .join(Session, Session.id == Task.session_id)
                .where(
                    Session.is_deleted.is_(False),
                    Task.status == "WAITING_FOR_APPROVAL",
                    ToolExecution.approval_status == "PENDING",
                )
            )
        )
        or 0
    )

    stale_approvals = int(
        (
            await db.scalar(
                select(func.count(ToolExecution.id))
                .join(Task, Task.id == ToolExecution.task_id)
                .join(Session, Session.id == Task.session_id)
                .where(
                    Session.is_deleted.is_(False),
                    Task.status == "WAITING_FOR_APPROVAL",
                    ToolExecution.approval_status == "PENDING",
                    ToolExecution.created_at <= sla_cutoff,
                )
            )
        )
        or 0
    )

    unknown_tools = int(
        (
            await db.scalar(
                select(func.count(ToolExecution.id))
                .join(Task, Task.id == ToolExecution.task_id)
                .join(Session, Session.id == Task.session_id)
                .where(
                    Session.is_deleted.is_(False),
                    ToolExecution.is_idempotent.is_(False),
                    ToolExecution.status == "UNKNOWN",
                )
            )
        )
        or 0
    )

    interrupted_tasks = int(
        (
            await db.scalar(
                select(func.count(Task.id))
                .join(Session, Session.id == Task.session_id)
                .where(
                    Session.is_deleted.is_(False),
                    Task.status == "INTERRUPTED",
                )
            )
        )
        or 0
    )

    expired_leases = int(
        (
            await db.scalar(
                select(func.count(Task.id))
                .join(Session, Session.id == Task.session_id)
                .where(
                    Session.is_deleted.is_(False),
                    Task.status == "RUNNING",
                    Task.lease_expires_at.is_not(None),
                    Task.lease_expires_at <= now,
                )
            )
        )
        or 0
    )

    set_workflow_backlog_gauges(
        pending_approvals=pending_count,
        unknown_tools=unknown_tools,
    )

    dispatcher = get_alert_dispatcher()
    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return {
        "environment": settings.environment,
        "auth_enabled": settings.auth_enabled,
        "db_connected": db_ok,
        "backlog": {
            "pending_approvals": pending_count,
            "stale_pending_approvals": stale_approvals,
            "unknown_non_idempotent_tools": unknown_tools,
            "interrupted_tasks": interrupted_tasks,
            "expired_leases": expired_leases,
        },
        "recent_alerts_count": len(dispatcher.list_recent(limit=200)),
        "checked_at": now.isoformat(),
    }


@router.get(
    "/api/ops/alerts",
    dependencies=[rate_limit("ops_alerts", tier="standard")],
)
async def get_ops_alerts(
    limit: int = Query(default=50, ge=1, le=200),
    severity: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    _principal: AuthPrincipal = Depends(require_role("admin")),
) -> list[dict[str, Any]]:
    """Return recent operational alert events filtered optionally by severity or category."""
    return get_alert_dispatcher().list_recent(
        limit=limit,
        severity=severity,
        category=category,
    )
