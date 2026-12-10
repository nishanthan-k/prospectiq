import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent import (
    AgentInvestigateRequest,
    AgentInvestigateResponse,
    AgentQualifyRequest,
    AgentQualifyResponse,
    AgentRunRequest,
    AgentRunResponse,
    investigate_company,
    qualify_company,
    run_sales_agent,
    sweep_expired_workflow_leases,
)
from app.agent.async_runner import enqueue_agent_run, get_background_supervisor
from app.api import (
    auth_router,
    campaigns_router,
    health_router,
    icp_router,
    ops_router,
    outreach_router,
    sessions_router,
    tasks_router,
    workflows_router,
)
from app.core.auth import AuthPrincipal, require_role, scoped_tenant_for
from app.core.config import get_settings
from app.core.logger import log
from app.core.middleware import (
    HostGuardMiddleware,
    RequestCorrelationMiddleware,
    SecurityHeadersMiddleware,
)
from app.core.rate_limit import close_rate_limiters, rate_limit
from app.db import Session, Task, ToolExecution, close_db, get_db, get_session_factory
from app.llm import (
    LLMRequest,
    LLMTimeoutError,
    call_llm,
    close_gemini_client,
    get_gemini_client,
)
from app.observability import (
    emit_alert,
    init_langfuse,
    set_workflow_backlog_gauges,
    shutdown_alerts,
    shutdown_langfuse,
    wire_observability_hooks,
)
from app.research import ResearchRequest, ResearchResponse, conduct_research

_WATCHDOG_ADVISORY_LOCK_ID = 707001


async def run_ops_watchdog_tick(
    *,
    session_factory: Optional[async_sessionmaker[AsyncSession]] = None,
) -> dict[str, Any]:
    """
    Execute a single periodic lease-sweep and SLA/backlog watchdog pass.
    Uses `pg_try_advisory_xact_lock` on PostgreSQL so only one replica triggers alerts per interval.
    """
    cfg = get_settings()
    factory = session_factory or get_session_factory()
    async with factory() as session:
        bind = session.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            locked = await session.scalar(
                text("SELECT pg_try_advisory_xact_lock(:lock_id)"),
                {"lock_id": _WATCHDOG_ADVISORY_LOCK_ID},
            )
            if not locked:
                return {"skipped_advisory_lock": True}

        sweep_summary = await sweep_expired_workflow_leases(db=session)
        unknown_flagged = int(sweep_summary.get("unknown_tools_flagged", 0))
        if unknown_flagged > 0:
            emit_alert(
                severity="CRITICAL",
                category="unknown_tool",
                title="Orphaned non-idempotent tools flagged during lease sweep",
                message=(
                    f"Lease sweep flagged {unknown_flagged} non-idempotent tool execution(s) as UNKNOWN."
                ),
                dedupe_key="watchdog_unknown_flagged",
                details=sweep_summary,
            )

        now = datetime.now(timezone.utc)
        sla_cutoff = now - timedelta(seconds=cfg.approval_sla_seconds)

        pending_approvals = int(
            (
                await session.scalar(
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
                await session.scalar(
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
                await session.scalar(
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

        set_workflow_backlog_gauges(
            pending_approvals=pending_approvals,
            unknown_tools=unknown_tools,
        )

        if stale_approvals > 0:
            emit_alert(
                severity="WARNING",
                category="approval_sla_breached",
                title="Pending human approvals exceeded SLA",
                message=(
                    f"{stale_approvals} pending HITL approval(s) have waited longer than "
                    f"{cfg.approval_sla_seconds}s."
                ),
                dedupe_key="watchdog_stale_approvals",
                details={
                    "stale_pending_approvals": stale_approvals,
                    "pending_approvals": pending_approvals,
                    "sla_seconds": cfg.approval_sla_seconds,
                },
            )

        return {
            "skipped_advisory_lock": False,
            "interrupted_tasks": len(sweep_summary.get("interrupted_task_ids", [])),
            "unknown_tools_flagged": unknown_flagged,
            "pending_approvals": pending_approvals,
            "stale_pending_approvals": stale_approvals,
            "unknown_tools": unknown_tools,
        }


async def _ops_watchdog_loop(stop_event: asyncio.Event, interval_seconds: int) -> None:
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except asyncio.TimeoutError:
            pass
        try:
            await run_ops_watchdog_tick()
        except Exception as exc:
            log.warning(f"Periodic ops watchdog tick failed: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    wire_observability_hooks()
    init_langfuse()
    get_gemini_client()
    try:
        await sweep_expired_workflow_leases()
    except Exception as exc:
        log.warning(f"Startup lease sweep skipped (DB unavailable or uninitialized): {exc}")

    cfg = get_settings()
    stop_event = asyncio.Event()
    watchdog_task: Optional[asyncio.Task[None]] = None
    if cfg.ops_watchdog_interval_seconds > 0:
        watchdog_task = asyncio.create_task(
            _ops_watchdog_loop(stop_event, cfg.ops_watchdog_interval_seconds)
        )

    try:
        yield
    finally:
        stop_event.set()
        if watchdog_task is not None:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass
        await get_background_supervisor().shutdown()
        await close_gemini_client()
        await close_rate_limiters()
        await close_db()
        await shutdown_alerts()
        shutdown_langfuse()


api_router = APIRouter(prefix="/api")
api_router.include_router(sessions_router)
api_router.include_router(tasks_router)
api_router.include_router(workflows_router)
api_router.include_router(outreach_router)
api_router.include_router(icp_router)
api_router.include_router(campaigns_router)


@api_router.post("/chat", dependencies=[rate_limit("chat", tier="expensive")])
async def chat(
    request: LLMRequest,
    _principal: AuthPrincipal = Depends(require_role("operator")),
):
    return await call_llm(request)


@api_router.post(
    "/research",
    response_model=ResearchResponse,
    dependencies=[rate_limit("research", tier="expensive")],
)
async def research(
    request: ResearchRequest,
    _principal: AuthPrincipal = Depends(require_role("operator")),
):
    return await conduct_research(request)


@api_router.post(
    "/agent/investigate",
    response_model=AgentInvestigateResponse,
    dependencies=[rate_limit("agent_investigate", tier="expensive")],
)
async def agent_investigate(
    request: AgentInvestigateRequest,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await investigate_company(
            request,
            db=db,
            tenant_id=scoped_tenant_for(principal),
            create_tenant_id=principal.tenant_id,
            created_by=principal.principal_id,
            user_id=principal.principal_id,
        )
    except ValueError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post(
    "/agent/qualify",
    response_model=AgentQualifyResponse,
    dependencies=[rate_limit("agent_qualify", tier="expensive")],
)
async def agent_qualify(
    request: AgentQualifyRequest,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await qualify_company(
            request,
            db=db,
            tenant_id=scoped_tenant_for(principal),
            create_tenant_id=principal.tenant_id,
            created_by=principal.principal_id,
            user_id=principal.principal_id,
        )
    except ValueError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post(
    "/agent/run",
    response_model=AgentRunResponse,
    dependencies=[rate_limit("agent_run", tier="expensive")],
)
async def agent_run(
    request: AgentRunRequest,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await run_sales_agent(
            request,
            db=db,
            tenant_id=scoped_tenant_for(principal),
            create_tenant_id=principal.tenant_id,
            created_by=principal.principal_id,
            user_id=principal.principal_id,
        )
    except ValueError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post(
    "/agent/run-async",
    status_code=202,
    dependencies=[rate_limit("agent_run_async", tier="expensive")],
)
async def agent_run_async(
    request: AgentRunRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    """Queue an autonomous sales agent run in the background and return `{task_id, session_id}`."""
    try:
        return await enqueue_agent_run(
            request=request,
            db=db,
            fastapi_app=http_request.app,
            tenant_id=scoped_tenant_for(principal),
            create_tenant_id=principal.tenant_id,
            created_by=principal.principal_id,
            user_id=principal.principal_id,
        )
    except ValueError as exc:
        if "not found" in str(exc).lower():
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application from dynamic settings."""
    cfg = get_settings()
    wire_observability_hooks()
    docs_url = "/docs" if cfg.docs_enabled else None
    redoc_url = "/redoc" if cfg.docs_enabled else None
    openapi_url = "/openapi.json" if cfg.docs_enabled else None

    application = FastAPI(
        title="ProspectIQ",
        description="AI Sales Intelligence & Outreach Agent API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )

    @application.exception_handler(LLMTimeoutError)
    async def llm_timeout_handler(_request: Request, exc: LLMTimeoutError) -> JSONResponse:
        return JSONResponse(status_code=504, content={"detail": str(exc)})

    @application.exception_handler(SQLAlchemyError)
    async def sqlalchemy_error_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        log.error(f"[{req_id}] Database error handled cleanly: {exc}")
        return JSONResponse(
            status_code=503,
            content={"detail": "Database service unavailable", "request_id": req_id},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        log.exception(f"[{req_id}] Unhandled server exception: {exc}")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": req_id},
        )

    application.include_router(health_router)
    application.include_router(auth_router)
    application.include_router(ops_router)
    application.include_router(api_router)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_allowed_origins,
        allow_credentials=cfg.cors_allow_credentials,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-Id"],
    )
    application.add_middleware(HostGuardMiddleware)
    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(RequestCorrelationMiddleware)

    return application


settings = get_settings()
app = create_app()


if __name__ == "__main__":
    log.info(f"Starting server on {settings.host}:{settings.port}")
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
