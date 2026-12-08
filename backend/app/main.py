from contextlib import asynccontextmanager

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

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
from app.api import (
    auth_router,
    health_router,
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
from app.core.rate_limit import rate_limit
from app.db import close_db, get_db
from app.llm import (
    LLMRequest,
    LLMTimeoutError,
    call_llm,
    close_gemini_client,
    get_gemini_client,
)
from app.observability import init_langfuse, shutdown_langfuse
from app.research import ResearchRequest, ResearchResponse, conduct_research


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_langfuse()
    get_gemini_client()
    try:
        await sweep_expired_workflow_leases()
    except Exception as exc:
        log.warning(f"Startup lease sweep skipped (DB unavailable or uninitialized): {exc}")
    yield
    await close_gemini_client()
    await close_db()
    shutdown_langfuse()


api_router = APIRouter(prefix="/api")
api_router.include_router(sessions_router)
api_router.include_router(tasks_router)
api_router.include_router(workflows_router)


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


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application from dynamic settings."""
    cfg = get_settings()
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
