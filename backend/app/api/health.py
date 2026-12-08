import asyncio

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.logger import log
from app.db.session import check_db_connection

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Liveness probe checking only that the FastAPI process is responsive."""
    return {"status": "ok", "app": "ProspectIQ"}


@router.get("/ready")
async def readiness_check():
    """Readiness probe verifying live database connectivity with a 2s bound."""
    try:
        await asyncio.wait_for(check_db_connection(), timeout=2.0)
        return {"status": "ready", "checks": {"database": "ok"}}
    except Exception as exc:
        log.warning(f"Readiness check failed: {exc}")
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "checks": {"database": "error"}},
        )
