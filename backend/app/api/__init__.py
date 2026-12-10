"""API routers package."""

from app.api.auth import router as auth_router
from app.api.campaigns import router as campaigns_router
from app.api.health import router as health_router
from app.api.icp import router as icp_router
from app.api.ops import router as ops_router
from app.api.outreach import router as outreach_router
from app.api.sessions import router as sessions_router
from app.api.tasks import router as tasks_router
from app.api.workflows import router as workflows_router

__all__ = [
    "auth_router",
    "campaigns_router",
    "health_router",
    "icp_router",
    "ops_router",
    "outreach_router",
    "sessions_router",
    "tasks_router",
    "workflows_router",
]
