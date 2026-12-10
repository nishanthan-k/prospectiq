"""Tenant-scoped Ideal Customer Profile (ICP) endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools.definitions import DEFAULT_PLATFORM_ICP_CRITERIA
from app.core.auth import AuthPrincipal, require_role, scoped_tenant_for
from app.core.rate_limit import rate_limit
from app.db import IcpProfileRepository, get_db

router = APIRouter(prefix="/icp-profiles", tags=["icp-profiles"])


class IcpProfileCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    criteria: list[str] = Field(..., min_length=1, max_length=25)
    value_proposition: Optional[str] = Field(default=None, max_length=2000)
    default_outreach_tone: Literal[
        "consultative", "executive", "direct", "technical", "friendly"
    ] = "consultative"

    @field_validator("name")
    @classmethod
    def validate_name_non_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("ICP profile name cannot be empty")
        return cleaned

    @field_validator("criteria")
    @classmethod
    def validate_criteria_non_blank(cls, v: list[str]) -> list[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError("criteria must contain at least one non-empty qualification rule")
        return cleaned


class IcpProfileResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    description: Optional[str] = None
    criteria: list[str]
    value_proposition: Optional[str] = None
    default_outreach_tone: str
    created_by: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class IcpDefaultsResponse(BaseModel):
    criteria: list[str]
    default_outreach_tone: str = "consultative"


@router.get(
    "/defaults",
    response_model=IcpDefaultsResponse,
    dependencies=[rate_limit("icp_defaults", tier="standard")],
)
async def get_default_icp(
    _principal: AuthPrincipal = Depends(require_role("viewer")),
) -> IcpDefaultsResponse:
    """Return built-in platform ICP criteria used when no custom profile is chosen."""
    return IcpDefaultsResponse(criteria=list(DEFAULT_PLATFORM_ICP_CRITERIA))


@router.post(
    "",
    response_model=IcpProfileResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[rate_limit("icp_create", tier="standard")],
)
async def create_icp_profile(
    request: IcpProfileCreateRequest,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> IcpProfileResponse:
    """Create a custom tenant-scoped ICP profile."""
    repo = IcpProfileRepository(db)
    try:
        row = await repo.create_profile(
            name=request.name,
            description=request.description,
            criteria=request.criteria,
            value_proposition=request.value_proposition,
            default_outreach_tone=request.default_outreach_tone,
            tenant_id=principal.tenant_id,
            created_by=principal.principal_id,
        )
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=409,
            detail=f"ICP profile '{request.name}' already exists for this tenant",
        ) from exc

    return IcpProfileResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        name=row.name,
        description=row.description,
        criteria=list(row.criteria),
        value_proposition=row.value_proposition,
        default_outreach_tone=row.default_outreach_tone,
        created_by=row.created_by,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get(
    "",
    response_model=list[IcpProfileResponse],
    dependencies=[rate_limit("icp_list", tier="standard")],
)
async def list_icp_profiles(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: AuthPrincipal = Depends(require_role("viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[IcpProfileResponse]:
    """List ICP profiles belonging to the caller's tenant."""
    repo = IcpProfileRepository(db)
    rows = await repo.list_profiles(
        tenant_id=scoped_tenant_for(principal),
        limit=limit,
        offset=offset,
    )
    return [
        IcpProfileResponse(
            id=r.id,
            tenant_id=r.tenant_id,
            name=r.name,
            description=r.description,
            criteria=list(r.criteria),
            value_proposition=r.value_proposition,
            default_outreach_tone=r.default_outreach_tone,
            created_by=r.created_by,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in rows
    ]


@router.delete(
    "/{profile_id}",
    dependencies=[rate_limit("icp_delete", tier="standard")],
)
async def delete_icp_profile(
    profile_id: str,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    """Delete a custom ICP profile owned by the caller's tenant."""
    repo = IcpProfileRepository(db)
    deleted = await repo.delete_profile(profile_id, tenant_id=scoped_tenant_for(principal))
    if not deleted:
        raise HTTPException(status_code=404, detail=f"ICP profile '{profile_id}' not found")
    return {"status": "deleted", "profile_id": profile_id}
