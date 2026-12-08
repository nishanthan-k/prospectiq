"""Authentication and API-key management endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    AuthPrincipal,
    generate_api_key,
    get_current_principal,
    require_role,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit
from app.db.repositories.api_key_repo import ApiKeyRepository
from app.db.session import get_db

router = APIRouter(prefix="/api/auth", tags=["Auth"])


class WhoAmIResponse(BaseModel):
    principal_id: str
    role: str
    tenant_id: str
    auth_method: str
    key_id: Optional[str] = None
    auth_enabled: bool


class CreateApiKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    principal_id: str = Field(..., min_length=1, max_length=120)
    role: Literal["viewer", "operator", "reviewer", "admin"] = "operator"
    tenant_id: Optional[str] = Field(default=None, min_length=1, max_length=120)
    expires_at: Optional[datetime] = None


class ApiKeySummary(BaseModel):
    id: str
    name: str
    key_prefix: str
    principal_id: str
    role: str
    tenant_id: str
    is_active: bool
    expires_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    created_at: datetime


class CreateApiKeyResponse(ApiKeySummary):
    api_key: str


class RevokeApiKeyResponse(BaseModel):
    id: str
    revoked: bool


def _resolve_key_list_tenant(principal: AuthPrincipal) -> Optional[str]:
    if principal.is_anonymous or principal.tenant_id == "default":
        return None
    return principal.tenant_id


@router.get("/me", response_model=WhoAmIResponse)
async def get_whoami(
    principal: AuthPrincipal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
) -> WhoAmIResponse:
    """Return the authenticated caller's principal, role, and tenant."""
    return WhoAmIResponse(
        principal_id=principal.principal_id,
        role=principal.role,
        tenant_id=principal.tenant_id,
        auth_method=principal.auth_method,
        key_id=principal.key_id,
        auth_enabled=settings.auth_enabled,
    )


@router.post(
    "/keys",
    response_model=CreateApiKeyResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[rate_limit("auth_keys_create", tier="standard")],
)
async def create_api_key(
    body: CreateApiKeyRequest,
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> CreateApiKeyResponse:
    """Create a new database-backed API key (returns plaintext key once)."""
    target_tenant = body.tenant_id or principal.tenant_id or "default"
    if (
        not principal.is_anonymous
        and principal.tenant_id != "default"
        and target_tenant != principal.tenant_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot provision API keys outside your own tenant.",
        )

    raw_key, key_prefix, key_hash = generate_api_key()
    repo = ApiKeyRepository(db)
    row = await repo.create_key(
        name=body.name.strip(),
        key_prefix=key_prefix,
        key_hash=key_hash,
        principal_id=body.principal_id.strip(),
        role=body.role,
        tenant_id=target_tenant,
        expires_at=body.expires_at,
    )
    return CreateApiKeyResponse(
        id=row.id,
        name=row.name,
        key_prefix=row.key_prefix,
        principal_id=row.principal_id,
        role=row.role,
        tenant_id=row.tenant_id,
        is_active=row.is_active,
        expires_at=row.expires_at,
        last_used_at=row.last_used_at,
        created_at=row.created_at,
        api_key=raw_key,
    )


@router.get(
    "/keys",
    response_model=list[ApiKeySummary],
    dependencies=[rate_limit("auth_keys_list", tier="standard")],
)
async def list_api_keys(
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> list[ApiKeySummary]:
    """List API key metadata (hashes and plaintext keys are never returned)."""
    repo = ApiKeyRepository(db)
    rows = await repo.list_keys(tenant_id=_resolve_key_list_tenant(principal))
    return [
        ApiKeySummary(
            id=row.id,
            name=row.name,
            key_prefix=row.key_prefix,
            principal_id=row.principal_id,
            role=row.role,
            tenant_id=row.tenant_id,
            is_active=row.is_active,
            expires_at=row.expires_at,
            last_used_at=row.last_used_at,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.delete(
    "/keys/{key_id}",
    response_model=RevokeApiKeyResponse,
    dependencies=[rate_limit("auth_keys_revoke", tier="standard")],
)
async def revoke_api_key(
    key_id: str,
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> RevokeApiKeyResponse:
    """Revoke an API key by ID."""
    repo = ApiKeyRepository(db)
    row = await repo.get_by_id(key_id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        )
    scoped_tenant = _resolve_key_list_tenant(principal)
    if scoped_tenant is not None and row.tenant_id != scoped_tenant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        )
    await repo.revoke_key(key_id)
    return RevokeApiKeyResponse(id=key_id, revoked=True)
