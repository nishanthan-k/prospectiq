"""Authentication and API-key management endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import (
    AuthPrincipal,
    create_access_token,
    generate_api_key,
    get_current_principal,
    hash_password,
    require_role,
    verify_password,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit, record_security_event
from app.core.roles import UserRole
from app.db.models import User
from app.db.repositories.api_key_repo import ApiKeyRepository
from app.db.repositories.user_repo import UserRepository
from app.db.session import get_db

router = APIRouter(prefix="/api/auth", tags=["Auth"])

_DUMMY_SCRYPT_HASH = hash_password("prospectiq-timing-dummy-secret")


class WhoAmIResponse(BaseModel):
    principal_id: str
    role: UserRole
    tenant_id: str
    auth_method: str
    key_id: Optional[str] = None
    auth_enabled: bool


class CreateApiKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    principal_id: str = Field(..., min_length=1, max_length=120)
    role: UserRole = UserRole.OPERATOR
    tenant_id: Optional[str] = Field(default=None, min_length=1, max_length=120)
    expires_at: Optional[datetime] = None


class ApiKeySummary(BaseModel):
    id: str
    name: str
    key_prefix: str
    principal_id: str
    role: UserRole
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


class BootstrapStatusResponse(BaseModel):
    has_users: bool
    auth_enabled: bool


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def normalize_username(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("username cannot be empty")
        return cleaned


class BootstrapAdminRequest(LoginRequest):
    password: str = Field(..., min_length=8, max_length=256)
    email: Optional[str] = Field(default=None, max_length=320)


class CreateUserRequest(LoginRequest):
    password: str = Field(..., min_length=8, max_length=256)
    email: Optional[str] = Field(default=None, max_length=320)
    role: UserRole = UserRole.OPERATOR
    tenant_id: Optional[str] = Field(default=None, min_length=1, max_length=120)


class UpdateUserRequest(BaseModel):
    role: Optional[UserRole] = None
    is_active: Optional[bool] = None
    password: Optional[str] = Field(default=None, min_length=8, max_length=256)


class UserSummary(BaseModel):
    id: str
    username: str
    email: Optional[str] = None
    role: UserRole
    tenant_id: str
    is_active: bool
    last_login_at: Optional[datetime] = None
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    principal: WhoAmIResponse


def _to_user_summary(row: User) -> UserSummary:
    return UserSummary(
        id=row.id,
        username=row.username,
        email=row.email,
        role=UserRole(row.role),
        tenant_id=row.tenant_id,
        is_active=row.is_active,
        last_login_at=row.last_login_at,
        created_at=row.created_at,
    )


def _build_token_response(row: User, settings: Settings) -> TokenResponse:
    token, expires_in = create_access_token(
        username=row.username,
        role=row.role,
        tenant_id=row.tenant_id,
        settings=settings,
    )
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        principal=WhoAmIResponse(
            principal_id=row.username,
            role=UserRole(row.role),
            tenant_id=row.tenant_id,
            auth_method="jwt",
            auth_enabled=settings.auth_enabled,
        ),
    )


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
        role=UserRole(principal.role),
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
        role=UserRole(row.role),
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
            role=UserRole(row.role),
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


@router.get("/bootstrap-status", response_model=BootstrapStatusResponse)
async def get_bootstrap_status(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> BootstrapStatusResponse:
    """Report whether at least one dashboard user exists cleanly before sign-in."""
    has_users = (await UserRepository(db).count_users()) > 0
    return BootstrapStatusResponse(has_users=has_users, auth_enabled=settings.auth_enabled)


@router.post(
    "/create-admin",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[rate_limit("auth_bootstrap", tier="standard")],
)
@router.post(
    "/bootstrap",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
    dependencies=[rate_limit("auth_bootstrap", tier="standard")],
)
async def create_initial_admin(
    body: BootstrapAdminRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Create the initial admin account via API when zero users exist yet and issue a JWT."""
    repo = UserRepository(db)
    if await repo.count_users() > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Users already exist. Ask an administrator to create an account.",
        )

    row = await repo.create_user(
        username=body.username,
        email=body.email,
        password_hash=hash_password(body.password),
        role=UserRole.ADMIN,
        tenant_id="default",
    )
    await repo.touch_last_login(row)
    await db.commit()
    return _build_token_response(row, settings)


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[rate_limit("auth_login", tier="standard")],
)
async def login_with_password(
    request: Request,
    body: LoginRequest,
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Authenticate with username & password and issue an HS256 Bearer JWT."""
    repo = UserRepository(db)
    row = await repo.get_by_username(body.username)
    if row is None:
        verify_password(body.password, _DUMMY_SCRYPT_HASH)
        record_security_event(request, status.HTTP_401_UNAUTHORIZED)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    if not row.is_active or not verify_password(body.password, row.password_hash):
        record_security_event(request, status.HTTP_401_UNAUTHORIZED)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    await repo.touch_last_login(row)
    await db.commit()
    return _build_token_response(row, settings)


@router.get(
    "/users",
    response_model=list[UserSummary],
    dependencies=[rate_limit("auth_users_list", tier="standard")],
)
async def list_users(
    principal: AuthPrincipal = Depends(require_role(UserRole.ADMIN)),
    db: AsyncSession = Depends(get_db),
) -> list[UserSummary]:
    """List dashboard user accounts (admin-only, tenant-scoped)."""
    rows = await UserRepository(db).list_users(tenant_id=_resolve_key_list_tenant(principal))
    return [_to_user_summary(row) for row in rows]


@router.post(
    "/users",
    response_model=UserSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[rate_limit("auth_users_create", tier="standard")],
)
async def create_user(
    body: CreateUserRequest,
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> UserSummary:
    """Create a dashboard user account (admin-only)."""
    target_tenant = body.tenant_id or principal.tenant_id or "default"
    if (
        not principal.is_anonymous
        and principal.tenant_id != "default"
        and target_tenant != principal.tenant_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot create users outside your own tenant.",
        )

    repo = UserRepository(db)
    try:
        row = await repo.create_user(
            username=body.username,
            email=body.email,
            password_hash=hash_password(body.password),
            role=body.role,
            tenant_id=target_tenant,
        )
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{body.username}' already exists.",
        ) from exc

    return _to_user_summary(row)


@router.patch(
    "/users/{user_id}",
    response_model=UserSummary,
    dependencies=[rate_limit("auth_users_update", tier="standard")],
)
async def update_user_access(
    user_id: str,
    body: UpdateUserRequest,
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> UserSummary:
    """Update a user's RBAC role, active status, or password (admin-only)."""
    if body.role is None and body.is_active is None and body.password is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one field (role, is_active, or password) to update.",
        )
    repo = UserRepository(db)
    row = await repo.get_by_id(user_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    scoped_tenant = _resolve_key_list_tenant(principal)
    if scoped_tenant is not None and row.tenant_id != scoped_tenant:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if row.username == principal.principal_id:
        if body.is_active is False:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot deactivate the currently logged-in user.",
            )
        if body.role is not None and body.role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot remove admin role from the currently logged-in user.",
            )

    updated = await repo.update_user(
        user_id,
        role=body.role,
        is_active=body.is_active,
        password_hash=hash_password(body.password) if body.password is not None else None,
        tenant_id=scoped_tenant,
    )
    assert updated is not None
    await db.commit()
    return _to_user_summary(updated)


@router.delete(
    "/users/{user_id}",
    response_model=RevokeApiKeyResponse,
    dependencies=[rate_limit("auth_users_deactivate", tier="standard")],
)
async def deactivate_user(
    user_id: str,
    principal: AuthPrincipal = Depends(require_role("admin")),
    db: AsyncSession = Depends(get_db),
) -> RevokeApiKeyResponse:
    """Deactivate a user account (admin-only)."""
    repo = UserRepository(db)
    row = await repo.get_by_id(user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="User not found.")
    scoped_tenant = _resolve_key_list_tenant(principal)
    if scoped_tenant is not None and row.tenant_id != scoped_tenant:
        raise HTTPException(status_code=404, detail="User not found.")
    if row.username == principal.principal_id:
        raise HTTPException(
            status_code=400, detail="Cannot deactivate the currently logged-in user."
        )
    await repo.deactivate_user(user_id, tenant_id=scoped_tenant)
    await db.commit()
    return RevokeApiKeyResponse(id=user_id, revoked=True)
