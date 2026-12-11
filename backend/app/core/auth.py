"""Authentication, RBAC, and tenant isolation primitives for Level 7."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Optional

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import ApiKeyBootstrapConfig, Settings, get_settings
from app.core.rate_limit import record_security_event
from app.db.repositories.api_key_repo import ApiKeyRepository
from app.db.session import get_db

ROLE_LEVELS: dict[str, int] = {
    "viewer": 1,
    "operator": 2,
    "reviewer": 3,
    "admin": 4,
}

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)
_EPHEMERAL_DEV_JWT_SECRET = secrets.token_urlsafe(32)


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted stdlib scrypt (`scrypt$<salt_hex>$<hash_hex>`)."""
    salt = os.urandom(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a salted scrypt digest in constant time."""
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
    except ValueError:
        return False
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)
    return hmac.compare_digest(actual, expected)


def get_effective_jwt_secret(settings: Settings) -> str:
    """Return configured JWT secret or process-local dev secret in non-prod environments."""
    configured = settings.jwt_secret_key.strip()
    if configured:
        return configured
    if settings.environment in ("development", "test"):
        return _EPHEMERAL_DEV_JWT_SECRET
    return ""


def create_access_token(
    *,
    username: str,
    role: str,
    tenant_id: str,
    settings: Settings,
) -> tuple[str, int]:
    """Mint a signed HS256 JWT matching `_verify_jwt_token` expectations."""
    secret = get_effective_jwt_secret(settings)
    if not secret:
        raise ValueError("JWT signing requires JWT_SECRET_KEY in staging/production")
    now = datetime.now(timezone.utc)
    expires_seconds = settings.jwt_expire_minutes * 60
    payload: dict[str, object] = {
        "sub": username,
        "role": role,
        "tenant_id": tenant_id or "default",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=expires_seconds)).timestamp()),
    }
    if settings.jwt_issuer:
        payload["iss"] = settings.jwt_issuer
    if settings.jwt_audience:
        payload["aud"] = settings.jwt_audience
    token = jwt.encode(payload, secret, algorithm="HS256")
    return token, expires_seconds


@dataclass(frozen=True, slots=True)
class AuthPrincipal:
    """Authenticated caller identity resolved from API key, JWT, or dev bypass."""

    principal_id: str
    role: str
    tenant_id: str = "default"
    auth_method: str = "api_key"
    key_id: Optional[str] = None
    is_anonymous: bool = False


def hash_api_key(raw_key: str) -> str:
    """Return lowercase SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a new `(raw_key, key_prefix, key_hash)` triple."""
    raw_key = f"piq_{secrets.token_urlsafe(32)}"
    return raw_key, raw_key[:12], hash_api_key(raw_key)


def scoped_tenant_for(principal: AuthPrincipal) -> Optional[str]:
    """Return the tenant filter for queries (`None` only when auth is disabled)."""
    if principal.is_anonymous:
        return None
    return principal.tenant_id


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _match_bootstrap_key(
    presented_hash: str,
    bootstrap_keys: list[ApiKeyBootstrapConfig],
) -> Optional[AuthPrincipal]:
    matched: Optional[ApiKeyBootstrapConfig] = None
    for cfg in bootstrap_keys:
        if not cfg.key:
            continue
        candidate_hash = hash_api_key(cfg.key)
        if hmac.compare_digest(presented_hash, candidate_hash):
            matched = cfg
    if matched is None:
        return None
    role = matched.role if matched.role in ROLE_LEVELS else "viewer"
    return AuthPrincipal(
        principal_id=matched.principal_id,
        role=role,
        tenant_id=matched.tenant_id or "default",
        auth_method="bootstrap_key",
    )


def _verify_jwt_token(token: str, settings: Settings) -> Optional[AuthPrincipal]:
    alg = settings.jwt_algorithm
    if alg.startswith(("RS", "ES", "PS")):
        verify_key = settings.jwt_public_key
    else:
        verify_key = get_effective_jwt_secret(settings)

    if not verify_key:
        return None

    decode_kwargs: dict[str, object] = {
        "algorithms": [alg],
        "options": {"require": ["exp", "sub"]},
    }
    if settings.jwt_issuer:
        decode_kwargs["issuer"] = settings.jwt_issuer
    if settings.jwt_audience:
        decode_kwargs["audience"] = settings.jwt_audience

    try:
        payload = jwt.decode(token, verify_key, **decode_kwargs)  # type: ignore[arg-type]
    except jwt.PyJWTError:
        return None

    sub = payload.get("sub")
    if not sub:
        return None
    role = str(payload.get("role", "viewer"))
    if role not in ROLE_LEVELS:
        return None
    tenant_id = str(payload.get("tenant_id", "default") or "default")
    return AuthPrincipal(
        principal_id=str(sub),
        role=role,
        tenant_id=tenant_id,
        auth_method="jwt",
    )


async def get_current_principal(
    request: Request,
    x_api_key: Optional[str] = Depends(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthPrincipal:
    """Resolve and authenticate the caller from `X-API-Key`, Bearer JWT, or dev bypass."""
    if not settings.auth_enabled:
        principal = AuthPrincipal(
            principal_id="anonymous",
            role="admin",
            tenant_id="default",
            auth_method="disabled",
            is_anonymous=True,
        )
        request.state.principal = principal
        return principal

    if x_api_key:
        presented_hash = hash_api_key(x_api_key.strip())
        bootstrap_principal = _match_bootstrap_key(
            presented_hash,
            settings.prospectiq_api_keys,
        )
        if bootstrap_principal is not None:
            request.state.principal = bootstrap_principal
            return bootstrap_principal

        repo = ApiKeyRepository(db)
        row = await repo.get_by_hash(presented_hash)
        if row is not None and row.is_active:
            now = datetime.now(timezone.utc)
            if row.expires_at is None or _normalize_utc(row.expires_at) > now:
                role = row.role if row.role in ROLE_LEVELS else "viewer"
                await repo.touch_last_used(row, now=now)
                principal = AuthPrincipal(
                    principal_id=row.principal_id,
                    role=role,
                    tenant_id=row.tenant_id or "default",
                    auth_method="api_key",
                    key_id=row.id,
                )
                request.state.principal = principal
                return principal

        record_security_event(request, status.HTTP_401_UNAUTHORIZED)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API key.",
        )

    if bearer and bearer.scheme.lower() == "bearer" and bearer.credentials:
        jwt_principal = _verify_jwt_token(bearer.credentials.strip(), settings)
        if jwt_principal is not None:
            request.state.principal = jwt_principal
            return jwt_principal

        record_security_event(request, status.HTTP_401_UNAUTHORIZED)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired bearer token.",
        )

    record_security_event(request, status.HTTP_401_UNAUTHORIZED)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication credentials were not provided.",
    )


def require_role(minimum_role: str) -> Callable[..., Awaitable[AuthPrincipal]]:
    """Return a FastAPI dependency enforcing `minimum_role` (`viewer < operator < reviewer < admin`)."""
    if minimum_role not in ROLE_LEVELS:
        raise ValueError(f"Unknown RBAC role: {minimum_role!r}")
    required_level = ROLE_LEVELS[minimum_role]

    async def _dependency(
        request: Request,
        principal: AuthPrincipal = Depends(get_current_principal),
    ) -> AuthPrincipal:
        actual_level = ROLE_LEVELS.get(principal.role, 0)
        if actual_level < required_level:
            record_security_event(request, status.HTTP_403_FORBIDDEN)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: requires role '{minimum_role}'.",
            )
        return principal

    return _dependency
