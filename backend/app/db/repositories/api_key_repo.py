from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ApiKey

_TOUCH_DEBOUNCE = timedelta(seconds=60)


class ApiKeyRepository:
    """Repository for persisted API keys with SHA-256 hash lookup and debounced usage timestamps."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_key(
        self,
        *,
        name: str,
        key_prefix: str,
        key_hash: str,
        principal_id: str,
        role: str,
        tenant_id: str = "default",
        expires_at: Optional[datetime] = None,
    ) -> ApiKey:
        row = ApiKey(
            name=name.strip(),
            key_prefix=key_prefix,
            key_hash=key_hash,
            principal_id=principal_id.strip(),
            role=role,
            tenant_id=tenant_id.strip() or "default",
            is_active=True,
            expires_at=expires_at,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def get_by_hash(self, key_hash: str) -> Optional[ApiKey]:
        stmt = select(ApiKey).where(ApiKey.key_hash == key_hash)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_by_id(self, key_id: str) -> Optional[ApiKey]:
        stmt = select(ApiKey).where(ApiKey.id == key_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_keys(
        self, tenant_id: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> list[ApiKey]:
        stmt = select(ApiKey)
        if tenant_id is not None:
            stmt = stmt.where(ApiKey.tenant_id == tenant_id)
        stmt = stmt.order_by(ApiKey.created_at.desc()).limit(limit).offset(offset)
        return list((await self.db.execute(stmt)).scalars().all())

    async def revoke_key(self, key_id: str) -> bool:
        row = await self.get_by_id(key_id)
        if row is None:
            return False
        row.is_active = False
        await self.db.flush()
        return True

    async def touch_last_used(self, row: ApiKey, now: Optional[datetime] = None) -> bool:
        """Persist `last_used_at` at most once every 60 seconds to avoid read-path write amplification."""
        ts = now or datetime.now(timezone.utc)
        last = row.last_used_at
        if last is not None:
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            if (ts - last) < _TOUCH_DEBOUNCE:
                return False
        row.last_used_at = ts
        await self.db.flush()
        return True
