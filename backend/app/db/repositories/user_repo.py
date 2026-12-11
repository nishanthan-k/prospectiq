"""Repository for user accounts supporting username/password authentication and RBAC."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.roles import UserRole
from app.db.models import User


class UserRepository:
    """CRUD repository for dashboard User accounts."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def count_users(self) -> int:
        val = await self.db.scalar(select(func.count(User.id)))
        return int(val or 0)

    async def create_user(
        self,
        *,
        username: str,
        password_hash: str,
        role: UserRole | str = UserRole.OPERATOR,
        tenant_id: str = "default",
        email: Optional[str] = None,
    ) -> User:
        clean_username = username.strip().lower()
        row = User(
            username=clean_username,
            email=email.strip().lower() if email and email.strip() else None,
            password_hash=password_hash,
            role=str(role),
            tenant_id=tenant_id or "default",
            is_active=True,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def get_by_username(self, username: str) -> Optional[User]:
        stmt = select(User).where(User.username == username.strip().lower())
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def get_by_id(self, user_id: str) -> Optional[User]:
        stmt = select(User).where(User.id == user_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_users(
        self,
        *,
        tenant_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[User]:
        stmt = select(User)
        if tenant_id is not None:
            stmt = stmt.where(User.tenant_id == tenant_id)
        stmt = stmt.order_by(User.created_at.desc()).limit(limit).offset(offset)
        return list((await self.db.execute(stmt)).scalars().all())

    async def touch_last_login(self, row: User, now: Optional[datetime] = None) -> None:
        row.last_login_at = now or datetime.now(timezone.utc)
        await self.db.flush()

    async def update_user(
        self,
        user_id: str,
        *,
        role: Optional[UserRole | str] = None,
        is_active: Optional[bool] = None,
        password_hash: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Optional[User]:
        row = await self.get_by_id(user_id)
        if row is None:
            return None
        if tenant_id is not None and row.tenant_id != tenant_id:
            return None
        if role is not None:
            row.role = str(role)
        if is_active is not None:
            row.is_active = is_active
        if password_hash is not None:
            row.password_hash = password_hash
        await self.db.flush()
        return row

    async def deactivate_user(self, user_id: str, tenant_id: Optional[str] = None) -> bool:
        row = await self.update_user(user_id, is_active=False, tenant_id=tenant_id)
        return row is not None
