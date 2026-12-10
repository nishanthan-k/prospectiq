"""Repository for tenant-scoped Ideal Customer Profile (ICP) definitions."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import IcpProfile


class IcpProfileRepository:
    """CRUD repository enforcing strict tenant scoping on ICP profiles."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_profile(
        self,
        *,
        name: str,
        criteria: list[str],
        description: Optional[str] = None,
        value_proposition: Optional[str] = None,
        default_outreach_tone: str = "consultative",
        tenant_id: str = "default",
        created_by: Optional[str] = None,
    ) -> IcpProfile:
        row = IcpProfile(
            name=name.strip(),
            description=description.strip() if description and description.strip() else None,
            criteria=[c.strip() for c in criteria if c.strip()],
            value_proposition=(
                value_proposition.strip()
                if value_proposition and value_proposition.strip()
                else None
            ),
            default_outreach_tone=default_outreach_tone.strip() or "consultative",
            tenant_id=tenant_id or "default",
            created_by=created_by,
        )
        self.db.add(row)
        await self.db.flush()
        return row

    async def get_profile(
        self, profile_id: str, tenant_id: Optional[str] = None
    ) -> Optional[IcpProfile]:
        stmt = select(IcpProfile).where(IcpProfile.id == profile_id)
        if tenant_id is not None:
            stmt = stmt.where(IcpProfile.tenant_id == tenant_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_profiles(
        self,
        *,
        tenant_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[IcpProfile]:
        stmt = select(IcpProfile)
        if tenant_id is not None:
            stmt = stmt.where(IcpProfile.tenant_id == tenant_id)
        stmt = stmt.order_by(IcpProfile.updated_at.desc()).limit(limit).offset(offset)
        return list((await self.db.execute(stmt)).scalars().all())

    async def delete_profile(self, profile_id: str, tenant_id: Optional[str] = None) -> bool:
        row = await self.get_profile(profile_id, tenant_id=tenant_id)
        if row is None:
            return False
        await self.db.delete(row)
        await self.db.flush()
        return True
