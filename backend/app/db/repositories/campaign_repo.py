"""Repository for batch prospecting campaigns, atomic lead claiming, and status rollups."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Campaign, CampaignLead, Task


def _derive_campaign_status(lead_statuses: list[str], current_status: str) -> str:
    if current_status == "CANCELLED":
        return "CANCELLED"
    if not lead_statuses:
        return "COMPLETED"
    if any(s == "QUEUED" for s in lead_statuses) or any(s == "RUNNING" for s in lead_statuses):
        return "RUNNING"
    if any(s == "WAITING_FOR_APPROVAL" for s in lead_statuses):
        return "PAUSED_FOR_APPROVAL"
    if all(s == "CANCELLED" for s in lead_statuses):
        return "CANCELLED"
    if any(s in ("FAILED", "INTERRUPTED") for s in lead_statuses):
        return "PARTIAL_FAILURE"
    return "COMPLETED"


class CampaignRepository:
    """Repository managing multi-lead Campaigns and CampaignLeads."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create_campaign(
        self,
        *,
        name: str,
        icp_criteria_snapshot: list[str],
        leads: list[dict[str, Any]],
        icp_profile_id: Optional[str] = None,
        value_proposition_snapshot: Optional[str] = None,
        outreach_tone_snapshot: str = "consultative",
        goal_template: Optional[str] = None,
        allow_write_tools: bool = True,
        max_steps_per_lead: int = 6,
        tenant_id: str = "default",
        created_by: Optional[str] = None,
    ) -> tuple[Campaign, list[CampaignLead]]:
        campaign = Campaign(
            name=name.strip(),
            icp_profile_id=icp_profile_id,
            icp_criteria_snapshot=[c.strip() for c in icp_criteria_snapshot if c.strip()],
            value_proposition_snapshot=(
                value_proposition_snapshot.strip()
                if value_proposition_snapshot and value_proposition_snapshot.strip()
                else None
            ),
            outreach_tone_snapshot=outreach_tone_snapshot.strip() or "consultative",
            goal_template=goal_template.strip()
            if goal_template and goal_template.strip()
            else None,
            allow_write_tools=allow_write_tools,
            max_steps_per_lead=max_steps_per_lead,
            status="QUEUED",
            tenant_id=tenant_id or "default",
            created_by=created_by,
        )
        self.db.add(campaign)
        await self.db.flush()

        lead_rows: list[CampaignLead] = []
        for item in leads:
            lead = CampaignLead(
                campaign_id=campaign.id,
                tenant_id=campaign.tenant_id,
                company_name=str(item["company_name"]).strip(),
                domain=item.get("domain"),
                recipient_email=item.get("recipient_email"),
                recipient_name=item.get("recipient_name"),
                notes=item.get("notes"),
                status="QUEUED",
            )
            self.db.add(lead)
            lead_rows.append(lead)
        await self.db.flush()
        return campaign, lead_rows

    async def get_campaign(
        self, campaign_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Campaign]:
        stmt = select(Campaign).where(Campaign.id == campaign_id)
        if tenant_id is not None:
            stmt = stmt.where(Campaign.tenant_id == tenant_id)
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def list_campaigns(
        self,
        *,
        tenant_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Campaign]:
        stmt = select(Campaign)
        if tenant_id is not None:
            stmt = stmt.where(Campaign.tenant_id == tenant_id)
        stmt = stmt.order_by(Campaign.created_at.desc()).limit(limit).offset(offset)
        return list((await self.db.execute(stmt)).scalars().all())

    async def list_leads(self, campaign_id: str) -> list[CampaignLead]:
        stmt = (
            select(CampaignLead)
            .where(CampaignLead.campaign_id == campaign_id)
            .order_by(CampaignLead.created_at.asc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def claim_next_queued_lead(self, campaign_id: str) -> Optional[CampaignLead]:
        """Atomically transition one QUEUED lead in `campaign_id` to RUNNING."""
        bind = self.db.get_bind()
        is_pg = bind is not None and bind.dialect.name == "postgresql"
        stmt = (
            select(CampaignLead)
            .where(
                CampaignLead.campaign_id == campaign_id,
                CampaignLead.status == "QUEUED",
            )
            .order_by(CampaignLead.created_at.asc())
            .limit(1)
        )
        if is_pg:
            stmt = stmt.with_for_update(skip_locked=True)

        candidate = (await self.db.execute(stmt)).scalar_one_or_none()
        if candidate is None:
            return None

        now = datetime.now(timezone.utc)
        upd = (
            update(CampaignLead)
            .where(CampaignLead.id == candidate.id, CampaignLead.status == "QUEUED")
            .values(status="RUNNING", updated_at=now)
        )
        res = await self.db.execute(upd)
        if getattr(res, "rowcount", 0) != 1:
            return None
        await self.db.flush()
        await self.db.refresh(candidate)
        return candidate

    async def update_lead_outcome(
        self,
        lead_id: str,
        *,
        status: str,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        fit_score: Optional[float] = None,
        qualification_status: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> Optional[CampaignLead]:
        stmt = select(CampaignLead).where(CampaignLead.id == lead_id)
        lead = (await self.db.execute(stmt)).scalar_one_or_none()
        if lead is None:
            return None

        now = datetime.now(timezone.utc)
        lead.status = status
        if session_id is not None:
            lead.session_id = session_id
        if task_id is not None:
            lead.task_id = task_id
        if fit_score is not None:
            lead.fit_score = fit_score
        if qualification_status is not None:
            lead.qualification_status = qualification_status
        if error_message is not None:
            lead.error_message = error_message
        if status in ("COMPLETED", "DISQUALIFIED", "FAILED", "CANCELLED"):
            lead.completed_at = now
        lead.updated_at = now
        await self.db.flush()
        await self.refresh_campaign_status(lead.campaign_id)
        return lead

    async def refresh_campaign_status(self, campaign_id: str) -> Optional[Campaign]:
        campaign = await self.get_campaign(campaign_id)
        if campaign is None:
            return None
        leads = await self.list_leads(campaign_id)
        new_status = _derive_campaign_status([lead.status for lead in leads], campaign.status)
        now = datetime.now(timezone.utc)
        campaign.status = new_status
        campaign.updated_at = now
        if new_status in ("COMPLETED", "PARTIAL_FAILURE", "CANCELLED"):
            campaign.completed_at = now
        await self.db.flush()
        return campaign

    async def sync_lead_from_task(self, task: Task) -> Optional[CampaignLead]:
        """Keep CampaignLead and Campaign statuses in sync after async HITL task transitions."""
        stmt = select(CampaignLead).where(CampaignLead.task_id == task.id)
        lead = (await self.db.execute(stmt)).scalar_one_or_none()
        if lead is None:
            return None

        mapped_status = lead.status
        if task.status == "COMPLETED":
            mapped_status = (
                "DISQUALIFIED" if lead.qualification_status == "DISQUALIFIED" else "COMPLETED"
            )
        elif task.status in ("WAITING_FOR_APPROVAL", "FAILED", "CANCELLED", "INTERRUPTED"):
            mapped_status = task.status

        return await self.update_lead_outcome(
            lead.id,
            status=mapped_status,
            error_message=task.error_message if task.status in ("FAILED", "CANCELLED") else None,
        )

    async def cancel_campaign(
        self, campaign_id: str, *, tenant_id: Optional[str] = None
    ) -> Optional[Campaign]:
        campaign = await self.get_campaign(campaign_id, tenant_id=tenant_id)
        if campaign is None:
            return None
        now = datetime.now(timezone.utc)
        await self.db.execute(
            update(CampaignLead)
            .where(
                CampaignLead.campaign_id == campaign_id,
                CampaignLead.status.in_(["QUEUED", "WAITING_FOR_APPROVAL"]),
            )
            .values(status="CANCELLED", completed_at=now, updated_at=now)
        )
        campaign.status = "CANCELLED"
        campaign.completed_at = now
        campaign.updated_at = now
        await self.db.flush()
        return campaign
