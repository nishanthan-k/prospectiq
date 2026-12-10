"""Batch prospecting campaign endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.campaigns import launch_campaign_background
from app.agent.tools.definitions import DEFAULT_PLATFORM_ICP_CRITERIA
from app.agent.tools.outreach import _validate_email_address
from app.core.auth import AuthPrincipal, require_role, scoped_tenant_for
from app.core.rate_limit import rate_limit
from app.db import CampaignRepository, IcpProfileRepository, TaskRepository, get_db

router = APIRouter(prefix="/campaigns", tags=["campaigns"])


class CampaignLeadInput(BaseModel):
    company_name: str = Field(..., min_length=1, max_length=255)
    domain: Optional[str] = Field(default=None, max_length=255)
    recipient_email: Optional[str] = Field(default=None, max_length=320)
    recipient_name: Optional[str] = Field(default=None, max_length=255)
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("company_name")
    @classmethod
    def validate_company(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("company_name cannot be empty")
        return cleaned

    @field_validator("recipient_email")
    @classmethod
    def validate_optional_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _validate_email_address(v)


class CampaignCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    leads: list[CampaignLeadInput] = Field(..., min_length=1, max_length=50)
    icp_profile_id: Optional[str] = Field(default=None)
    icp_criteria: Optional[list[str]] = Field(default=None, max_length=25)
    value_proposition: Optional[str] = Field(default=None, max_length=2000)
    outreach_tone: Literal["consultative", "executive", "direct", "technical", "friendly"] = (
        "consultative"
    )
    goal_template: Optional[str] = Field(default=None, max_length=1000)
    allow_write_tools: bool = True
    max_steps_per_lead: int = Field(default=6, ge=1, le=10)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Campaign name cannot be empty")
        return cleaned

    @field_validator("icp_criteria")
    @classmethod
    def validate_criteria(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        if v is None:
            return None
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError("icp_criteria must contain at least one non-blank rule")
        return cleaned


class CampaignLeadResponse(BaseModel):
    id: str
    campaign_id: str
    company_name: str
    domain: Optional[str] = None
    recipient_email: Optional[str] = None
    recipient_name: Optional[str] = None
    session_id: Optional[str] = None
    task_id: Optional[str] = None
    status: str
    fit_score: Optional[float] = None
    qualification_status: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class CampaignCounts(BaseModel):
    total: int = 0
    queued: int = 0
    running: int = 0
    waiting_approval: int = 0
    completed: int = 0
    disqualified: int = 0
    failed: int = 0
    cancelled: int = 0


class CampaignSummaryResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    icp_profile_id: Optional[str] = None
    icp_criteria_snapshot: list[str]
    value_proposition_snapshot: Optional[str] = None
    outreach_tone_snapshot: str
    allow_write_tools: bool
    max_steps_per_lead: int
    status: str
    created_by: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
    counts: CampaignCounts


class CampaignDetailResponse(CampaignSummaryResponse):
    leads: list[CampaignLeadResponse] = Field(default_factory=list)


def _summarize_counts(leads: list[CampaignLeadResponse]) -> CampaignCounts:
    return CampaignCounts(
        total=len(leads),
        queued=sum(1 for lead in leads if lead.status == "QUEUED"),
        running=sum(1 for lead in leads if lead.status == "RUNNING"),
        waiting_approval=sum(1 for lead in leads if lead.status == "WAITING_FOR_APPROVAL"),
        completed=sum(1 for lead in leads if lead.status == "COMPLETED"),
        disqualified=sum(1 for lead in leads if lead.status == "DISQUALIFIED"),
        failed=sum(1 for lead in leads if lead.status in ("FAILED", "INTERRUPTED")),
        cancelled=sum(1 for lead in leads if lead.status == "CANCELLED"),
    )


def _to_lead_response(row) -> CampaignLeadResponse:
    return CampaignLeadResponse(
        id=row.id,
        campaign_id=row.campaign_id,
        company_name=row.company_name,
        domain=row.domain,
        recipient_email=row.recipient_email,
        recipient_name=row.recipient_name,
        session_id=row.session_id,
        task_id=row.task_id,
        status=row.status,
        fit_score=row.fit_score,
        qualification_status=row.qualification_status,
        error_message=row.error_message,
        created_at=row.created_at,
        updated_at=row.updated_at,
        completed_at=row.completed_at,
    )


@router.post(
    "",
    response_model=CampaignDetailResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[rate_limit("campaigns_create", tier="expensive")],
)
async def create_campaign(
    request: CampaignCreateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> CampaignDetailResponse:
    """Create a multi-lead autonomous prospecting campaign and launch execution."""
    tenant_scope = scoped_tenant_for(principal)
    criteria = list(DEFAULT_PLATFORM_ICP_CRITERIA)
    value_prop = request.value_proposition
    tone: str = request.outreach_tone

    if request.icp_profile_id is not None:
        icp_repo = IcpProfileRepository(db)
        profile = await icp_repo.get_profile(request.icp_profile_id, tenant_id=tenant_scope)
        if profile is None:
            raise HTTPException(
                status_code=404,
                detail=f"ICP profile '{request.icp_profile_id}' not found",
            )
        criteria = list(profile.criteria)
        if value_prop is None:
            value_prop = profile.value_proposition
        tone = profile.default_outreach_tone
    elif request.icp_criteria is not None:
        criteria = list(request.icp_criteria)

    c_repo = CampaignRepository(db)
    campaign, lead_rows = await c_repo.create_campaign(
        name=request.name,
        icp_profile_id=request.icp_profile_id,
        icp_criteria_snapshot=criteria,
        value_proposition_snapshot=value_prop,
        outreach_tone_snapshot=tone,
        goal_template=request.goal_template,
        allow_write_tools=request.allow_write_tools,
        max_steps_per_lead=request.max_steps_per_lead,
        leads=[lead.model_dump() for lead in request.leads],
        tenant_id=principal.tenant_id,
        created_by=principal.principal_id,
    )
    await db.commit()

    launch_campaign_background(
        campaign_id=campaign.id,
        fastapi_app=http_request.app,
        tenant_id=tenant_scope,
        create_tenant_id=principal.tenant_id,
        created_by=principal.principal_id,
        user_id=principal.principal_id,
    )

    leads_out = [_to_lead_response(row) for row in lead_rows]
    return CampaignDetailResponse(
        id=campaign.id,
        tenant_id=campaign.tenant_id,
        name=campaign.name,
        icp_profile_id=campaign.icp_profile_id,
        icp_criteria_snapshot=list(campaign.icp_criteria_snapshot),
        value_proposition_snapshot=campaign.value_proposition_snapshot,
        outreach_tone_snapshot=campaign.outreach_tone_snapshot,
        allow_write_tools=campaign.allow_write_tools,
        max_steps_per_lead=campaign.max_steps_per_lead,
        status=campaign.status,
        created_by=campaign.created_by,
        created_at=campaign.created_at,
        updated_at=campaign.updated_at,
        completed_at=campaign.completed_at,
        counts=_summarize_counts(leads_out),
        leads=leads_out,
    )


@router.get(
    "",
    response_model=list[CampaignSummaryResponse],
    dependencies=[rate_limit("campaigns_list", tier="standard")],
)
async def list_campaigns(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: AuthPrincipal = Depends(require_role("viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[CampaignSummaryResponse]:
    """List tenant-scoped batch prospecting campaigns with lead counts."""
    repo = CampaignRepository(db)
    campaigns = await repo.list_campaigns(
        tenant_id=scoped_tenant_for(principal), limit=limit, offset=offset
    )
    results: list[CampaignSummaryResponse] = []
    for cmp_row in campaigns:
        leads = [_to_lead_response(l_row) for l_row in await repo.list_leads(cmp_row.id)]
        results.append(
            CampaignSummaryResponse(
                id=cmp_row.id,
                tenant_id=cmp_row.tenant_id,
                name=cmp_row.name,
                icp_profile_id=cmp_row.icp_profile_id,
                icp_criteria_snapshot=list(cmp_row.icp_criteria_snapshot),
                value_proposition_snapshot=cmp_row.value_proposition_snapshot,
                outreach_tone_snapshot=cmp_row.outreach_tone_snapshot,
                allow_write_tools=cmp_row.allow_write_tools,
                max_steps_per_lead=cmp_row.max_steps_per_lead,
                status=cmp_row.status,
                created_by=cmp_row.created_by,
                created_at=cmp_row.created_at,
                updated_at=cmp_row.updated_at,
                completed_at=cmp_row.completed_at,
                counts=_summarize_counts(leads),
            )
        )
    return results


@router.get(
    "/{campaign_id}",
    response_model=CampaignDetailResponse,
    dependencies=[rate_limit("campaigns_detail", tier="standard")],
)
async def get_campaign_detail(
    campaign_id: str,
    principal: AuthPrincipal = Depends(require_role("viewer")),
    db: AsyncSession = Depends(get_db),
) -> CampaignDetailResponse:
    """Return full campaign metadata and individual lead outcomes."""
    repo = CampaignRepository(db)
    cmp_row = await repo.get_campaign(campaign_id, tenant_id=scoped_tenant_for(principal))
    if cmp_row is None:
        raise HTTPException(status_code=404, detail=f"Campaign '{campaign_id}' not found")
    leads = [_to_lead_response(row) for row in await repo.list_leads(campaign_id)]
    return CampaignDetailResponse(
        id=cmp_row.id,
        tenant_id=cmp_row.tenant_id,
        name=cmp_row.name,
        icp_profile_id=cmp_row.icp_profile_id,
        icp_criteria_snapshot=list(cmp_row.icp_criteria_snapshot),
        value_proposition_snapshot=cmp_row.value_proposition_snapshot,
        outreach_tone_snapshot=cmp_row.outreach_tone_snapshot,
        allow_write_tools=cmp_row.allow_write_tools,
        max_steps_per_lead=cmp_row.max_steps_per_lead,
        status=cmp_row.status,
        created_by=cmp_row.created_by,
        created_at=cmp_row.created_at,
        updated_at=cmp_row.updated_at,
        completed_at=cmp_row.completed_at,
        counts=_summarize_counts(leads),
        leads=leads,
    )


@router.post(
    "/{campaign_id}/cancel",
    response_model=CampaignDetailResponse,
    dependencies=[rate_limit("campaigns_cancel", tier="standard")],
)
async def cancel_campaign(
    campaign_id: str,
    principal: AuthPrincipal = Depends(require_role("operator")),
    db: AsyncSession = Depends(get_db),
) -> CampaignDetailResponse:
    """Cancel queued/waiting leads and tasks belonging to a campaign."""
    repo = CampaignRepository(db)
    cmp_row = await repo.cancel_campaign(campaign_id, tenant_id=scoped_tenant_for(principal))
    if cmp_row is None:
        raise HTTPException(status_code=404, detail=f"Campaign '{campaign_id}' not found")

    t_repo = TaskRepository(db)
    lead_rows = await repo.list_leads(campaign_id)
    for row in lead_rows:
        if row.task_id:
            try:
                await t_repo.cancel_task(row.task_id, reason="Campaign cancelled by operator")
            except Exception:
                pass
    await db.commit()

    leads = [_to_lead_response(row) for row in await repo.list_leads(campaign_id)]
    return CampaignDetailResponse(
        id=cmp_row.id,
        tenant_id=cmp_row.tenant_id,
        name=cmp_row.name,
        icp_profile_id=cmp_row.icp_profile_id,
        icp_criteria_snapshot=list(cmp_row.icp_criteria_snapshot),
        value_proposition_snapshot=cmp_row.value_proposition_snapshot,
        outreach_tone_snapshot=cmp_row.outreach_tone_snapshot,
        allow_write_tools=cmp_row.allow_write_tools,
        max_steps_per_lead=cmp_row.max_steps_per_lead,
        status=cmp_row.status,
        created_by=cmp_row.created_by,
        created_at=cmp_row.created_at,
        updated_at=cmp_row.updated_at,
        completed_at=cmp_row.completed_at,
        counts=_summarize_counts(leads),
        leads=leads,
    )
