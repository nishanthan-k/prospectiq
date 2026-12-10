"""Autonomous batch prospecting campaign orchestrator."""

from __future__ import annotations

import asyncio
import time
from typing import Optional

from fastapi import FastAPI

from app.agent.async_runner import get_background_supervisor, open_short_lived_session
from app.agent.models import AgentRunRequest
from app.agent.service import run_sales_agent
from app.core.config import get_settings
from app.core.logger import log
from app.db import CampaignLead, CampaignRepository


def _build_lead_goal(
    *,
    lead: CampaignLead,
    goal_template: Optional[str],
    allow_outreach: bool,
) -> str:
    if goal_template and goal_template.strip():
        base = goal_template.strip().format(
            company_name=lead.company_name,
            domain=lead.domain or "",
        )
    elif allow_outreach:
        target = (
            f"{lead.recipient_name} <{lead.recipient_email}>"
            if lead.recipient_name
            else lead.recipient_email
        )
        base = (
            f"Investigate {lead.company_name} and qualify fit against the ICP criteria. "
            f"Only if qualified or partial fit, draft a personalized outreach email and submit "
            f"send_outreach_email to {target} for human review. If disqualified, stop without drafting outreach."
        )
    else:
        base = f"Investigate {lead.company_name} and evaluate qualification fit against the ICP criteria."
    return base


async def _run_single_lead(
    *,
    campaign_id: str,
    lead_id: str,
    company_name: str,
    domain: Optional[str],
    notes: Optional[str],
    recipient_email: Optional[str],
    recipient_name: Optional[str],
    goal: str,
    allow_write_tools: bool,
    max_steps: int,
    icp_criteria: list[str],
    value_proposition: Optional[str],
    outreach_tone: str,
    fastapi_app: Optional[FastAPI],
    tenant_id: Optional[str],
    create_tenant_id: str,
    created_by: Optional[str],
    user_id: Optional[str],
) -> None:
    try:
        async with open_short_lived_session(fastapi_app) as db:
            c_repo = CampaignRepository(db)
            campaign = await c_repo.get_campaign(campaign_id)
            if campaign is None or campaign.status == "CANCELLED":
                await c_repo.update_lead_outcome(lead_id, status="CANCELLED")
                await db.commit()
                return

            context_parts: list[str] = []
            if notes and notes.strip():
                context_parts.append(notes.strip())
            if allow_write_tools and recipient_email:
                who = f"{recipient_name} ({recipient_email})" if recipient_name else recipient_email
                context_parts.append(f"Approved Contact Target: {who}")

            req = AgentRunRequest(
                goal=goal,
                company_name=company_name,
                domain=domain,
                context="\n".join(context_parts) if context_parts else None,
                max_steps=max_steps,
                allow_write_tools=allow_write_tools,
            )

            resp = await run_sales_agent(
                req,
                db=db,
                tenant_id=tenant_id,
                create_tenant_id=create_tenant_id,
                created_by=created_by,
                user_id=user_id,
                icp_criteria=icp_criteria,
                value_proposition=value_proposition,
                outreach_tone=outreach_tone,
            )

            fit_score = resp.qualification.fit_score if resp.qualification else None
            qual_status = resp.qualification.status if resp.qualification else None

            if resp.status == "WAITING_FOR_APPROVAL":
                lead_status = "WAITING_FOR_APPROVAL"
            elif qual_status == "DISQUALIFIED" and resp.status == "COMPLETED":
                lead_status = "DISQUALIFIED"
            else:
                lead_status = resp.status

            await c_repo.update_lead_outcome(
                lead_id,
                status=lead_status,
                session_id=resp.session_id,
                task_id=resp.task_id,
                fit_score=fit_score,
                qualification_status=qual_status,
            )
            await db.commit()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.exception(f"Campaign '{campaign_id}' lead '{lead_id}' failed: {exc}")
        try:
            async with open_short_lived_session(fastapi_app) as err_db:
                await CampaignRepository(err_db).update_lead_outcome(
                    lead_id,
                    status="FAILED",
                    error_message=str(exc)[:1000],
                )
                await err_db.commit()
        except Exception:
            pass


async def run_campaign_orchestrator(
    *,
    campaign_id: str,
    fastapi_app: Optional[FastAPI],
    tenant_id: Optional[str],
    create_tenant_id: str,
    created_by: Optional[str],
    user_id: Optional[str],
) -> None:
    """Claim and execute queued leads inside a Campaign under bounded concurrency + pacing."""
    cfg = get_settings()
    sem = asyncio.Semaphore(cfg.campaign_max_concurrency)
    pace_lock = asyncio.Lock()
    last_launch_mono = 0.0
    min_gap_s = (60.0 / cfg.campaign_llm_rpm) if cfg.campaign_llm_rpm > 0 else 0.0

    async def _worker_step(lead: CampaignLead, goal: str, allow_write: bool, meta: dict) -> None:
        async with sem:
            if min_gap_s > 0:
                nonlocal last_launch_mono
                async with pace_lock:
                    now = time.monotonic()
                    wait_for = min_gap_s - (now - last_launch_mono)
                    if wait_for > 0:
                        await asyncio.sleep(wait_for)
                    last_launch_mono = time.monotonic()
            await _run_single_lead(
                campaign_id=campaign_id,
                lead_id=lead.id,
                company_name=lead.company_name,
                domain=lead.domain,
                notes=lead.notes,
                recipient_email=lead.recipient_email,
                recipient_name=lead.recipient_name,
                goal=goal,
                allow_write_tools=allow_write,
                max_steps=meta["max_steps"],
                icp_criteria=meta["icp_criteria"],
                value_proposition=meta["value_proposition"],
                outreach_tone=meta["outreach_tone"],
                fastapi_app=fastapi_app,
                tenant_id=tenant_id,
                create_tenant_id=create_tenant_id,
                created_by=created_by,
                user_id=user_id,
            )

    workers: list[asyncio.Task[None]] = []
    while True:
        async with open_short_lived_session(fastapi_app) as claim_db:
            c_repo = CampaignRepository(claim_db)
            campaign = await c_repo.get_campaign(campaign_id)
            if campaign is None or campaign.status == "CANCELLED":
                break
            lead = await c_repo.claim_next_queued_lead(campaign_id)
            if lead is None:
                await c_repo.refresh_campaign_status(campaign_id)
                await claim_db.commit()
                break
            if campaign.status == "QUEUED":
                campaign.status = "RUNNING"
            await claim_db.commit()

            has_email = bool(lead.recipient_email and lead.recipient_email.strip())
            lead_allow_write = bool(campaign.allow_write_tools and has_email)
            goal = _build_lead_goal(
                lead=lead,
                goal_template=campaign.goal_template,
                allow_outreach=lead_allow_write,
            )
            meta = {
                "max_steps": campaign.max_steps_per_lead,
                "icp_criteria": list(campaign.icp_criteria_snapshot or []),
                "value_proposition": campaign.value_proposition_snapshot,
                "outreach_tone": campaign.outreach_tone_snapshot,
            }

        workers.append(asyncio.create_task(_worker_step(lead, goal, lead_allow_write, meta)))

    if workers:
        await asyncio.gather(*workers, return_exceptions=True)

    async with open_short_lived_session(fastapi_app) as fin_db:
        await CampaignRepository(fin_db).refresh_campaign_status(campaign_id)
        await fin_db.commit()


def launch_campaign_background(
    *,
    campaign_id: str,
    fastapi_app: Optional[FastAPI],
    tenant_id: Optional[str],
    create_tenant_id: str,
    created_by: Optional[str],
    user_id: Optional[str],
) -> None:
    """Schedule campaign execution inside the lifespan-managed background supervisor."""
    get_background_supervisor().spawn(
        run_campaign_orchestrator(
            campaign_id=campaign_id,
            fastapi_app=fastapi_app,
            tenant_id=tenant_id,
            create_tenant_id=create_tenant_id,
            created_by=created_by,
            user_id=user_id,
        )
    )
