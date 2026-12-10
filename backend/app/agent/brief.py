"""Account Executive Brief synthesis from persisted session memories, tasks, and dispatches."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import SessionRepository, TaskRepository


class BriefCitation(BaseModel):
    key: str
    value: Any
    source_url: Optional[str] = None
    source_quote: Optional[str] = None
    confidence: float


class BriefOutreachItem(BaseModel):
    dispatch_id: str
    recipient_email: str
    subject: str
    channel: str
    status: str
    provider_message_id: Optional[str] = None
    sent_at: Optional[datetime] = None


class AccountExecutiveBrief(BaseModel):
    """Combined account intelligence brief serialized as JSON or formatted Markdown."""

    session_id: str
    tenant_id: str
    title: str
    company_name: Optional[str] = None
    domain: Optional[str] = None
    qualification: Optional[dict[str, Any]] = None
    company_profile: list[BriefCitation] = Field(default_factory=list)
    evidence: list[BriefCitation] = Field(default_factory=list)
    outreach_dispatches: list[BriefOutreachItem] = Field(default_factory=list)
    task_count: int = 0
    total_tokens: int = 0
    generated_at: datetime
    markdown: str


def _render_brief_markdown(
    *,
    title: str,
    company_name: Optional[str],
    domain: Optional[str],
    qualification: Optional[dict[str, Any]],
    profile: list[BriefCitation],
    evidence: list[BriefCitation],
    dispatches: list[BriefOutreachItem],
) -> str:
    heading = company_name or title
    lines = [f"# Account Executive Brief: {heading}", ""]
    if domain:
        lines.append(f"**Domain:** `{domain}`  ")
    lines.append(f"**Session:** {title}")
    lines.append("")

    if qualification:
        status = qualification.get("status", "UNKNOWN")
        score = qualification.get("fit_score", 0.0)
        lines.extend(
            [
                "## Qualification Scorecard",
                f"- **Status:** `{status}` (`{float(score) * 100:.0f}%` fit score)",
            ]
        )
        for item in qualification.get("why_fit", []):
            lines.append(f"- Fit: {item}")
        for item in qualification.get("why_not_fit", []):
            lines.append(f"- Gap: {item}")
        hooks = qualification.get("proposal_hooks", [])
        if hooks:
            lines.append("")
            lines.append("### Proposal Hooks")
            for hook in hooks:
                lines.append(f"- {hook}")
        lines.append("")

    if profile:
        lines.append("## Company Profile")
        for item in profile:
            src = f" ([source]({item.source_url}))" if item.source_url else ""
            lines.append(f"- **{item.key}:** {item.value}{src}")
        lines.append("")

    if evidence:
        lines.append("## Grounded Evidence Citations")
        for ev in evidence:
            url_part = f" — {ev.source_url}" if ev.source_url else ""
            quote_part = f' ("{ev.source_quote}")' if ev.source_quote else ""
            lines.append(f"- **{ev.key}:** {ev.value}{quote_part}{url_part}")
        lines.append("")

    if dispatches:
        lines.append("## Outreach Dispatches")
        for d in dispatches:
            lines.append(
                f"- `{d.status}` via `{d.channel}` to `{d.recipient_email}` — **{d.subject}**"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


async def build_session_brief(
    db: AsyncSession,
    session_id: str,
    *,
    tenant_id: Optional[str] = None,
) -> Optional[AccountExecutiveBrief]:
    """Build a structured AE Brief from a tenant-visible session, or return None if missing."""
    s_repo = SessionRepository(db)
    sess = await s_repo.get_session(session_id, tenant_id=tenant_id)
    if sess is None:
        return None

    memories = await s_repo.get_memories(session_id)
    t_repo = TaskRepository(db)
    tasks = await t_repo.list_tasks_for_session(session_id)
    dispatch_rows = await t_repo.list_outreach_dispatches(
        tenant_id=tenant_id, session_id=session_id, limit=50
    )

    qualification: Optional[dict[str, Any]] = None
    profile_items: list[BriefCitation] = []
    evidence_items: list[BriefCitation] = []

    for mem in memories:
        if mem.memory_type == "qualification" and isinstance(mem.value, dict):
            if mem.key == "qualification.latest" or qualification is None:
                qual_dict = dict(mem.value)
                if "is_fit" not in qual_dict and "is_qualified" in qual_dict:
                    qual_dict["is_fit"] = bool(qual_dict["is_qualified"])
                qualification = qual_dict
            continue
        item = BriefCitation(
            key=mem.key,
            value=mem.value,
            source_url=mem.source_url,
            source_quote=mem.source_quote,
            confidence=mem.confidence,
        )
        if mem.memory_type == "company_profile":
            profile_items.append(item)
        else:
            evidence_items.append(item)

    dispatches = [
        BriefOutreachItem(
            dispatch_id=d.id,
            recipient_email=d.recipient_email,
            subject=d.subject,
            channel=d.channel,
            status=d.status,
            provider_message_id=d.provider_message_id,
            sent_at=d.sent_at,
        )
        for d, _t, _s in dispatch_rows
    ]

    md = _render_brief_markdown(
        title=sess.title,
        company_name=sess.company_name,
        domain=sess.domain,
        qualification=qualification,
        profile=profile_items,
        evidence=evidence_items,
        dispatches=dispatches,
    )

    return AccountExecutiveBrief(
        session_id=sess.id,
        tenant_id=sess.tenant_id,
        title=sess.title,
        company_name=sess.company_name,
        domain=sess.domain,
        qualification=qualification,
        company_profile=profile_items,
        evidence=evidence_items,
        outreach_dispatches=dispatches,
        task_count=len(tasks),
        total_tokens=sum(t.total_tokens for t in tasks),
        generated_at=datetime.now(timezone.utc),
        markdown=md,
    )
