import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, field_validator

from app.agent.tools.base import BaseTool, ToolPermissionLevel
from app.core.logger import log

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty or only whitespace")
    return cleaned


def _validate_email_address(value: str) -> str:
    cleaned = _validate_non_blank(value, "recipient_email")
    if not _EMAIL_RE.match(cleaned):
        raise ValueError(f"Invalid recipient_email format: '{cleaned}'")
    return cleaned


class OutreachDeliveryResult(BaseModel):
    """Result returned by an OutreachChannel dispatch operation."""

    provider_message_id: str = Field(..., description="Unique delivery ID from channel transport")
    recipient_email: str
    subject: str
    channel: str = "email"
    sent_at: str = Field(..., description="ISO-8601 UTC delivery timestamp")
    simulated: bool = Field(
        default=True, description="True when delivered via SimulatedOutreachChannel"
    )


class OutreachChannel(Protocol):
    """Protocol for outbound outreach dispatch transports (simulated, SMTP, or API)."""

    async def send_email(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> OutreachDeliveryResult:
        """Dispatch a single outreach message and return delivery metadata."""
        ...


class SimulatedOutreachChannel:
    """Zero-external-network outreach transport for local development and tests."""

    async def send_email(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> OutreachDeliveryResult:
        now = datetime.now(timezone.utc)
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        log.info(
            f"SimulatedOutreachChannel dispatched {channel} message '{msg_id}' "
            f"to '{recipient_email}' (subject='{subject[:60]}')"
        )
        return OutreachDeliveryResult(
            provider_message_id=msg_id,
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at=now.isoformat(),
            simulated=True,
        )


# --- 1. DraftOutreachEmailTool (READ_ONLY, no approval needed) ---


class DraftOutreachEmailInput(BaseModel):
    """Input parameters for structuring a grounded sales outreach draft."""

    recipient_email: str = Field(..., description="Target recipient email address")
    company_name: str = Field(..., description="Target prospect company name")
    subject: str = Field(..., max_length=500, description="Proposed email subject line")
    body: str = Field(..., description="Personalized outreach email body grounded in research")
    recipient_name: Optional[str] = Field(
        default=None, description="Optional target recipient full name or role"
    )
    citing_urls: list[str] = Field(
        default_factory=list,
        description="Optional source URLs supporting personalization claims in the draft",
    )

    @field_validator("recipient_email")
    @classmethod
    def validate_recipient_email(cls, v: str) -> str:
        return _validate_email_address(v)

    @field_validator("company_name")
    @classmethod
    def validate_company_name(cls, v: str) -> str:
        return _validate_non_blank(v, "company_name")

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, v: str) -> str:
        return _validate_non_blank(v, "subject")

    @field_validator("body")
    @classmethod
    def validate_body(cls, v: str) -> str:
        return _validate_non_blank(v, "body")


class DraftOutreachEmailTool(BaseTool):
    """Read-only tool that validates and structures a personalized outreach email draft."""

    name = "draft_outreach_email"
    description = (
        "Prepare and validate a personalized sales outreach email draft grounded in company research. "
        "Does not send the email; call send_outreach_email when ready to request dispatch approval."
    )
    args_schema = DraftOutreachEmailInput
    permission_level = ToolPermissionLevel.READ_ONLY
    requires_approval = False

    async def execute(
        self,
        recipient_email: str,
        company_name: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        citing_urls: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        clean_urls = [u.strip() for u in (citing_urls or []) if u and u.strip()]
        clean_recipient = (
            recipient_name.strip() if recipient_name and recipient_name.strip() else None
        )
        return {
            "status": "drafted",
            "company_name": company_name,
            "recipient_email": recipient_email,
            "recipient_name": clean_recipient,
            "subject": subject,
            "body": body,
            "citing_urls": clean_urls,
            "word_count": len(body.split()),
        }


# --- 2. SendOutreachEmailTool (WRITE_ACTION, requires human approval) ---


class SendOutreachEmailInput(BaseModel):
    """Schema-pure input parameters for sending an approved outreach email."""

    recipient_email: str = Field(..., description="Target recipient email address")
    subject: str = Field(..., max_length=500, description="Final email subject line")
    body: str = Field(..., description="Final email body text")
    recipient_name: Optional[str] = Field(
        default=None, description="Optional target recipient full name"
    )
    channel: str = Field(
        default="email",
        max_length=64,
        description="Outbound delivery channel (default: 'email')",
    )

    @field_validator("recipient_email")
    @classmethod
    def validate_recipient_email(cls, v: str) -> str:
        return _validate_email_address(v)

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, v: str) -> str:
        return _validate_non_blank(v, "subject")

    @field_validator("body")
    @classmethod
    def validate_body(cls, v: str) -> str:
        return _validate_non_blank(v, "body")

    @field_validator("channel")
    @classmethod
    def validate_channel(cls, v: str) -> str:
        return _validate_non_blank(v, "channel").lower()


class SendOutreachEmailTool(BaseTool):
    """Approval-gated write tool that dispatches an outreach email via an OutreachChannel."""

    name = "send_outreach_email"
    description = (
        "Send a personalized outreach email to a prospect. "
        "Requires explicit human review and approval before execution."
    )
    args_schema = SendOutreachEmailInput
    permission_level = ToolPermissionLevel.WRITE_ACTION
    requires_approval = True

    def __init__(self, channel: Optional[OutreachChannel] = None) -> None:
        self.channel: OutreachChannel = channel or SimulatedOutreachChannel()

    async def execute(
        self,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> dict[str, Any]:
        clean_recipient = (
            recipient_name.strip() if recipient_name and recipient_name.strip() else None
        )
        delivery = await self.channel.send_email(
            recipient_email=recipient_email,
            subject=subject,
            body=body,
            recipient_name=clean_recipient,
            channel=channel,
        )
        return {
            "status": "sent",
            "provider_message_id": delivery.provider_message_id,
            "recipient_email": delivery.recipient_email,
            "recipient_name": clean_recipient,
            "subject": delivery.subject,
            "channel": delivery.channel,
            "sent_at": delivery.sent_at,
            "simulated": delivery.simulated,
        }
