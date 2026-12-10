import asyncio
import contextvars
import re
import smtplib
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from typing import Any, Optional, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from app.agent.tools.base import BaseTool, ToolPermissionLevel
from app.core.config import Settings, get_settings
from app.core.logger import log

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_dispatch_idempotency_key: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "dispatch_idempotency_key", default=None
)


def set_dispatch_idempotency_key(key: Optional[str]) -> contextvars.Token[Optional[str]]:
    """Bind the active OutreachDispatch idempotency key for scoped tool execution."""
    return _dispatch_idempotency_key.set(key)


def reset_dispatch_idempotency_key(token: contextvars.Token[Optional[str]]) -> None:
    """Restore previous dispatch idempotency key ContextVar state."""
    _dispatch_idempotency_key.reset(token)


def get_dispatch_idempotency_key() -> Optional[str]:
    """Return the active OutreachDispatch idempotency key if executed inside workflow dispatch."""
    return _dispatch_idempotency_key.get()


def validate_recipient_domain_allowed(
    recipient_email: str, settings: Optional[Settings] = None
) -> None:
    """Reject recipient addresses outside `OUTREACH_ALLOWED_RECIPIENT_DOMAINS` when configured."""
    cfg = settings or get_settings()
    allowed = [
        d.strip().lower().lstrip("@") for d in cfg.outreach_allowed_recipient_domains if d.strip()
    ]
    if not allowed:
        return
    domain = recipient_email.rsplit("@", 1)[-1].strip().lower()
    if domain not in allowed:
        raise ValueError(
            f"Recipient domain '{domain}' is not permitted by OUTREACH_ALLOWED_RECIPIENT_DOMAINS."
        )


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


class ResendOutreachChannel:
    """Transactional email transport via Resend HTTP API with Idempotency-Key forwarding."""

    def __init__(
        self,
        *,
        api_key: str,
        from_email: str,
        from_name: str = "ProspectIQ",
        api_base_url: str = "https://api.resend.com",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.api_key = api_key
        self.from_email = from_email
        self.from_name = from_name
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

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
        from_header = (
            formataddr((self.from_name, self.from_email)) if self.from_name else self.from_email
        )
        to_header = (
            formataddr((recipient_name, recipient_email)) if recipient_name else recipient_email
        )
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        idem_key = get_dispatch_idempotency_key()
        if idem_key:
            headers["Idempotency-Key"] = idem_key

        payload = {
            "from": from_header,
            "to": [to_header],
            "subject": subject,
            "text": body,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.api_base_url}/emails",
                headers=headers,
                json=payload,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"Resend API failed with HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json() if resp.content else {}
        msg_id = str(data.get("id") or f"resend_{uuid.uuid4().hex[:12]}")
        return OutreachDeliveryResult(
            provider_message_id=msg_id,
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at=now.isoformat(),
            simulated=False,
        )


class SMTPOutreachChannel:
    """Direct SMTP relay transport executed safely off the async event loop."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 587,
        from_email: str,
        from_name: str = "ProspectIQ",
        username: str = "",
        password: str = "",
        use_tls: bool = True,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.host = host
        self.port = port
        self.from_email = from_email
        self.from_name = from_name
        self.username = username
        self.password = password
        self.use_tls = use_tls
        self.timeout_seconds = timeout_seconds

    def _send_sync(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str],
    ) -> str:
        msg = EmailMessage()
        msg_id = make_msgid(domain=self.from_email.rsplit("@", 1)[-1] or None)
        msg["Message-ID"] = msg_id
        msg["From"] = (
            formataddr((self.from_name, self.from_email)) if self.from_name else self.from_email
        )
        msg["To"] = (
            formataddr((recipient_name, recipient_email)) if recipient_name else recipient_email
        )
        msg["Subject"] = subject
        msg.set_content(body)

        with smtplib.SMTP(self.host, self.port, timeout=self.timeout_seconds) as client:
            if self.use_tls:
                client.starttls()
            if self.username:
                client.login(self.username, self.password)
            client.send_message(msg)
        return msg_id.strip("<>")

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
        msg_id = await asyncio.to_thread(
            self._send_sync,
            recipient_email=recipient_email,
            subject=subject,
            body=body,
            recipient_name=recipient_name,
        )
        return OutreachDeliveryResult(
            provider_message_id=msg_id,
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at=now.isoformat(),
            simulated=False,
        )


def build_outreach_channel(settings: Optional[Settings] = None) -> OutreachChannel:
    """Instantiate the configured outreach transport cleanly from application settings."""
    cfg = settings or get_settings()
    if cfg.outreach_channel == "resend":
        return ResendOutreachChannel(
            api_key=cfg.resend_api_key,
            from_email=cfg.outreach_from_email,
            from_name=cfg.outreach_from_name,
        )
    if cfg.outreach_channel == "smtp":
        return SMTPOutreachChannel(
            host=cfg.smtp_host,
            port=cfg.smtp_port,
            from_email=cfg.outreach_from_email,
            from_name=cfg.outreach_from_name,
            username=cfg.smtp_username,
            password=cfg.smtp_password,
            use_tls=cfg.smtp_use_tls,
        )
    return SimulatedOutreachChannel()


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
        cleaned = _validate_email_address(v)
        validate_recipient_domain_allowed(cleaned)
        return cleaned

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

    async def execute(  # type: ignore[override]
        self,
        recipient_email: str,
        company_name: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        citing_urls: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        validate_recipient_domain_allowed(recipient_email)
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
        cleaned = _validate_email_address(v)
        validate_recipient_domain_allowed(cleaned)
        return cleaned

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
        self._explicit_channel: Optional[OutreachChannel] = channel

    @property
    def channel(self) -> OutreachChannel:
        return self._explicit_channel or build_outreach_channel()

    async def execute(  # type: ignore[override]
        self,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> dict[str, Any]:
        validate_recipient_domain_allowed(recipient_email)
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
