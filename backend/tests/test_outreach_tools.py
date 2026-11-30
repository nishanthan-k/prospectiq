from typing import Optional

import pytest

from app.agent.tools import (
    DraftOutreachEmailTool,
    OutreachDeliveryResult,
    SendOutreachEmailTool,
    ToolPermissionLevel,
    ToolRegistry,
    get_default_registry,
)


class RecordingOutreachChannel:
    """Test double recording outbound email dispatches."""

    def __init__(self) -> None:
        self.sent_messages: list[dict] = []

    async def send_email(
        self,
        *,
        recipient_email: str,
        subject: str,
        body: str,
        recipient_name: Optional[str] = None,
        channel: str = "email",
    ) -> OutreachDeliveryResult:
        self.sent_messages.append(
            {
                "recipient_email": recipient_email,
                "subject": subject,
                "body": body,
                "recipient_name": recipient_name,
                "channel": channel,
            }
        )
        return OutreachDeliveryResult(
            provider_message_id="msg_recorded_001",
            recipient_email=recipient_email,
            subject=subject,
            channel=channel,
            sent_at="2026-11-30T12:00:00+00:00",
            simulated=False,
        )


@pytest.mark.asyncio
async def test_draft_outreach_email_tool_schema_and_execution():
    """DraftOutreachEmailTool validates inputs and structures a grounded draft without side effects."""
    tool = DraftOutreachEmailTool()
    assert tool.permission_level == ToolPermissionLevel.READ_ONLY
    assert tool.requires_approval is False

    schema = tool.to_openai_schema()
    assert schema["function"]["name"] == "draft_outreach_email"
    assert "recipient_email" in schema["function"]["parameters"]["properties"]

    # Reject invalid email or blank fields
    bad_email = await tool.run_with_guard(
        {
            "recipient_email": "not-an-email",
            "company_name": "Retool",
            "subject": "Quick question",
            "body": "Hello team",
        }
    )
    assert bad_email.success is False
    assert "Invalid recipient_email" in (bad_email.error or "")

    bad_blank = await tool.run_with_guard(
        {
            "recipient_email": "vp@retool.com",
            "company_name": "Retool",
            "subject": "   ",
            "body": "Hello team",
        }
    )
    assert bad_blank.success is False

    # Valid draft execution
    ok = await tool.run_with_guard(
        {
            "recipient_email": " vp@retool.com ",
            "recipient_name": "  Alex Rivera ",
            "company_name": "Retool",
            "subject": "Scaling internal developer workflows",
            "body": "Saw your internal tooling platform launch.",
            "citing_urls": ["https://retool.com", "  "],
        }
    )
    assert ok.success is True
    assert ok.data["status"] == "drafted"
    assert ok.data["recipient_email"] == "vp@retool.com"
    assert ok.data["recipient_name"] == "Alex Rivera"
    assert ok.data["citing_urls"] == ["https://retool.com"]
    assert ok.data["word_count"] == 6


@pytest.mark.asyncio
async def test_send_outreach_email_schema_is_pure_and_requires_approval():
    """SendOutreachEmailTool exposes no DB internals in schema and enforces permission + approval."""
    recorder = RecordingOutreachChannel()
    send_tool = SendOutreachEmailTool(channel=recorder)

    assert send_tool.permission_level == ToolPermissionLevel.WRITE_ACTION
    assert send_tool.requires_approval is True

    schema = send_tool.to_openai_schema()
    props = schema["function"]["parameters"]["properties"]
    assert set(props.keys()) == {
        "recipient_email",
        "subject",
        "body",
        "recipient_name",
        "channel",
    }

    reg = ToolRegistry()
    reg.register(send_tool)

    args = {
        "recipient_email": "cto@stripe.com",
        "subject": "Payment compliance automation",
        "body": "We can streamline enterprise onboarding.",
    }

    # 1. Blocked under READ_ONLY permission
    denied_perm = await reg.execute_tool(
        "send_outreach_email",
        args,
        authorized_permission_level=ToolPermissionLevel.READ_ONLY,
        is_approved=True,
    )
    assert denied_perm.success is False
    assert "Permission denied" in (denied_perm.error or "")
    assert len(recorder.sent_messages) == 0

    # 2. Blocked under WRITE_ACTION without is_approved=True
    denied_approval = await reg.execute_tool(
        "send_outreach_email",
        args,
        authorized_permission_level=ToolPermissionLevel.WRITE_ACTION,
        is_approved=False,
    )
    assert denied_approval.success is False
    assert "Approval required" in (denied_approval.error or "")
    assert len(recorder.sent_messages) == 0

    # 3. Succeeds when WRITE_ACTION + is_approved=True
    ok = await reg.execute_tool(
        "send_outreach_email",
        args,
        authorized_permission_level=ToolPermissionLevel.WRITE_ACTION,
        is_approved=True,
    )
    assert ok.success is True
    assert ok.data["status"] == "sent"
    assert ok.data["provider_message_id"] == "msg_recorded_001"
    assert ok.data["simulated"] is False
    assert len(recorder.sent_messages) == 1


@pytest.mark.asyncio
async def test_send_outreach_email_default_simulated_channel_and_registry_filtering():
    """Default SendOutreachEmailTool uses SimulatedOutreachChannel and stays hidden under READ_ONLY."""
    reg = get_default_registry()
    assert reg.has("draft_outreach_email") is True
    assert reg.has("send_outreach_email") is True

    # Default READ_ONLY + exclude_approval_required hides send_outreach_email
    read_only_names = [
        s["function"]["name"]
        for s in reg.get_openai_tools(
            permission_filter=ToolPermissionLevel.READ_ONLY,
            exclude_approval_required=True,
        )
    ]
    assert "draft_outreach_email" in read_only_names
    assert "send_outreach_email" not in read_only_names

    # Full WRITE_ACTION without exclude_approval_required advertises send_outreach_email
    all_names = [
        s["function"]["name"] for s in reg.get_openai_tools(exclude_approval_required=False)
    ]
    assert "send_outreach_email" in all_names

    # Simulated default channel execution
    res = await reg.execute_tool(
        "send_outreach_email",
        {
            "recipient_email": "lead@acme.com",
            "subject": "Intro",
            "body": "Hi there",
            "channel": " EMAIL ",
        },
        authorized_permission_level=ToolPermissionLevel.WRITE_ACTION,
        is_approved=True,
    )
    assert res.success is True
    assert res.data["simulated"] is True
    assert res.data["channel"] == "email"
    assert res.data["provider_message_id"].startswith("msg_")
