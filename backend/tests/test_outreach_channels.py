"""Tests for Resend/SMTP outreach channels, ContextVar idempotency, domain allowlists, and dispatch history API."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import AsyncClient

from app.agent.tools.outreach import (
    DraftOutreachEmailTool,
    ResendOutreachChannel,
    SendOutreachEmailTool,
    SMTPOutreachChannel,
    build_outreach_channel,
    get_dispatch_idempotency_key,
    reset_dispatch_idempotency_key,
    set_dispatch_idempotency_key,
)
from app.core.config import Settings, get_settings
from app.llm import LLMResponse, ToolCallPayload


def test_outreach_config_fail_closed_validation():
    """Real outreach channels require sender credentials and staging/prod allowlist or opt-in."""
    with pytest.raises(ValueError, match="resend_api_key"):
        Settings(outreach_channel="resend", outreach_from_email="sales@acme.test")

    with pytest.raises(ValueError, match="smtp_host"):
        Settings(outreach_channel="smtp", outreach_from_email="sales@acme.test")

    with pytest.raises(ValueError, match="outreach_allowed_recipient_domains"):
        Settings(
            environment="production",
            auth_enabled=True,
            jwt_secret_key="prod-secret-key",
            gemini_api_key="AIzaProdKey",
            outreach_channel="resend",
            outreach_from_email="sales@acme.test",
            resend_api_key="re_test_123",
        )

    ok_allowlist = Settings(
        environment="production",
        auth_enabled=True,
        jwt_secret_key="prod-secret-key",
        gemini_api_key="AIzaProdKey",
        outreach_channel="resend",
        outreach_from_email="sales@acme.test",
        resend_api_key="re_test_123",
        outreach_allowed_recipient_domains=["sandbox.acme.test"],
    )
    assert isinstance(build_outreach_channel(ok_allowlist), ResendOutreachChannel)

    ok_smtp = Settings(
        environment="staging",
        auth_enabled=True,
        jwt_secret_key="stg-secret-key",
        gemini_api_key="AIzaStgKey",
        outreach_channel="smtp",
        outreach_from_email="sales@acme.test",
        smtp_host="smtp.acme.test",
        outreach_allow_all_domains=True,
    )
    assert isinstance(build_outreach_channel(ok_smtp), SMTPOutreachChannel)


@pytest.mark.asyncio
async def test_resend_channel_sends_idempotency_header_via_contextvar():
    """ResendOutreachChannel posts JSON payload and forwards the scoped ContextVar Idempotency-Key."""
    captured: dict = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"id": "re_msg_999"})

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient

    def _mock_client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    ch = ResendOutreachChannel(
        api_key="re_live_secret",
        from_email="sdr@prospectiq.test",
        from_name="Alex from ProspectIQ",
    )
    token = set_dispatch_idempotency_key("idem-key-12345")
    try:
        with patch("app.agent.tools.outreach.httpx.AsyncClient", side_effect=_mock_client_factory):
            res = await ch.send_email(
                recipient_email="buyer@target.test",
                recipient_name="Jamie Buyer",
                subject="Quick Question",
                body="Saw your recent API launch.",
            )
    finally:
        reset_dispatch_idempotency_key(token)

    assert get_dispatch_idempotency_key() is None
    assert res.provider_message_id == "re_msg_999"
    assert res.simulated is False
    assert captured["headers"]["idempotency-key"] == "idem-key-12345"
    assert captured["headers"]["authorization"] == "Bearer re_live_secret"
    assert captured["body"]["subject"] == "Quick Question"
    assert captured["body"]["to"] == ["Jamie Buyer <buyer@target.test>"]


@pytest.mark.asyncio
async def test_smtp_channel_starttls_login_and_send():
    """SMTPOutreachChannel constructs EmailMessage, invokes STARTTLS/login, and returns message id."""
    smtp_inst = MagicMock()
    smtp_cm = MagicMock()
    smtp_cm.__enter__.return_value = smtp_inst
    smtp_cm.__exit__.return_value = False

    ch = SMTPOutreachChannel(
        host="smtp.example.test",
        port=587,
        from_email="sdr@prospectiq.test",
        username="smtp-user",
        password="smtp-password",
        use_tls=True,
    )
    with patch("app.agent.tools.outreach.smtplib.SMTP", return_value=smtp_cm) as smtp_cls:
        res = await ch.send_email(
            recipient_email="buyer@target.test",
            subject="SMTP Hello",
            body="Testing SMTP delivery",
        )

    smtp_cls.assert_called_once_with("smtp.example.test", 587, timeout=10.0)
    smtp_inst.starttls.assert_called_once()
    smtp_inst.login.assert_called_once_with("smtp-user", "smtp-password")
    smtp_inst.send_message.assert_called_once()
    sent_msg = smtp_inst.send_message.call_args[0][0]
    assert sent_msg["Subject"] == "SMTP Hello"
    assert sent_msg["To"] == "buyer@target.test"
    assert res.simulated is False
    assert len(res.provider_message_id) > 5


@pytest.mark.asyncio
async def test_domain_allowlist_blocks_draft_and_send(monkeypatch):
    """OUTREACH_ALLOWED_RECIPIENT_DOMAINS blocks disallowed domains early in Draft and Send tools."""
    monkeypatch.setenv("OUTREACH_ALLOWED_RECIPIENT_DOMAINS", '["sandbox.test"]')
    get_settings.cache_clear()

    draft_tool = DraftOutreachEmailTool()
    bad_draft = await draft_tool.run_with_guard(
        {
            "recipient_email": "ceo@external.com",
            "company_name": "External Inc",
            "subject": "Hi",
            "body": "Body",
        }
    )
    assert bad_draft.success is False
    assert "OUTREACH_ALLOWED_RECIPIENT_DOMAINS" in (bad_draft.error or "")

    send_tool = SendOutreachEmailTool()
    bad_send = await send_tool.run_with_guard(
        {
            "recipient_email": "ceo@external.com",
            "subject": "Hi",
            "body": "Body",
        }
    )
    assert bad_send.success is False
    assert "OUTREACH_ALLOWED_RECIPIENT_DOMAINS" in (bad_send.error or "")

    ok_draft = await draft_tool.run_with_guard(
        {
            "recipient_email": "qa@SANDBOX.TEST",
            "company_name": "Sandbox Co",
            "subject": "Hi",
            "body": "Body",
        }
    )
    assert ok_draft.success is True


@pytest.mark.asyncio
async def test_outreach_dispatches_endpoint_and_contextvar_flow(client: AsyncClient, monkeypatch):
    """
    End-to-end HITL approval forwards ContextVar idempotency_key to configured channel,
    and GET /api/outreach/dispatches returns tenant-isolated audit records.
    """
    keys = [
        {"key": "op-a", "principal_id": "op-a", "role": "operator", "tenant_id": "t-alpha"},
        {"key": "rev-a", "principal_id": "rev-a", "role": "reviewer", "tenant_id": "t-alpha"},
        {"key": "vw-b", "principal_id": "vw-b", "role": "viewer", "tenant_id": "t-beta"},
    ]
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROSPECTIQ_API_KEYS", json.dumps(keys))
    monkeypatch.setenv("OUTREACH_CHANNEL", "resend")
    monkeypatch.setenv("OUTREACH_FROM_EMAIL", "sdr@prospectiq.test")
    monkeypatch.setenv("RESEND_API_KEY", "re_key_test")
    get_settings.cache_clear()

    seen_headers: dict = {}

    def _resend_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(200, json={"id": "re_e2e_101"})

    real_client = httpx.AsyncClient

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_resend_handler)
        return real_client(*args, **kwargs)

    step1 = LLMResponse(
        request_id="req_out_1",
        content=None,
        tool_calls=[
            ToolCallPayload(
                id="call_o1",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "lead@alpha.test",
                    "subject": "Intro",
                    "body": "Nice work!",
                    "channel": "email",
                },
            )
        ],
        model="gemini-test",
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        latency_ms=5.0,
    )
    step2 = LLMResponse(
        request_id="req_out_2",
        content="Dispatched.",
        tool_calls=[],
        model="gemini-test",
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        latency_ms=5.0,
    )

    with patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step1])):
        run_resp = await client.post(
            "/api/agent/run",
            json={
                "goal": "Email Alpha Co lead",
                "company_name": "Alpha Co",
                "allow_write_tools": True,
            },
            headers={"X-API-Key": "op-a"},
        )
    assert run_resp.status_code == 200
    task_id = run_resp.json()["task_id"]
    exec_id = run_resp.json()["pending_approvals"][0]["tool_execution_id"]

    with (
        patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step2])),
        patch("app.agent.tools.outreach.httpx.AsyncClient", side_effect=_mock_client),
    ):
        apr = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": exec_id},
            headers={"X-API-Key": "rev-a"},
        )
    assert apr.status_code == 200
    assert seen_headers.get("idempotency-key")

    # Tenant Alpha sees the dispatched record
    list_a = await client.get("/api/outreach/dispatches", headers={"X-API-Key": "op-a"})
    assert list_a.status_code == 200
    items_a = list_a.json()
    assert len(items_a) == 1
    assert items_a[0]["status"] == "SENT"
    assert items_a[0]["provider_message_id"] == "re_e2e_101"
    assert items_a[0]["idempotency_key"] == seen_headers["idempotency-key"]

    # Filter works cleanly
    empty_failed = await client.get(
        "/api/outreach/dispatches?status=FAILED", headers={"X-API-Key": "op-a"}
    )
    assert empty_failed.json() == []

    # Cross-tenant Beta sees empty list; unauthenticated returns 401
    list_b = await client.get("/api/outreach/dispatches", headers={"X-API-Key": "vw-b"})
    assert list_b.status_code == 200
    assert list_b.json() == []
    assert (await client.get("/api/outreach/dispatches")).status_code == 401
