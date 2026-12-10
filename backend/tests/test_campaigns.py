"""Tests for batch prospecting campaign orchestration, ICP threading, recipient_email gate, and post-HITL sync."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient

from app.core.config import get_settings
from app.db import TaskRepository, get_db
from app.llm import LLMRequest, LLMResponse, ToolCallPayload
from app.main import app as fastapi_app


def _setup_campaign_auth(monkeypatch) -> None:
    keys = [
        {"key": "op-a", "principal_id": "op-a", "role": "operator", "tenant_id": "alpha"},
        {"key": "rev-a", "principal_id": "rev-a", "role": "reviewer", "tenant_id": "alpha"},
        {"key": "op-b", "principal_id": "op-b", "role": "operator", "tenant_id": "beta"},
    ]
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROSPECTIQ_API_KEYS", json.dumps(keys))
    monkeypatch.setenv("CAMPAIGN_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("CAMPAIGN_LLM_RPM", "0")
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_campaign_pipeline_icp_threading_email_gate_and_hitl_sync(
    client: AsyncClient, monkeypatch
):
    """
    End-to-end batch campaign verifies:
    - Custom ICP criteria & value proposition are threaded into agent prompts
    - Lead with recipient_email & fit reaches WAITING_FOR_APPROVAL -> PAUSED_FOR_APPROVAL
    - Lead missing recipient_email runs qualification-only (write tools disabled)
    - Disqualified lead stops cleanly without outreach
    - Cross-tenant campaign access returns 404
    - Reviewer approval syncs CampaignLead and parent Campaign to COMPLETED
    """
    _setup_campaign_auth(monkeypatch)

    icp_resp = await client.post(
        "/api/icp-profiles",
        json={
            "name": "DevTools ICP",
            "criteria": ["Developer APIs", "Cloud platform"],
            "value_proposition": "Ship 3x faster prospecting",
            "default_outreach_tone": "direct",
        },
        headers={"X-API-Key": "op-a"},
    )
    assert icp_resp.status_code == 201
    icp_id = icp_resp.json()["id"]

    seen_prompts: list[str] = []
    seen_tool_sets: list[list[str]] = []

    async def _fake_call_llm(req: LLMRequest) -> LLMResponse:
        first_user = next(
            (str(m.get("content", "")) for m in req.messages if m.get("role") == "user"),
            "",
        )
        seen_prompts.append(first_user)
        tool_names = [t["function"]["name"] for t in (req.tools or [])]
        seen_tool_sets.append(tool_names)

        has_tool_results = any(m.get("role") == "tool" for m in req.messages)
        if "Acme APIs" in first_user:
            if not has_tool_results:
                return LLMResponse(
                    request_id=req.request_id,
                    content=None,
                    tool_calls=[
                        ToolCallPayload(
                            id="c_acme_eval",
                            name="evaluate_lead_fit",
                            arguments={
                                "company_name": "Acme APIs",
                                "offerings_summary": "Developer APIs and cloud platform infrastructure.",
                                "target_criteria": ["Developer APIs", "Cloud platform"],
                            },
                        )
                    ],
                    model="gemini-test",
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    latency_ms=2.0,
                )
            tool_count = sum(1 for m in req.messages if m.get("role") == "tool")
            if tool_count == 1:
                return LLMResponse(
                    request_id=req.request_id,
                    content=None,
                    tool_calls=[
                        ToolCallPayload(
                            id="c_acme_send",
                            name="send_outreach_email",
                            arguments={
                                "recipient_email": "cto@acme-apis.test",
                                "subject": "API synergy",
                                "body": "Ship 3x faster prospecting with us.",
                                "channel": "email",
                            },
                        )
                    ],
                    model="gemini-test",
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                    latency_ms=2.0,
                )
            return LLMResponse(
                request_id=req.request_id,
                content="Approved outreach delivered to Acme APIs.",
                tool_calls=[],
                model="gemini-test",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                latency_ms=2.0,
            )

        if "NoEmail Cloud" in first_user:
            # Verify write tools were stripped because recipient_email is None
            assert "send_outreach_email" not in tool_names
            return LLMResponse(
                request_id=req.request_id,
                content="NoEmail Cloud runs a Cloud platform and Developer APIs stack.",
                tool_calls=[],
                model="gemini-test",
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                latency_ms=2.0,
            )

        # Bakery Co -> disqualified against DevTools ICP
        return LLMResponse(
            request_id=req.request_id,
            content="Bakery Co sells sourdough bread locally.",
            tool_calls=[],
            model="gemini-test",
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
            latency_ms=2.0,
        )

    with patch("app.agent.runner.call_llm", side_effect=_fake_call_llm):
        create_cmp = await client.post(
            "/api/campaigns",
            json={
                "name": "Q4 Outbound Wave",
                "icp_profile_id": icp_id,
                "allow_write_tools": True,
                "leads": [
                    {
                        "company_name": "Acme APIs",
                        "domain": "acme-apis.test",
                        "recipient_email": "cto@acme-apis.test",
                        "recipient_name": "Sam CTO",
                    },
                    {
                        "company_name": "NoEmail Cloud",
                        "domain": "noemail.test",
                    },
                    {
                        "company_name": "Bakery Co",
                        "domain": "bakery.test",
                        "recipient_email": "owner@bakery.test",
                    },
                ],
            },
            headers={"X-API-Key": "op-a"},
        )
        assert create_cmp.status_code == 202
        cmp_id = create_cmp.json()["id"]

        # Poll until background orchestrator settles at PAUSED_FOR_APPROVAL
        detail_payload: dict = {}
        for _ in range(40):
            await asyncio.sleep(0.05)
            d_resp = await client.get(f"/api/campaigns/{cmp_id}", headers={"X-API-Key": "op-a"})
            assert d_resp.status_code == 200
            detail_payload = d_resp.json()
            if detail_payload["status"] == "PAUSED_FOR_APPROVAL":
                break

    assert detail_payload["status"] == "PAUSED_FOR_APPROVAL"
    leads_by_co = {lead["company_name"]: lead for lead in detail_payload["leads"]}
    assert leads_by_co["Acme APIs"]["status"] == "WAITING_FOR_APPROVAL"
    assert leads_by_co["NoEmail Cloud"]["status"] == "COMPLETED"
    assert leads_by_co["Bakery Co"]["status"] == "DISQUALIFIED"

    # Confirm custom ICP value proposition & tone entered the prompt
    assert any("Ship 3x faster prospecting" in p for p in seen_prompts)
    assert any("Preferred Outreach Tone: direct" in p for p in seen_prompts)

    # Cross-tenant isolation check
    assert (await client.get("/api/campaigns", headers={"X-API-Key": "op-b"})).json() == []
    assert (
        await client.get(f"/api/campaigns/{cmp_id}", headers={"X-API-Key": "op-b"})
    ).status_code == 404
    assert (
        await client.post(f"/api/campaigns/{cmp_id}/cancel", headers={"X-API-Key": "op-b"})
    ).status_code == 404

    # Approve Acme APIs outreach -> CampaignLead & parent Campaign transition to COMPLETED
    acme_task_id = leads_by_co["Acme APIs"]["task_id"]
    assert acme_task_id
    db_gen = fastapi_app.dependency_overrides[get_db]()
    db_sess = await anext(db_gen)
    try:
        execs = await TaskRepository(db_sess).get_tool_executions(acme_task_id)
        pending_id = next(e.id for e in execs if e.approval_status == "PENDING")
    finally:
        await db_gen.aclose()

    with patch("app.agent.runner.call_llm", side_effect=_fake_call_llm):
        apr = await client.post(
            f"/api/tasks/{acme_task_id}/approve",
            json={"tool_execution_id": pending_id},
            headers={"X-API-Key": "rev-a"},
        )
    assert apr.status_code == 200
    assert apr.json()["status"] == "COMPLETED"

    final_cmp = await client.get(f"/api/campaigns/{cmp_id}", headers={"X-API-Key": "op-a"})
    assert final_cmp.status_code == 200
    assert final_cmp.json()["status"] == "COMPLETED"
    final_leads = {l_item["company_name"]: l_item for l_item in final_cmp.json()["leads"]}
    assert final_leads["Acme APIs"]["status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_campaign_cancel_stops_leads_cleanly(client: AsyncClient, monkeypatch):
    """POST /api/campaigns/{id}/cancel marks paused/queued leads CANCELLED."""
    _setup_campaign_auth(monkeypatch)

    step1 = LLMResponse(
        request_id="r_cmp_cancel",
        content=None,
        tool_calls=[
            ToolCallPayload(
                id="c_cmp_cancel",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "lead@target.test",
                    "subject": "Hi",
                    "body": "Body",
                    "channel": "email",
                },
            )
        ],
        model="gemini-test",
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        latency_ms=2.0,
    )

    with patch("app.agent.runner.call_llm", new=AsyncMock(side_effect=[step1])):
        resp = await client.post(
            "/api/campaigns",
            json={
                "name": "Cancel Test Wave",
                "allow_write_tools": True,
                "leads": [
                    {
                        "company_name": "Target Co",
                        "domain": "target.test",
                        "recipient_email": "lead@target.test",
                    }
                ],
            },
            headers={"X-API-Key": "op-a"},
        )
        assert resp.status_code == 202
        cmp_id = resp.json()["id"]
        for _ in range(30):
            await asyncio.sleep(0.05)
            d = await client.get(f"/api/campaigns/{cmp_id}", headers={"X-API-Key": "op-a"})
            if d.json()["status"] == "PAUSED_FOR_APPROVAL":
                break

    cancel_resp = await client.post(
        f"/api/campaigns/{cmp_id}/cancel", headers={"X-API-Key": "op-a"}
    )
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "CANCELLED"
    assert cancel_resp.json()["leads"][0]["status"] == "CANCELLED"
