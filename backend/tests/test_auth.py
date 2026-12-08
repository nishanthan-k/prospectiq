import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import AsyncClient

from app.core.config import get_settings
from app.db.repositories.task_repo import TaskRepository
from app.llm import LLMResponse, ToolCallPayload


def _configure_bootstrap_auth(monkeypatch, *, extra_keys: list[dict] | None = None) -> None:
    keys = [
        {
            "key": "piq-viewer-a",
            "principal_id": "viewer-a@acme.test",
            "role": "viewer",
            "tenant_id": "tenant-a",
        },
        {
            "key": "piq-operator-a",
            "principal_id": "operator-a@acme.test",
            "role": "operator",
            "tenant_id": "tenant-a",
        },
        {
            "key": "piq-reviewer-a",
            "principal_id": "reviewer-a@acme.test",
            "role": "reviewer",
            "tenant_id": "tenant-a",
        },
        {
            "key": "piq-admin-default",
            "principal_id": "admin@platform.test",
            "role": "admin",
            "tenant_id": "default",
        },
        {
            "key": "piq-operator-b",
            "principal_id": "operator-b@beta.test",
            "role": "operator",
            "tenant_id": "tenant-b",
        },
        {
            "key": "piq-reviewer-b",
            "principal_id": "reviewer-b@beta.test",
            "role": "reviewer",
            "tenant_id": "tenant-b",
        },
    ]
    if extra_keys:
        keys.extend(extra_keys)
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("PROSPECTIQ_API_KEYS", json.dumps(keys))
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-super-secret-key-at-least-32-bytes")
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_auth_required_and_rbac_tiers(client: AsyncClient, monkeypatch):
    """AUTH_ENABLED=true blocks unauthenticated calls (401) and enforces 4-tier RBAC (403)."""
    _configure_bootstrap_auth(monkeypatch)

    # Health probe remains public
    health_resp = await client.get("/health")
    assert health_resp.status_code == 200

    # Unauthenticated calls fail closed with 401
    for method, path in [
        ("GET", "/api/auth/me"),
        ("GET", "/api/sessions"),
        ("GET", "/api/approvals/pending"),
        ("POST", "/api/sessions"),
        ("POST", "/api/agent/run"),
    ]:
        r = await client.request(method, path, json={} if method == "POST" else None)
        assert r.status_code == 401, f"{method} {path} returned {r.status_code}"

    # Viewer identity check & read allowed, mutations blocked (403)
    me = await client.get("/api/auth/me", headers={"X-API-Key": "piq-viewer-a"})
    assert me.status_code == 200
    assert me.json()["role"] == "viewer"
    assert me.json()["tenant_id"] == "tenant-a"

    assert (
        await client.get("/api/sessions", headers={"X-API-Key": "piq-viewer-a"})
    ).status_code == 200
    assert (
        await client.post(
            "/api/sessions",
            json={"title": "Blocked"},
            headers={"X-API-Key": "piq-viewer-a"},
        )
    ).status_code == 403
    assert (
        await client.post(
            "/api/auth/keys",
            json={"name": "k", "principal_id": "x"},
            headers={"X-API-Key": "piq-viewer-a"},
        )
    ).status_code == 403

    # Operator can create session and run inside session, but cannot approve or mint keys
    sess_resp = await client.post(
        "/api/sessions",
        json={"title": "Tenant A Session", "company_name": "Acme"},
        headers={"X-API-Key": "piq-operator-a"},
    )
    assert sess_resp.status_code == 201
    sess_id = sess_resp.json()["id"]
    assert sess_resp.json()["tenant_id"] == "tenant-a"
    assert sess_resp.json()["created_by"] == "operator-a@acme.test"

    assert (
        await client.post(
            f"/api/sessions/{sess_id}/agent/run",
            json={"goal": "Quick note"},
            headers={"X-API-Key": "piq-viewer-a"},
        )
    ).status_code == 403
    assert (
        await client.post(
            "/api/tasks/task_missing/approve",
            json={"tool_execution_id": "exec_missing"},
            headers={"X-API-Key": "piq-operator-a"},
        )
    ).status_code == 403

    # Reviewer cannot call admin-only lease sweep or key management
    assert (
        await client.post(
            "/api/workflows/sweep-leases",
            headers={"X-API-Key": "piq-reviewer-a"},
        )
    ).status_code == 403
    assert (
        await client.post(
            "/api/auth/keys",
            json={"name": "k", "principal_id": "x"},
            headers={"X-API-Key": "piq-reviewer-a"},
        )
    ).status_code == 403


@pytest.mark.asyncio
async def test_db_api_key_lifecycle_expiry_debouncing_and_revocation(
    client: AsyncClient, monkeypatch
):
    """DB-backed API keys authenticate, populate debounced last_used_at, expire cleanly, and revoke immediately."""
    _configure_bootstrap_auth(monkeypatch)

    # Create an active operator key via platform admin
    create_resp = await client.post(
        "/api/auth/keys",
        json={
            "name": "CI Operator Key",
            "principal_id": "ci-bot@acme.test",
            "role": "operator",
            "tenant_id": "tenant-a",
        },
        headers={"X-API-Key": "piq-admin-default"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    raw_key = created["api_key"]
    key_id = created["id"]
    assert raw_key.startswith("piq_")
    assert created["key_prefix"] == raw_key[:12]

    # List keys omits plaintext and hash
    list_resp = await client.get(
        "/api/auth/keys",
        headers={"X-API-Key": "piq-admin-default"},
    )
    assert list_resp.status_code == 200
    assert any(item["id"] == key_id for item in list_resp.json())
    assert "api_key" not in list_resp.json()[0]
    assert "key_hash" not in list_resp.json()[0]

    # Authenticate twice rapidly using DB key (must update last_used_at safely with SQLite naive datetimes)
    me1 = await client.get("/api/auth/me", headers={"X-API-Key": raw_key})
    assert me1.status_code == 200
    assert me1.json()["principal_id"] == "ci-bot@acme.test"
    assert me1.json()["auth_method"] == "api_key"
    assert me1.json()["key_id"] == key_id

    me2 = await client.get("/api/auth/me", headers={"X-API-Key": raw_key})
    assert me2.status_code == 200

    list_after = await client.get(
        "/api/auth/keys",
        headers={"X-API-Key": "piq-admin-default"},
    )
    matched = next(item for item in list_after.json() if item["id"] == key_id)
    assert matched["last_used_at"] is not None

    # Expired key fails with 401
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    exp_resp = await client.post(
        "/api/auth/keys",
        json={
            "name": "Expired Key",
            "principal_id": "old@acme.test",
            "role": "viewer",
            "tenant_id": "tenant-a",
            "expires_at": past,
        },
        headers={"X-API-Key": "piq-admin-default"},
    )
    assert exp_resp.status_code == 201
    exp_raw = exp_resp.json()["api_key"]
    assert (await client.get("/api/auth/me", headers={"X-API-Key": exp_raw})).status_code == 401

    # Revoke active key -> immediate 401
    del_resp = await client.delete(
        f"/api/auth/keys/{key_id}",
        headers={"X-API-Key": "piq-admin-default"},
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["revoked"] is True
    assert (await client.get("/api/auth/me", headers={"X-API-Key": raw_key})).status_code == 401


@pytest.mark.asyncio
async def test_jwt_hs256_and_rs256_validation(client: AsyncClient, monkeypatch):
    """Bearer JWT verification accepts valid HS256/RS256 tokens and rejects expired or bad-audience tokens."""
    _configure_bootstrap_auth(monkeypatch)
    monkeypatch.setenv("JWT_ISSUER", "https://auth.prospectiq.test")
    monkeypatch.setenv("JWT_AUDIENCE", "prospectiq-api")
    get_settings.cache_clear()

    now = datetime.now(timezone.utc)
    valid_hs = jwt.encode(
        {
            "sub": "sso-user@acme.test",
            "role": "reviewer",
            "tenant_id": "tenant-a",
            "iss": "https://auth.prospectiq.test",
            "aud": "prospectiq-api",
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        "unit-test-super-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    resp = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_hs}"})
    assert resp.status_code == 200
    assert resp.json()["principal_id"] == "sso-user@acme.test"
    assert resp.json()["role"] == "reviewer"
    assert resp.json()["auth_method"] == "jwt"

    # Expired token fails 401
    expired_hs = jwt.encode(
        {
            "sub": "sso-user@acme.test",
            "role": "viewer",
            "iss": "https://auth.prospectiq.test",
            "aud": "prospectiq-api",
            "exp": int((now - timedelta(minutes=5)).timestamp()),
        },
        "unit-test-super-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    assert (
        await client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_hs}"})
    ).status_code == 401

    # Wrong audience fails 401
    bad_aud = jwt.encode(
        {
            "sub": "sso-user@acme.test",
            "role": "viewer",
            "iss": "https://auth.prospectiq.test",
            "aud": "other-service",
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        "unit-test-super-secret-key-at-least-32-bytes",
        algorithm="HS256",
    )
    assert (
        await client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_aud}"})
    ).status_code == 401

    # RS256 asymmetric verification with ephemeral RSA keypair
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_pem = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("utf-8")
    )
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    monkeypatch.setenv("JWT_ALGORITHM", "RS256")
    monkeypatch.setenv("JWT_PUBLIC_KEY", pub_pem)
    get_settings.cache_clear()

    valid_rs = jwt.encode(
        {
            "sub": "oidc-admin@acme.test",
            "role": "admin",
            "tenant_id": "tenant-a",
            "iss": "https://auth.prospectiq.test",
            "aud": "prospectiq-api",
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        priv_pem,
        algorithm="RS256",
    )
    rs_resp = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_rs}"})
    assert rs_resp.status_code == 200
    assert rs_resp.json()["principal_id"] == "oidc-admin@acme.test"
    assert rs_resp.json()["role"] == "admin"


@pytest.mark.asyncio
async def test_multi_tenant_isolation_and_authoritative_approved_by(
    client: AsyncClient, monkeypatch
):
    """
    Cross-tenant access returns 404 across sessions/tasks/approvals/agent runs,
    and POST /api/tasks/{id}/approve stamps authoritative principal_id as approved_by.
    """
    _configure_bootstrap_auth(monkeypatch)

    # Tenant A operator triggers a run that pauses for HITL outreach approval
    step_1_llm = LLMResponse(
        request_id="req_test_1",
        content=None,
        tool_calls=[
            ToolCallPayload(
                id="call_send_1",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "buyer@acme.com",
                    "subject": "Quick hello",
                    "body": "Hello from ProspectIQ.",
                    "channel": "email",
                },
            )
        ],
        model="gemini-test",
        prompt_tokens=25,
        completion_tokens=15,
        total_tokens=40,
        latency_ms=10.0,
    )
    step_2_llm = LLMResponse(
        request_id="req_test_2",
        content="Outreach sent successfully.",
        tool_calls=[],
        model="gemini-test",
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        latency_ms=8.0,
    )

    with patch(
        "app.agent.runner.call_llm",
        new=AsyncMock(side_effect=[step_1_llm]),
    ):
        run_resp = await client.post(
            "/api/agent/run",
            json={
                "goal": "Send outreach email to Acme",
                "company_name": "Acme Corp",
                "allow_write_tools": True,
            },
            headers={"X-API-Key": "piq-operator-a"},
        )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    assert run_data["status"] == "WAITING_FOR_APPROVAL"
    sess_id = run_data["session_id"]
    task_id = run_data["task_id"]
    exec_id = run_data["pending_approvals"][0]["tool_execution_id"]

    # Tenant B cannot see Tenant A's session, memories, task, tools, pending approvals, or approve/run in it
    assert (await client.get("/api/sessions", headers={"X-API-Key": "piq-operator-b"})).json() == []
    assert (
        await client.get(f"/api/sessions/{sess_id}", headers={"X-API-Key": "piq-operator-b"})
    ).status_code == 404
    assert (
        await client.get(
            f"/api/sessions/{sess_id}/memories", headers={"X-API-Key": "piq-operator-b"}
        )
    ).status_code == 404
    assert (
        await client.delete(f"/api/sessions/{sess_id}", headers={"X-API-Key": "piq-operator-b"})
    ).status_code == 404
    assert (
        await client.post(
            f"/api/sessions/{sess_id}/agent/run",
            json={"goal": "Hijack session"},
            headers={"X-API-Key": "piq-operator-b"},
        )
    ).status_code == 404
    assert (
        await client.get(f"/api/tasks/{task_id}", headers={"X-API-Key": "piq-operator-b"})
    ).status_code == 404
    assert (
        await client.get(f"/api/tasks/{task_id}/steps", headers={"X-API-Key": "piq-operator-b"})
    ).status_code == 404
    assert (
        await client.get(f"/api/tasks/{task_id}/tools", headers={"X-API-Key": "piq-operator-b"})
    ).status_code == 404
    assert (
        await client.get("/api/approvals/pending", headers={"X-API-Key": "piq-reviewer-b"})
    ).json() == []
    assert (
        await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": exec_id, "reviewer": "spoofed@evil.com"},
            headers={"X-API-Key": "piq-reviewer-b"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/tasks/{task_id}/reject",
            json={"tool_execution_id": exec_id, "reason": "nope"},
            headers={"X-API-Key": "piq-reviewer-b"},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/tasks/{task_id}/cancel",
            json={"reason": "cancel"},
            headers={"X-API-Key": "piq-operator-b"},
        )
    ).status_code == 404

    # Tenant A reviewer approves while attempting to spoof reviewer="spoofed@evil.com"
    with patch(
        "app.agent.runner.call_llm",
        new=AsyncMock(side_effect=[step_2_llm]),
    ):
        approve_resp = await client.post(
            f"/api/tasks/{task_id}/approve",
            json={"tool_execution_id": exec_id, "reviewer": "spoofed@evil.com"},
            headers={"X-API-Key": "piq-reviewer-a"},
        )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "COMPLETED"

    # Verify authoritative approved_by via DB override captured on the app
    from app.db import get_db
    from app.main import app as fastapi_app

    db_gen = fastapi_app.dependency_overrides[get_db]()
    db_sess = await anext(db_gen)
    try:
        ex = await TaskRepository(db_sess).get_tool_execution(exec_id)
        assert ex is not None
        assert ex.approved_by == "reviewer-a@acme.test"
    finally:
        await db_gen.aclose()
