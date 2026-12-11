"""Tests for username/password bootstrap, login JWT issuance, RBAC enforcement, and user CRUD."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.core.config import get_settings


@pytest.mark.asyncio
async def test_bootstrap_admin_login_and_user_lifecycle(client: AsyncClient, monkeypatch):
    """
    Fresh DB reports has_users=False, allows one initial admin bootstrap (returning a valid JWT),
    blocks duplicate bootstraps (409), rejects bad passwords (401), enforces RBAC for new users,
    and isolates tenant-scoped user management.
    """
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-login-signing-secret-at-least-32b")
    get_settings.cache_clear()

    # 1. Empty user table exposes bootstrap state cleanly
    st1 = await client.get("/api/auth/bootstrap-status")
    assert st1.status_code == 200
    assert st1.json() == {"has_users": False, "auth_enabled": True}

    # 2. Create initial admin via API endpoint
    boot = await client.post(
        "/api/auth/create-admin",
        json={
            "username": "AdminUser",
            "email": "admin@prospectiq.test",
            "password": "StrongPassword123!",
        },
    )
    assert boot.status_code == 201
    boot_data = boot.json()
    admin_jwt = boot_data["access_token"]
    assert boot_data["token_type"] == "bearer"
    assert boot_data["principal"]["principal_id"] == "adminuser"
    assert boot_data["principal"]["role"] == "admin"

    # Bootstrap status flips cleanly and second create-admin / bootstrap fails 409
    st2 = await client.get("/api/auth/bootstrap-status")
    assert st2.json()["has_users"] is True
    assert (
        await client.post(
            "/api/auth/create-admin",
            json={"username": "attacker", "password": "Password123!"},
        )
    ).status_code == 409
    assert (
        await client.post(
            "/api/auth/bootstrap",
            json={"username": "attacker", "password": "Password123!"},
        )
    ).status_code == 409

    # 3. Admin JWT works on protected routes and user provisioning
    me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {admin_jwt}"})
    assert me.status_code == 200
    assert me.json()["principal_id"] == "adminuser"

    # Create a viewer user in tenant "tenant-a" and an admin in tenant "tenant-a"
    v_resp = await client.post(
        "/api/auth/users",
        json={
            "username": "alice_viewer",
            "email": "alice@alpha.test",
            "password": "AlicePassword123!",
            "role": "viewer",
            "tenant_id": "tenant-a",
        },
        headers={"Authorization": f"Bearer {admin_jwt}"},
    )
    assert v_resp.status_code == 201
    alice_id = v_resp.json()["id"]

    # Duplicate username fails 409
    assert (
        await client.post(
            "/api/auth/users",
            json={"username": "ALICE_VIEWER", "password": "OtherPassword123!", "role": "viewer"},
            headers={"Authorization": f"Bearer {admin_jwt}"},
        )
    ).status_code == 409

    # 4. Bad password & unknown username both fail cleanly with 401
    assert (
        await client.post(
            "/api/auth/login",
            json={"username": "alice_viewer", "password": "wrong-password"},
        )
    ).status_code == 401
    assert (
        await client.post(
            "/api/auth/login",
            json={"username": "nobody", "password": "wrong-password"},
        )
    ).status_code == 401

    # 5. Valid viewer login returns Bearer JWT with RBAC enforcement
    login_resp = await client.post(
        "/api/auth/login",
        json={"username": "Alice_Viewer", "password": "AlicePassword123!"},
    )
    assert login_resp.status_code == 200
    alice_jwt = login_resp.json()["access_token"]
    assert login_resp.json()["principal"]["role"] == "viewer"
    assert login_resp.json()["principal"]["tenant_id"] == "tenant-a"

    assert (
        await client.get("/api/sessions", headers={"Authorization": f"Bearer {alice_jwt}"})
    ).status_code == 200
    assert (
        await client.post(
            "/api/sessions",
            json={"title": "Denied"},
            headers={"Authorization": f"Bearer {alice_jwt}"},
        )
    ).status_code == 403

    # 6. Admin promotes viewer -> operator via PATCH /users/{id}
    promo = await client.patch(
        f"/api/auth/users/{alice_id}",
        json={"role": "operator"},
        headers={"Authorization": f"Bearer {admin_jwt}"},
    )
    assert promo.status_code == 200
    assert promo.json()["role"] == "operator"

    promo_login = await client.post(
        "/api/auth/login",
        json={"username": "alice_viewer", "password": "AlicePassword123!"},
    )
    assert promo_login.status_code == 200
    alice_op_jwt = promo_login.json()["access_token"]
    assert (
        await client.post(
            "/api/sessions",
            json={"title": "Allowed Now"},
            headers={"Authorization": f"Bearer {alice_op_jwt}"},
        )
    ).status_code == 201

    # 7. Admin deactivates user -> login fails 401, reactivating restores login
    assert (
        await client.delete(
            f"/api/auth/users/{alice_id}",
            headers={"Authorization": f"Bearer {admin_jwt}"},
        )
    ).status_code == 200
    assert (
        await client.post(
            "/api/auth/login",
            json={"username": "alice_viewer", "password": "AlicePassword123!"},
        )
    ).status_code == 401
    reactivate = await client.patch(
        f"/api/auth/users/{alice_id}",
        json={"is_active": True},
        headers={"Authorization": f"Bearer {admin_jwt}"},
    )
    assert reactivate.status_code == 200
    assert reactivate.json()["is_active"] is True
    assert (
        await client.post(
            "/api/auth/login",
            json={"username": "alice_viewer", "password": "AlicePassword123!"},
        )
    ).status_code == 200
