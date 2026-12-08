from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_check(client: AsyncClient):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "app": "ProspectIQ"}


@pytest.mark.asyncio
async def test_readiness_check_returns_200_and_503_on_db_error(client: AsyncClient):
    with patch("app.api.health.check_db_connection", new=AsyncMock(return_value=True)):
        ok_resp = await client.get("/ready")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"status": "ready", "checks": {"database": "ok"}}

    with patch(
        "app.api.health.check_db_connection",
        new=AsyncMock(side_effect=RuntimeError("connection refused")),
    ):
        fail_resp = await client.get("/ready")
    assert fail_resp.status_code == 503
    assert fail_resp.json() == {"status": "not_ready", "checks": {"database": "error"}}
