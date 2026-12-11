"""Canonical RBAC role definitions shared across config, auth, persistence, and API schemas."""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    """Supported RBAC roles ordered from lowest to highest privilege."""

    VIEWER = "viewer"
    OPERATOR = "operator"
    REVIEWER = "reviewer"
    ADMIN = "admin"


ROLE_LEVELS: dict[str, int] = {
    UserRole.VIEWER: 1,
    UserRole.OPERATOR: 2,
    UserRole.REVIEWER: 3,
    UserRole.ADMIN: 4,
}
