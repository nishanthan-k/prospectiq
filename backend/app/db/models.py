import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.roles import UserRole
from app.db.session import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class Session(Base):
    """Persistent conversational research session for a target prospect."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("sess"))
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    company_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    domain: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    context: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, default=dict, nullable=False
    )
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    created_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    tasks: Mapped[list["Task"]] = relationship(
        "Task", back_populates="session", cascade="all, delete-orphan"
    )
    memories: Mapped[list["SessionMemory"]] = relationship(
        "SessionMemory", back_populates="session", cascade="all, delete-orphan"
    )


class Task(Base):
    """Persistent agent execution task with worker lease and lifecycle tracking."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("task"))
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False, index=True)
    locked_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    max_steps: Mapped[int] = mapped_column(Integer, default=6, nullable=False)
    steps_taken: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    allow_write_tools: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    allowed_tools: Mapped[Optional[list[str]]] = mapped_column(JSON, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    initial_messages: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    final_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    session: Mapped["Session"] = relationship("Session", back_populates="tasks")
    steps: Mapped[list["TaskStep"]] = relationship(
        "TaskStep",
        back_populates="task",
        cascade="all, delete-orphan",
        order_by="TaskStep.step_index",
    )
    tool_executions: Mapped[list["ToolExecution"]] = relationship(
        "ToolExecution", back_populates="task", cascade="all, delete-orphan"
    )
    outreach_dispatches: Mapped[list["OutreachDispatch"]] = relationship(
        "OutreachDispatch", back_populates="task", cascade="all, delete-orphan"
    )


class TaskStep(Base):
    """Per-turn reasoning checkpoint storing exact OpenAI/Gemini protocol messages."""

    __tablename__ = "task_steps"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("step"))
    task_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    assistant_message: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    tool_messages: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    task: Mapped["Task"] = relationship("Task", back_populates="steps")
    tool_executions: Mapped[list["ToolExecution"]] = relationship(
        "ToolExecution", back_populates="step", cascade="all, delete-orphan"
    )


class ToolExecution(Base):
    """Granular tool execution audit log with idempotency key and state machine."""

    __tablename__ = "tool_executions"
    __table_args__ = (Index("ix_tool_executions_idempotency_key", "idempotency_key"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("tcall"))
    task_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_id: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("task_steps.id", ondelete="CASCADE"), nullable=True, index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_call_id: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    is_idempotent: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    input_arguments: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    output_payload: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    permission_level: Mapped[str] = mapped_column(String(32), default="read_only", nullable=False)
    approval_status: Mapped[str] = mapped_column(String(32), default="NONE", nullable=False)
    approved_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    rejection_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_arguments: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    task: Mapped["Task"] = relationship("Task", back_populates="tool_executions")
    step: Mapped[Optional["TaskStep"]] = relationship("TaskStep", back_populates="tool_executions")
    outreach_dispatch: Mapped[Optional["OutreachDispatch"]] = relationship(
        "OutreachDispatch",
        back_populates="tool_execution",
        cascade="all, delete-orphan",
        uselist=False,
    )


class OutreachDispatch(Base):
    """Transactional outbox record enforcing at-most-once outreach dispatches."""

    __tablename__ = "outreach_dispatches"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("disp"))
    task_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tool_execution_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("tool_executions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    recipient_email: Mapped[str] = mapped_column(String(320), nullable=False)
    subject: Mapped[str] = mapped_column(String(500), nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    channel: Mapped[str] = mapped_column(String(64), default="email", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="SENDING", nullable=False, index=True)
    provider_message_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    task: Mapped["Task"] = relationship("Task", back_populates="outreach_dispatches")
    tool_execution: Mapped["ToolExecution"] = relationship(
        "ToolExecution", back_populates="outreach_dispatch"
    )


class SessionMemory(Base):
    """Grounded working memory fact with source provenance and confidence."""

    __tablename__ = "session_memories"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "memory_type",
            "key",
            name="uq_session_memories_session_type_key",
        ),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("mem"))
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    memory_type: Mapped[str] = mapped_column(String(64), nullable=False)
    key: Mapped[str] = mapped_column(String(255), nullable=False)
    value: Mapped[Any] = mapped_column(JSON, default=dict, nullable=False)
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    source_quote: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    session: Mapped["Session"] = relationship("Session", back_populates="memories")


class ApiKey(Base):
    """Persisted API key record storing SHA-256 hash, RBAC role, and tenant ownership."""

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("key"))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    principal_id: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default=UserRole.OPERATOR.value, nullable=False)
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )


class User(Base):
    """Persisted dashboard user account with salted scrypt password hash, role, and tenant."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("usr"))
    username: Mapped[str] = mapped_column(String(120), unique=True, nullable=False, index=True)
    email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        String(32),
        default=UserRole.OPERATOR.value,
        server_default=UserRole.OPERATOR.value,
        nullable=False,
    )
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )


class IcpProfile(Base):
    """Tenant-scoped Ideal Customer Profile used for qualification and batch campaigns."""

    __tablename__ = "icp_profiles"
    __table_args__ = (UniqueConstraint("tenant_id", "name", name="uq_icp_profiles_tenant_name"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("icp"))
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    criteria: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    value_proposition: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    default_outreach_tone: Mapped[str] = mapped_column(
        String(64), default="consultative", server_default="consultative", nullable=False
    )
    created_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )


class Campaign(Base):
    """Multi-lead autonomous prospecting campaign owned by a tenant."""

    __tablename__ = "campaigns"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("cmp"))
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    icp_profile_id: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("icp_profiles.id", ondelete="SET NULL"), nullable=True
    )
    icp_criteria_snapshot: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    value_proposition_snapshot: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    outreach_tone_snapshot: Mapped[str] = mapped_column(
        String(64), default="consultative", server_default="consultative", nullable=False
    )
    goal_template: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    allow_write_tools: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true", nullable=False
    )
    max_steps_per_lead: Mapped[int] = mapped_column(
        Integer, default=6, server_default="6", nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(32), default="QUEUED", server_default="QUEUED", nullable=False, index=True
    )
    created_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    leads: Mapped[list["CampaignLead"]] = relationship(
        "CampaignLead",
        back_populates="campaign",
        cascade="all, delete-orphan",
        order_by="CampaignLead.created_at",
    )


class CampaignLead(Base):
    """Per-company prospect record tracked within a batch Campaign."""

    __tablename__ = "campaign_leads"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: _new_id("lead"))
    campaign_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False, index=True
    )
    tenant_id: Mapped[str] = mapped_column(
        String(128), default="default", server_default="default", nullable=False, index=True
    )
    company_name: Mapped[str] = mapped_column(String(255), nullable=False)
    domain: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    recipient_email: Mapped[Optional[str]] = mapped_column(String(320), nullable=True)
    recipient_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    task_id: Mapped[Optional[str]] = mapped_column(
        String(32), ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), default="QUEUED", server_default="QUEUED", nullable=False, index=True
    )
    fit_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    qualification_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    campaign: Mapped["Campaign"] = relationship("Campaign", back_populates="leads")
