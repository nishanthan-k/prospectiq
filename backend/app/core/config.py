from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.roles import UserRole

ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"

RoleType = UserRole


class ApiKeyBootstrapConfig(BaseModel):
    """Static API key bootstrap entry configured via PROSPECTIQ_API_KEYS."""

    key: Optional[str] = None
    key_hash: Optional[str] = None
    principal_id: str = Field(default="api-user", min_length=1, max_length=255)
    role: UserRole = UserRole.OPERATOR
    tenant_id: str = Field(default="default", min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_key_or_hash_present(self) -> "ApiKeyBootstrapConfig":
        raw_key = (self.key or "").strip()
        raw_hash = (self.key_hash or "").strip()
        if not raw_key and not raw_hash:
            raise ValueError("Bootstrap API key entry must set non-empty 'key' or 'key_hash'")
        return self


class Settings(BaseSettings):
    gemini_api_key: str = Field(default="", description="Google Gemini API Key")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        description="Google AI Studio OpenAI-compatible base URL",
    )
    default_model: str = "gemini-3.1-flash-lite"
    fast_model: str = "gemini-3.1-flash-lite"
    environment: Literal["development", "test", "staging", "production"] = "development"
    host: str = Field(
        default="0.0.0.0",
        validation_alias=AliasChoices("host", "app_host"),
    )
    port: int = Field(
        default=8000,
        validation_alias=AliasChoices("port", "app_port"),
    )
    enable_api_docs: Optional[bool] = Field(
        default=None,
        description="Explicit OpenAPI docs toggle; defaults to False in production",
    )
    log_level: str = "INFO"
    log_format: str = "text"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_retry_min_wait: float = Field(default=1.0, ge=0)
    llm_retry_max_wait: float = Field(default=10.0, ge=0)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/prospectiq",
        description="Async SQLAlchemy database URL (PostgreSQL asyncpg)",
    )
    db_echo: bool = Field(default=False, description="Enable SQLAlchemy SQL query logging")

    # Langfuse Observability (Level 6)
    langfuse_public_key: str = Field(default="", description="Langfuse project public key")
    langfuse_secret_key: str = Field(default="", description="Langfuse project secret key")
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse base URL (Cloud or self-hosted, e.g. http://localhost:3000)",
    )
    langfuse_tracing_enabled: bool = Field(
        default=True,
        description="Master toggle for Langfuse tracing (active only when keys are also set)",
    )
    langfuse_environment: str = Field(
        default="development", description="Telemetry environment tag"
    )
    langfuse_release: str = Field(default="0.1.0", description="Application release/version tag")
    langfuse_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    langfuse_debug: bool = Field(default=False)

    # Evaluation (Level 6)
    eval_judge_model: Optional[str] = Field(
        default=None,
        description="Optional distinct/stronger model for Tier 2 LLM-as-a-judge; falls back to default_model",
    )

    # AuthN / AuthZ & Security Hardening (Level 7)
    auth_enabled: bool = Field(default=True, description="Enforce API Key / Bearer JWT auth")
    prospectiq_api_keys: list[ApiKeyBootstrapConfig] = Field(
        default_factory=list,
        description="Bootstrap static API keys for CI, operators, and automated pipelines",
    )
    jwt_secret_key: str = Field(default="", description="HMAC secret for HS256 JWT verification")
    jwt_public_key: str = Field(default="", description="PEM public key for RS256 JWT verification")
    jwt_algorithm: str = Field(default="HS256", description="JWT signing algorithm")
    jwt_issuer: str = Field(default="prospectiq", description="Expected JWT iss claim")
    jwt_audience: str = Field(default="prospectiq-api", description="Expected JWT aud claim")

    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"],
        description="Allowed CORS origins",
    )
    cors_allow_credentials: bool = Field(default=True)
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["*"],
        description="Allowed Host header patterns; health probes are exempted",
    )

    rate_limit_enabled: bool = Field(default=True)
    rate_limit_backend: Literal["memory", "redis"] = Field(default="memory")
    redis_url: Optional[str] = Field(default=None)
    rate_limit_expensive_rpm: int = Field(default=20, ge=1)
    rate_limit_standard_rpm: int = Field(default=120, ge=1)
    rate_limit_max_tracked_keys: int = Field(default=10_000, ge=100)

    # Metrics & Operational Alerts (Level 7)
    metrics_token: str = Field(
        default="",
        description="Optional DB-free Bearer token protecting GET /metrics",
    )
    alert_webhook_url: str = Field(
        default="",
        description="Optional Slack/Discord/generic incoming webhook URL for ops alerts",
    )
    alert_cooldown_seconds: int = Field(default=300, ge=0)
    ops_watchdog_interval_seconds: int = Field(
        default=60,
        ge=0,
        description="Background lease/SLA watchdog interval in seconds (0 disables watchdog)",
    )
    approval_sla_seconds: int = Field(
        default=14_400,
        ge=1,
        description="Pending HITL approval age threshold in seconds before emitting a SLA alert",
    )

    # Level 8 Outreach Channels, Campaign Concurrency & SSE Streaming
    outreach_channel: Literal["simulated", "resend", "smtp"] = Field(
        default="simulated",
        description="Outbound email transport: 'simulated', 'resend', or 'smtp'",
    )
    outreach_from_email: str = Field(
        default="",
        description="Sender email address for real outbound outreach channels",
    )
    outreach_from_name: str = Field(
        default="ProspectIQ",
        description="Display name used in outbound From headers",
    )
    resend_api_key: str = Field(
        default="",
        description="API key for Resend transactional email API when OUTREACH_CHANNEL=resend",
    )
    smtp_host: str = Field(
        default="",
        description="SMTP relay hostname when OUTREACH_CHANNEL=smtp",
    )
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = Field(default="")
    smtp_password: str = Field(default="")
    smtp_use_tls: bool = Field(default=True)
    outreach_allowed_recipient_domains: list[str] = Field(
        default_factory=list,
        description="Optional recipient domain allowlist for outbound outreach emails",
    )
    outreach_allow_all_domains: bool = Field(
        default=False,
        description="Explicit opt-in allowing real outreach to arbitrary domains in staging/production",
    )
    campaign_max_concurrency: int = Field(
        default=2,
        ge=1,
        le=20,
        description="Maximum concurrent prospect leads processed per replica",
    )
    campaign_llm_rpm: int = Field(
        default=12,
        ge=0,
        le=1000,
        description="Pacing budget (calls/min) across background campaign leads (0 disables pacing)",
    )
    task_event_poll_interval_seconds: float = Field(
        default=0.5,
        ge=0.1,
        le=10.0,
        description="Database tail interval in seconds for GET /api/tasks/{task_id}/events SSE",
    )
    jwt_expire_minutes: int = Field(
        default=480,
        ge=5,
        le=43200,
        description="Access token lifetime in minutes for username/password login",
    )

    @property
    def docs_enabled(self) -> bool:
        if self.enable_api_docs is not None:
            return self.enable_api_docs
        return self.environment != "production"

    @model_validator(mode="after")
    def validate_production_safety(self) -> "Settings":
        if "*" in self.cors_allowed_origins and self.cors_allow_credentials:
            raise ValueError(
                "Wildcard CORS origin '*' cannot be enabled alongside cors_allow_credentials=True"
            )
        if self.environment in ("staging", "production"):
            if not self.auth_enabled:
                raise ValueError("auth_enabled must be True in staging and production")
            has_verifier = bool(
                self.jwt_secret_key.strip()
                or self.jwt_public_key.strip()
                or self.prospectiq_api_keys
            )
            if not has_verifier:
                raise ValueError(
                    "staging and production require at least one configured auth verifier "
                    "(JWT secret/public key or PROSPECTIQ_API_KEYS)"
                )
            clean_gemini = self.gemini_api_key.strip()
            if not clean_gemini or clean_gemini == "your_gemini_api_key_here":
                raise ValueError(
                    "staging and production require a real non-placeholder GEMINI_API_KEY"
                )
        if self.outreach_channel == "resend":
            if not self.outreach_from_email.strip() or not self.resend_api_key.strip():
                raise ValueError(
                    "outreach_channel='resend' requires non-empty outreach_from_email and resend_api_key"
                )
        elif self.outreach_channel == "smtp":
            if not self.outreach_from_email.strip() or not self.smtp_host.strip():
                raise ValueError(
                    "outreach_channel='smtp' requires non-empty outreach_from_email and smtp_host"
                )
        if (
            self.environment in ("staging", "production")
            and self.outreach_channel in ("resend", "smtp")
            and not self.outreach_allowed_recipient_domains
            and not self.outreach_allow_all_domains
        ):
            raise ValueError(
                "staging and production require outreach_allowed_recipient_domains "
                "or explicit outreach_allow_all_domains=True when real outreach is enabled"
            )
        if self.rate_limit_backend == "redis" and not (self.redis_url or "").strip():
            raise ValueError("rate_limit_backend='redis' requires a non-empty redis_url")
        return self

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
