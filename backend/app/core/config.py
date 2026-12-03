from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    gemini_api_key: str = Field(default="", description="Google Gemini API Key")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        description="Google AI Studio OpenAI-compatible base URL",
    )
    default_model: str = "gemini-3.1-flash-lite"
    fast_model: str = "gemini-3.1-flash-lite"
    host: str = "0.0.0.0"
    port: int = 8000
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

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
