from typing import Optional

from langfuse import Langfuse

from app.core.config import get_settings
from app.core.logger import log

_langfuse_client: Optional[Langfuse] = None


def is_tracing_enabled() -> bool:
    """Return True only when tracing is enabled and both Langfuse keys are configured."""
    settings = get_settings()
    return bool(
        settings.langfuse_tracing_enabled
        and settings.langfuse_public_key.strip()
        and settings.langfuse_secret_key.strip()
    )


def init_langfuse() -> Optional[Langfuse]:
    """Initialize and cache the singleton Langfuse client when tracing is configured."""
    global _langfuse_client
    if not is_tracing_enabled():
        _langfuse_client = None
        return None
    if _langfuse_client is not None:
        return _langfuse_client

    settings = get_settings()
    try:
        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key.strip(),
            secret_key=settings.langfuse_secret_key.strip(),
            base_url=settings.langfuse_base_url,
            tracing_enabled=True,
            environment=settings.langfuse_environment,
            release=settings.langfuse_release,
            sample_rate=settings.langfuse_sample_rate,
            debug=settings.langfuse_debug,
        )
        log.info(
            f"Initialized Langfuse observability (env={settings.langfuse_environment}, "
            f"base_url={settings.langfuse_base_url})"
        )
    except Exception as exc:
        log.warning(f"Failed to initialize Langfuse client (continuing in no-op mode): {exc}")
        _langfuse_client = None
    return _langfuse_client


def get_langfuse_client() -> Optional[Langfuse]:
    """Return the active Langfuse client or lazily initialize it when enabled."""
    if not is_tracing_enabled():
        return None
    if _langfuse_client is None:
        return init_langfuse()
    return _langfuse_client


def flush_langfuse() -> None:
    """Safely flush pending telemetry spans and scores."""
    if _langfuse_client is None:
        return
    try:
        _langfuse_client.flush()
    except Exception as exc:
        log.debug(f"Langfuse flush failed safely: {exc}")


def shutdown_langfuse() -> None:
    """Flush and shut down Langfuse exporters cleanly without raising."""
    global _langfuse_client
    client = _langfuse_client
    if client is None:
        return
    try:
        client.flush()
        client.shutdown()
    except Exception as exc:
        log.debug(f"Langfuse shutdown failed safely: {exc}")
    finally:
        _langfuse_client = None
