from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import app.observability.client as obs_client
from app.observability import (
    NoOpObservation,
    bind_trace_attributes,
    emit_score,
    flush_langfuse,
    get_langfuse_client,
    init_langfuse,
    is_tracing_enabled,
    observe_span,
    resolve_trace_id,
    sanitize_for_trace,
    seed_trace_id,
    shutdown_langfuse,
    start_manual_generation,
)


@pytest.fixture(autouse=True)
def _reset_langfuse_singleton():
    obs_client._langfuse_client = None
    yield
    obs_client._langfuse_client = None


def _fake_settings(**overrides):
    defaults = {
        "langfuse_public_key": "",
        "langfuse_secret_key": "",
        "langfuse_base_url": "https://cloud.langfuse.com",
        "langfuse_tracing_enabled": True,
        "langfuse_environment": "test",
        "langfuse_release": "0.1.0",
        "langfuse_sample_rate": 1.0,
        "langfuse_debug": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_noop_mode_when_unconfigured_or_disabled():
    """Tracing stays a zero-network no-op when keys are missing or master flag is false."""
    with patch("app.observability.client.get_settings", return_value=_fake_settings()):
        assert is_tracing_enabled() is False
        assert init_langfuse() is None
        assert get_langfuse_client() is None
        assert seed_trace_id("task_123") is None
        assert resolve_trace_id("task_123") is None

        with observe_span("test.noop", trace_id="t1") as obs:
            assert isinstance(obs, NoOpObservation)
            obs.update(output={"ok": True})

        with bind_trace_attributes(session_id="sess_1", tags=["a"]):
            pass

        gen = start_manual_generation(name="llm.stream", model="gemini")
        assert isinstance(gen, NoOpObservation)
        emit_score("metric", 1.0, trace_id="t1")
        flush_langfuse()
        shutdown_langfuse()

    with patch(
        "app.observability.client.get_settings",
        return_value=_fake_settings(
            langfuse_public_key="pk-lf-1",
            langfuse_secret_key="sk-lf-1",
            langfuse_tracing_enabled=False,
        ),
    ):
        assert is_tracing_enabled() is False


def test_sanitize_for_trace_redacts_secrets_and_preserves_token_counts():
    """Sensitive credentials are redacted while LLM *_tokens counters and bounded text stay intact."""
    payload = {
        "api_key": "super-secret-key",
        "Authorization": "Bearer xyz",
        "access_token": "tok_abc",
        "password": "hunter2",
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
        "max_tokens": 512,
        "html": "A" * 100,
    }
    cleaned = sanitize_for_trace(payload, max_chars=30)
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["Authorization"] == "[REDACTED]"
    assert cleaned["access_token"] == "[REDACTED]"
    assert cleaned["password"] == "[REDACTED]"
    assert cleaned["prompt_tokens"] == 120
    assert cleaned["completion_tokens"] == 45
    assert cleaned["total_tokens"] == 165
    assert cleaned["max_tokens"] == 512
    assert len(cleaned["html"]) == 30
    assert cleaned["html"].endswith("...[truncated]")


@pytest.mark.asyncio
async def test_observe_span_trace_collision_guard_and_score_priority():
    """observe_span attaches trace_id only when no trace is active, preserving run_experiment context."""
    fake_inner = MagicMock()
    fake_cm = MagicMock()
    fake_cm.__enter__.return_value = fake_inner
    fake_cm.__exit__.return_value = None

    fake_lf = MagicMock()
    fake_lf.start_as_current_observation.return_value = fake_cm
    obs_client._langfuse_client = fake_lf

    enabled_cfg = _fake_settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1")
    with patch("app.observability.client.get_settings", return_value=enabled_cfg):
        # 1. No active trace -> trace_context receives seeded trace_id
        fake_lf.get_current_trace_id.return_value = None
        async with observe_span(
            "agent.run", trace_id="seed_trace_1", input={"api_key": "x"}
        ) as obs:
            obs.update(output={"summary": "done"})

        call_kwargs = fake_lf.start_as_current_observation.call_args.kwargs
        assert call_kwargs["trace_context"] == {"trace_id": "seed_trace_1"}
        assert call_kwargs["input"] == {"api_key": "[REDACTED]"}
        emit_score("task_completed", True, trace_id="seed_trace_1", data_type="BOOLEAN")
        assert fake_lf.create_score.call_args.kwargs["trace_id"] == "seed_trace_1"
        assert fake_lf.create_score.call_args.kwargs["value"] == 1.0

        # 2. Active trace exists (e.g., run_experiment) -> omits trace_context & prefers active trace
        fake_lf.start_as_current_observation.reset_mock()
        fake_lf.create_score.reset_mock()
        fake_lf.get_current_trace_id.return_value = "exp_active_trace"
        async with observe_span("research.conduct", trace_id="seed_trace_2"):
            pass

        exp_kwargs = fake_lf.start_as_current_observation.call_args.kwargs
        assert "trace_context" not in exp_kwargs
        emit_score("citation_count", 3, trace_id="seed_trace_2")
        assert fake_lf.create_score.call_args.kwargs["trace_id"] == "exp_active_trace"
        assert fake_lf.create_score.call_args.kwargs["value"] == 3.0


def test_bind_trace_attributes_clamps_to_200_chars_and_lifespan_safety():
    """propagate_attributes values are clamped to 200 chars and init/shutdown absorb SDK errors."""
    enabled_cfg = _fake_settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1")
    with (
        patch("app.observability.client.get_settings", return_value=enabled_cfg),
        patch("app.observability.tracing.propagate_attributes") as mock_prop,
    ):
        long_str = "x" * 260
        with bind_trace_attributes(
            session_id=long_str,
            user_id=long_str,
            version=long_str,
            tags=[long_str],
            metadata={"goal": long_str},
        ):
            pass

        kwargs = mock_prop.call_args.kwargs
        assert len(kwargs["session_id"]) == 200
        assert len(kwargs["user_id"]) == 200
        assert len(kwargs["version"]) == 200
        assert len(kwargs["tags"][0]) == 200
        assert len(kwargs["metadata"]["goal"]) == 200

    # Exception safety on init_langfuse / shutdown_langfuse
    with (
        patch("app.observability.client.get_settings", return_value=enabled_cfg),
        patch("app.observability.client.Langfuse", side_effect=RuntimeError("network down")),
    ):
        assert init_langfuse() is None

    broken_lf = MagicMock()
    broken_lf.flush.side_effect = RuntimeError("flush err")
    obs_client._langfuse_client = broken_lf
    shutdown_langfuse()
    assert obs_client._langfuse_client is None
