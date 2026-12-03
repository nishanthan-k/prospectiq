import contextvars
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.responses import StreamingResponse
from langfuse import Langfuse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.observability.client as obs_client
from app.agent.models import AgentRunRequest
from app.agent.service import run_sales_agent
from app.agent.tools.outreach import OutreachDeliveryResult
from app.agent.workflows import approve_tool_execution
from app.db import Base, create_db_engine
from app.llm import LLMRequest, LLMResponse, ToolCallPayload, call_llm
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
from app.research.models import ExtractedPage, ResearchRequest
from app.research.service import conduct_research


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


class _RecordedSpan:
    def __init__(
        self,
        *,
        span_id: str,
        trace_id: str,
        parent_span_id: str | None,
        name: str,
        as_type: str,
        kwargs: dict,
    ):
        self.span_id = span_id
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.name = name
        self.as_type = as_type
        self.kwargs = dict(kwargs)
        self.updates: list[dict] = []
        self.ended = False

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return self

    def end(self):
        self.ended = True


class _RecordingLangfuse:
    """Contextvar-aware in-memory Langfuse fake verifying span trees, streaming, and scores."""

    def __init__(self):
        self.spans: list[_RecordedSpan] = []
        self.scores: list[dict] = []
        self._stack_var: contextvars.ContextVar[tuple[tuple[str, str], ...]] = (
            contextvars.ContextVar("lf_stack", default=())
        )

    def get_current_trace_id(self):
        stack = self._stack_var.get()
        return stack[-1][0] if stack else None

    def get_current_observation_id(self):
        stack = self._stack_var.get()
        return stack[-1][1] if stack else None

    @contextmanager
    def start_as_current_observation(self, *, name: str, as_type: str = "span", **kwargs):
        stack = self._stack_var.get()
        tc = kwargs.get("trace_context") or {}
        trace_id = stack[-1][0] if stack else tc.get("trace_id") or Langfuse.create_trace_id()
        parent_id = stack[-1][1] if stack else None
        span_id = f"obs_{len(self.spans) + 1}"
        rec = _RecordedSpan(
            span_id=span_id,
            trace_id=trace_id,
            parent_span_id=parent_id,
            name=name,
            as_type=as_type,
            kwargs=kwargs,
        )
        self.spans.append(rec)
        tok = self._stack_var.set((*stack, (trace_id, span_id)))
        try:
            yield rec
        finally:
            rec.ended = True
            self._stack_var.reset(tok)

    def start_observation(self, *, name: str, as_type: str = "span", **kwargs):
        tc = kwargs.get("trace_context") or {}
        stack = self._stack_var.get()
        trace_id = tc.get("trace_id") or (stack[-1][0] if stack else Langfuse.create_trace_id())
        parent_id = tc.get("parent_span_id") or (stack[-1][1] if stack else None)
        span_id = f"obs_{len(self.spans) + 1}"
        rec = _RecordedSpan(
            span_id=span_id,
            trace_id=trace_id,
            parent_span_id=parent_id,
            name=name,
            as_type=as_type,
            kwargs=kwargs,
        )
        self.spans.append(rec)
        return rec

    def create_score(self, **kwargs):
        self.scores.append(kwargs)


@pytest.mark.asyncio
async def test_call_llm_streaming_and_sync_generation_telemetry():
    """Streaming and sync call_llm emit complete generation spans with stream_options and TTFT."""
    fake_lf = _RecordingLangfuse()
    obs_client._langfuse_client = fake_lf
    enabled_cfg = _fake_settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1")

    async def _chunks():
        for text in ("Hello ", "ProspectIQ"):
            c = MagicMock()
            ch = MagicMock()
            ch.finish_reason = None
            ch.delta.content = text
            c.choices = [ch]
            c.usage = None
            yield c
        done_c = MagicMock()
        done_ch = MagicMock()
        done_ch.finish_reason = "stop"
        done_ch.delta.content = None
        done_c.choices = [done_ch]
        done_c.usage = MagicMock(prompt_tokens=11, completion_tokens=4, total_tokens=15)
        yield done_c

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = _chunks()

    with (
        patch("app.observability.client.get_settings", return_value=enabled_cfg),
        patch("app.observability.tracing.propagate_attributes"),
    ):
        resp = await call_llm(
            LLMRequest(prompt="Hi", request_id="req_sse_1", stream=True), client=mock_client
        )
        assert isinstance(resp, StreamingResponse)
        # stream_options={"include_usage": True} sent on streaming requests
        assert mock_client.chat.completions.create.call_args.kwargs["stream_options"] == {
            "include_usage": True
        }
        _ = [ev async for ev in resp.body_iterator]

    assert len(fake_lf.spans) == 1
    sse_span = fake_lf.spans[0]
    assert sse_span.name == "llm.chat_completion"
    assert sse_span.as_type == "generation"
    assert sse_span.ended is True
    last_up = sse_span.updates[-1]
    assert last_up["output"] == "Hello ProspectIQ"
    assert last_up["completion_start_time"] is not None
    assert last_up["usage_details"] == {"input": 11, "output": 4, "total": 15}
    assert last_up["metadata"]["attempt_count"] == 1


@pytest.mark.asyncio
async def test_research_pipeline_emits_nested_spans_and_scores():
    """conduct_research emits nested stage spans and citation verification scores."""
    fake_lf = _RecordingLangfuse()
    obs_client._langfuse_client = fake_lf
    enabled_cfg = _fake_settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1")

    rich_text = " ".join(["Acme builds enterprise cloud workflow automation tools."] * 10)
    mock_page = ExtractedPage(
        url="https://acme.io",
        title="Acme",
        content=rich_text,
        chunks=[rich_text],
        internal_links=[],
    )
    synth_json = json.dumps(
        {
            "summary": "Acme builds enterprise cloud workflow automation.",
            "citations": [
                {
                    "claim": "Cloud automation",
                    "quote": "Acme builds enterprise cloud workflow automation tools.",
                    "source_url": "https://acme.io",
                    "relevance_score": 0.95,
                },
                {
                    "claim": "Hallucinated",
                    "quote": "Quote that does not exist anywhere",
                    "source_url": "https://acme.io",
                    "relevance_score": 0.9,
                },
            ],
            "is_insufficient_evidence": False,
            "insufficient_reasons": [],
        }
    )

    with (
        patch("app.observability.client.get_settings", return_value=enabled_cfg),
        patch("app.observability.tracing.propagate_attributes"),
        patch("app.research.service.validate_url_async", new=AsyncMock(return_value=(True, "ok"))),
        patch("app.research.service.extract_page", new=AsyncMock(return_value=mock_page)),
        patch(
            "app.research.evidence.call_llm",
            new=AsyncMock(
                return_value=LLMResponse(
                    request_id="res_1",
                    content=synth_json,
                    finish_reason="stop",
                    prompt_tokens=30,
                    completion_tokens=20,
                    total_tokens=50,
                )
            ),
        ),
    ):
        res = await conduct_research(ResearchRequest(company_name="Acme", domain="acme.io"))

    assert len(res.citations) == 1
    names = [s.name for s in fake_lf.spans]
    assert "research.conduct" in names
    assert "research.ssrf_validate" in names
    assert "research.domain_extract" in names
    assert "research.extract_page" in names
    assert "research.rank_chunks" in names
    assert "research.synthesize_evidence" in names
    assert "research.verify_citations" in names

    # Single unified trace across all research spans
    trace_ids = {s.trace_id for s in fake_lf.spans}
    assert len(trace_ids) == 1
    score_map = {s["name"]: s["value"] for s in fake_lf.scores}
    assert score_map["citation_verification_rate"] == 0.5
    assert score_map["citation_count"] == 1.0
    assert score_map["is_insufficient_evidence"] == 0.0


@pytest.mark.asyncio
async def test_agent_and_hitl_workflow_share_unified_task_trace_and_parallel_tools():
    """Agent run + parallel tools + later HITL approve share one trace_id seeded from task_id."""
    fake_lf = _RecordingLangfuse()
    obs_client._langfuse_client = fake_lf
    enabled_cfg = _fake_settings(langfuse_public_key="pk-1", langfuse_secret_key="sk-1")

    engine = create_db_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    t1 = LLMResponse(
        request_id="r1",
        content="",
        finish_reason="tool_calls",
        tool_calls=[
            ToolCallPayload(id="c_fetch", name="fetch_webpage", arguments={"url": "https://a.io"}),
            ToolCallPayload(
                id="c_send",
                name="send_outreach_email",
                arguments={
                    "recipient_email": "vp@a.io",
                    "subject": "Hello",
                    "body": "Body",
                    "channel": "email",
                },
            ),
        ],
    )
    t2 = LLMResponse(request_id="r2", content="Sent and complete.", finish_reason="stop")
    mock_page = ExtractedPage(
        url="https://a.io", title="A", content="Enterprise software", chunks=["Enterprise software"]
    )

    async def _fake_send(**kwargs):
        return OutreachDeliveryResult(
            provider_message_id="msg_tr_1",
            recipient_email=kwargs["recipient_email"],
            subject=kwargs["subject"],
            channel=kwargs.get("channel", "email"),
            sent_at="2026-12-03T16:50:00+00:00",
        )

    try:
        async with factory() as db:
            with (
                patch("app.observability.client.get_settings", return_value=enabled_cfg),
                patch("app.observability.tracing.propagate_attributes"),
                patch("app.agent.runner.call_llm", side_effect=[t1, t2]),
                patch(
                    "app.agent.tools.definitions.extract_page",
                    new=AsyncMock(return_value=mock_page),
                ),
                patch(
                    "app.agent.tools.outreach.SimulatedOutreachChannel.send_email",
                    new=AsyncMock(side_effect=_fake_send),
                ),
            ):
                paused = await run_sales_agent(
                    AgentRunRequest(goal="Research and email A", allow_write_tools=True), db=db
                )
                assert paused.status == "WAITING_FOR_APPROVAL"
                task_id = paused.task_id
                exec_id = paused.pending_approvals[0].tool_execution_id

                # Approve in a fresh logical workflow step -> joins same task_id trace
                done = await approve_tool_execution(
                    db=db,
                    task_id=task_id,
                    tool_execution_id=exec_id,
                    reviewer="alice",
                )
                assert done.status == "COMPLETED"
    finally:
        await engine.dispose()

    expected_trace = Langfuse.create_trace_id(seed=task_id)
    assert all(s.trace_id == expected_trace for s in fake_lf.spans)

    names = [s.name for s in fake_lf.spans]
    assert "agent.run" in names
    assert "agent.step.0" in names
    assert "tool.fetch_webpage" in names
    assert "workflow.approve" in names
    assert "outreach.dispatch" in names
    assert "agent.resume" in names

    # Check agent.resume nests under workflow.approve
    wf_span = next(s for s in fake_lf.spans if s.name == "workflow.approve")
    resume_span = next(s for s in fake_lf.spans if s.name == "agent.resume")
    dispatch_span = next(s for s in fake_lf.spans if s.name == "outreach.dispatch")
    assert resume_span.parent_span_id == wf_span.span_id
    assert dispatch_span.parent_span_id == wf_span.span_id

    score_names = {s["name"] for s in fake_lf.scores}
    assert {"hitl_decision", "task_completed", "steps_taken", "tool_error_rate"} <= score_names
