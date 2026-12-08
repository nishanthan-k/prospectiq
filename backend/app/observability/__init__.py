"""Observability facade providing fail-safe Langfuse tracing and online scoring."""

from app.observability.alerts import (
    AlertEvent,
    emit_alert,
    get_alert_dispatcher,
    reset_alerts,
    shutdown_alerts,
)
from app.observability.client import (
    flush_langfuse,
    get_langfuse_client,
    init_langfuse,
    is_tracing_enabled,
    shutdown_langfuse,
)
from app.observability.metrics import (
    observe_agent_run,
    observe_http_request,
    observe_llm_fallback,
    observe_llm_request,
    observe_llm_tokens,
    observe_outreach_dispatch,
    observe_rate_limit_hit,
    observe_tool_call,
    render_prometheus_metrics,
    set_workflow_backlog_gauges,
    wire_observability_hooks,
)
from app.observability.scoring import emit_score
from app.observability.tracing import (
    NoOpObservation,
    SafeObservationWrapper,
    bind_trace_attributes,
    observe_span,
    resolve_trace_id,
    sanitize_for_trace,
    seed_trace_id,
    start_manual_generation,
)

__all__ = [
    "AlertEvent",
    "NoOpObservation",
    "SafeObservationWrapper",
    "bind_trace_attributes",
    "emit_alert",
    "emit_score",
    "flush_langfuse",
    "get_alert_dispatcher",
    "get_langfuse_client",
    "init_langfuse",
    "is_tracing_enabled",
    "observe_agent_run",
    "observe_http_request",
    "observe_llm_fallback",
    "observe_llm_request",
    "observe_llm_tokens",
    "observe_outreach_dispatch",
    "observe_rate_limit_hit",
    "observe_span",
    "observe_tool_call",
    "render_prometheus_metrics",
    "reset_alerts",
    "resolve_trace_id",
    "sanitize_for_trace",
    "seed_trace_id",
    "set_workflow_backlog_gauges",
    "shutdown_alerts",
    "shutdown_langfuse",
    "start_manual_generation",
    "wire_observability_hooks",
]
