"""Observability facade providing fail-safe Langfuse tracing and online scoring."""

from app.observability.client import (
    flush_langfuse,
    get_langfuse_client,
    init_langfuse,
    is_tracing_enabled,
    shutdown_langfuse,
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
    "NoOpObservation",
    "SafeObservationWrapper",
    "bind_trace_attributes",
    "emit_score",
    "flush_langfuse",
    "get_langfuse_client",
    "init_langfuse",
    "is_tracing_enabled",
    "observe_span",
    "resolve_trace_id",
    "sanitize_for_trace",
    "seed_trace_id",
    "shutdown_langfuse",
    "start_manual_generation",
]
