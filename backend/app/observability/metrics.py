"""Prometheus metrics registry, collectors, and hook wiring for Level 7."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.core.middleware import register_http_metrics_hook
from app.core.rate_limit import register_rate_limit_hooks
from app.observability.alerts import emit_alert, get_alert_dispatcher

METRICS_REGISTRY = CollectorRegistry()

HTTP_REQUESTS_TOTAL = Counter(
    "prospectiq_http_requests_total",
    "Total HTTP requests processed by API endpoints.",
    ["method", "path", "status"],
    registry=METRICS_REGISTRY,
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "prospectiq_http_request_duration_seconds",
    "HTTP request duration in seconds by method and route template.",
    ["method", "path"],
    registry=METRICS_REGISTRY,
)

RATE_LIMIT_HITS_TOTAL = Counter(
    "prospectiq_rate_limit_hits_total",
    "Total HTTP 429 rate-limit rejections.",
    ["scope"],
    registry=METRICS_REGISTRY,
)

LLM_REQUESTS_TOTAL = Counter(
    "prospectiq_llm_requests_total",
    "Total LLM calls grouped by model and terminal status.",
    ["model", "status"],
    registry=METRICS_REGISTRY,
)

LLM_FALLBACK_TOTAL = Counter(
    "prospectiq_llm_fallback_total",
    "Total automatic model fallback transitions.",
    ["from_model", "to_model"],
    registry=METRICS_REGISTRY,
)

LLM_TOKENS_TOTAL = Counter(
    "prospectiq_llm_tokens_total",
    "Cumulative LLM tokens consumed by model and token kind.",
    ["model", "kind"],
    registry=METRICS_REGISTRY,
)

AGENT_RUNS_TOTAL = Counter(
    "prospectiq_agent_runs_total",
    "Agent executions completed by terminal run status.",
    ["status"],
    registry=METRICS_REGISTRY,
)

TOOL_CALLS_TOTAL = Counter(
    "prospectiq_tool_calls_total",
    "Agent tool executions by tool name and status.",
    ["tool_name", "status"],
    registry=METRICS_REGISTRY,
)

OUTREACH_DISPATCHES_TOTAL = Counter(
    "prospectiq_outreach_dispatches_total",
    "Outreach email dispatch outcomes (sent, failed, deduplicated, unknown).",
    ["status"],
    registry=METRICS_REGISTRY,
)

PENDING_APPROVALS_GAUGE = Gauge(
    "prospectiq_pending_approvals_gauge",
    "Current count of pending HITL tool approvals.",
    registry=METRICS_REGISTRY,
)

UNKNOWN_TOOLS_GAUGE = Gauge(
    "prospectiq_unknown_tools_gauge",
    "Current count of unresolved UNKNOWN non-idempotent tool executions.",
    registry=METRICS_REGISTRY,
)

ALERTS_TOTAL = Counter(
    "prospectiq_alerts_total",
    "Operational alerts emitted by severity and category.",
    ["severity", "category"],
    registry=METRICS_REGISTRY,
)


def observe_http_request(method: str, path: str, status_code: int, duration_seconds: float) -> None:
    HTTP_REQUESTS_TOTAL.labels(method=method, path=path, status=str(status_code)).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(duration_seconds)


def observe_rate_limit_hit(scope: str, _caller_key: str) -> None:
    RATE_LIMIT_HITS_TOTAL.labels(scope=scope).inc()


def _on_abuse_burst(client_ip: str, status_code: int) -> None:
    emit_alert(
        severity="WARNING",
        category="auth_abuse_burst",
        title="Security burst detected",
        message=(
            f"Client IP {client_ip} exceeded security failure threshold "
            f"(latest HTTP {status_code})."
        ),
        dedupe_key=client_ip,
        details={"client_ip": client_ip, "status_code": status_code},
    )


def observe_llm_request(model: str, status: str) -> None:
    LLM_REQUESTS_TOTAL.labels(model=model, status=status).inc()


def observe_llm_fallback(from_model: str, to_model: str) -> None:
    LLM_FALLBACK_TOTAL.labels(from_model=from_model, to_model=to_model).inc()


def observe_llm_tokens(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    if prompt_tokens > 0:
        LLM_TOKENS_TOTAL.labels(model=model, kind="prompt").inc(prompt_tokens)
    if completion_tokens > 0:
        LLM_TOKENS_TOTAL.labels(model=model, kind="completion").inc(completion_tokens)


def observe_agent_run(status: str) -> None:
    AGENT_RUNS_TOTAL.labels(status=status).inc()


def observe_tool_call(tool_name: str, status: str) -> None:
    TOOL_CALLS_TOTAL.labels(tool_name=tool_name, status=status).inc()


def observe_outreach_dispatch(status: str) -> None:
    OUTREACH_DISPATCHES_TOTAL.labels(status=status).inc()


def set_workflow_backlog_gauges(*, pending_approvals: int, unknown_tools: int) -> None:
    PENDING_APPROVALS_GAUGE.set(pending_approvals)
    UNKNOWN_TOOLS_GAUGE.set(unknown_tools)


def _observe_alert(severity: str, category: str) -> None:
    ALERTS_TOTAL.labels(severity=severity, category=category).inc()


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Render metrics payload and Content-Type for Prometheus scraping."""
    return generate_latest(METRICS_REGISTRY), CONTENT_TYPE_LATEST


def wire_observability_hooks() -> None:
    """Register runtime Prometheus/alerting callbacks across middleware and rate limiter."""
    register_http_metrics_hook(observe_http_request)
    register_rate_limit_hooks(
        on_rate_limited=observe_rate_limit_hit,
        on_abuse_burst=_on_abuse_burst,
    )
    get_alert_dispatcher().set_metric_callback(_observe_alert)
