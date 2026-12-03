import re
from types import TracebackType
from typing import Any, Optional, cast

from langfuse import Langfuse, propagate_attributes
from langfuse.types import TraceContext

from app.core.logger import log
from app.observability.client import get_langfuse_client, is_tracing_enabled

_SENSITIVE_KEY_RE = re.compile(
    r"(^api[_-]?key$|^secret$|secret[_-]?key|authorization|password|"
    r"^(access|refresh|bearer|auth|id)?[_-]?token$)",
    re.IGNORECASE,
)


def _truncate_str(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    suffix = "...[truncated]"
    keep = max(0, max_chars - len(suffix))
    return f"{value[:keep]}{suffix}"


def sanitize_for_trace(payload: Any, max_chars: int = 4000) -> Any:
    """Recursively redact credentials and cap oversized strings before telemetry export."""
    if payload is None or isinstance(payload, (bool, int, float)):
        return payload
    if isinstance(payload, str):
        return _truncate_str(payload, max_chars)
    if isinstance(payload, bytes):
        return f"<bytes len={len(payload)}>"
    if hasattr(payload, "model_dump") and callable(payload.model_dump):
        try:
            payload = payload.model_dump()
        except Exception:
            return _truncate_str(str(payload), max_chars)
    if isinstance(payload, dict):
        cleaned: dict[str, Any] = {}
        for k, v in payload.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_for_trace(v, max_chars=max_chars)
        return cleaned
    if isinstance(payload, (list, tuple)):
        return [sanitize_for_trace(item, max_chars=max_chars) for item in payload[:100]]
    return _truncate_str(str(payload), max_chars)


def seed_trace_id(seed: Optional[str]) -> Optional[str]:
    """Generate a deterministic W3C trace ID from a stable domain seed when tracing is active."""
    if not seed or not is_tracing_enabled():
        return None
    try:
        return Langfuse.create_trace_id(seed=seed)
    except Exception as exc:
        log.debug(f"Failed to seed Langfuse trace_id cleanly: {exc}")
        return None


def resolve_trace_id(seed: Optional[str]) -> Optional[str]:
    """Return the active OTel trace ID if present, otherwise derive one deterministically from seed."""
    client = get_langfuse_client()
    if client is None:
        return None
    try:
        current = client.get_current_trace_id()
        if current:
            return current
    except Exception:
        pass
    return seed_trace_id(seed)


class NoOpObservation:
    """Zero-cost fallback observation used when Langfuse tracing is disabled."""

    def update(self, **_kwargs: Any) -> "NoOpObservation":
        return self

    def end(self) -> None:
        return None


_NOOP_OBS = NoOpObservation()


class SafeObservationWrapper:
    """Exception-safe wrapper sanitizing update payloads before forwarding to Langfuse."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def update(self, **kwargs: Any) -> "SafeObservationWrapper":
        if self._inner is None:
            return self
        sanitized_kwargs = dict(kwargs)
        for field in ("input", "output", "metadata"):
            if field in sanitized_kwargs and sanitized_kwargs[field] is not None:
                sanitized_kwargs[field] = sanitize_for_trace(sanitized_kwargs[field])
        try:
            self._inner.update(**sanitized_kwargs)
        except Exception as exc:
            log.debug(f"Langfuse observation.update skipped safely: {exc}")
        return self

    def end(self) -> None:
        if self._inner is None:
            return
        try:
            self._inner.end()
        except Exception as exc:
            log.debug(f"Langfuse observation.end skipped safely: {exc}")


class _ObserveSpanContext:
    """Sync & async context manager wrapping Langfuse start_as_current_observation safely."""

    def __init__(
        self,
        name: str,
        *,
        as_type: str = "span",
        trace_id: Optional[str] = None,
        input: Any = None,
        metadata: Optional[dict[str, Any]] = None,
        model: Optional[str] = None,
        model_parameters: Optional[dict[str, Any]] = None,
    ) -> None:
        self._name = name
        self._as_type = as_type
        self._trace_id = trace_id
        self._input = input
        self._metadata = metadata
        self._model = model
        self._model_parameters = model_parameters
        self._cm: Any = None
        self._wrapper: Any = _NOOP_OBS

    def _enter(self) -> Any:
        client = get_langfuse_client()
        if client is None:
            return _NOOP_OBS

        try:
            current_trace = client.get_current_trace_id()
            trace_context: Optional[TraceContext] = None
            if self._trace_id is not None and current_trace is None:
                trace_context = {"trace_id": self._trace_id}

            obs_kwargs: dict[str, Any] = {
                "name": self._name,
                "as_type": cast(Any, self._as_type),
            }
            if trace_context is not None:
                obs_kwargs["trace_context"] = trace_context
            if self._input is not None:
                obs_kwargs["input"] = sanitize_for_trace(self._input)
            if self._metadata is not None:
                obs_kwargs["metadata"] = sanitize_for_trace(self._metadata)
            if self._model is not None:
                obs_kwargs["model"] = self._model
            if self._model_parameters is not None:
                obs_kwargs["model_parameters"] = sanitize_for_trace(self._model_parameters)

            self._cm = client.start_as_current_observation(**obs_kwargs)
            inner = self._cm.__enter__()
            self._wrapper = SafeObservationWrapper(inner)
            return self._wrapper
        except Exception as exc:
            log.debug(f"Langfuse observe_span('{self._name}') enter skipped safely: {exc}")
            self._cm = None
            return _NOOP_OBS

    def _exit(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        if self._cm is None:
            return
        try:
            if exc_val is not None and isinstance(self._wrapper, SafeObservationWrapper):
                self._wrapper.update(
                    level="ERROR",
                    status_message=_truncate_str(str(exc_val), 500),
                )
            self._cm.__exit__(exc_type, exc_val, exc_tb)
        except Exception as exc:
            log.debug(f"Langfuse observe_span('{self._name}') exit skipped safely: {exc}")
        finally:
            self._cm = None

    def __enter__(self) -> Any:
        return self._enter()

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self._exit(exc_type, exc_val, exc_tb)

    async def __aenter__(self) -> Any:
        return self._enter()

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self._exit(exc_type, exc_val, exc_tb)


def observe_span(
    name: str,
    *,
    as_type: str = "span",
    trace_id: Optional[str] = None,
    input: Any = None,
    metadata: Optional[dict[str, Any]] = None,
    model: Optional[str] = None,
    model_parameters: Optional[dict[str, Any]] = None,
) -> _ObserveSpanContext:
    """Return a fail-safe sync/async context manager wrapping a Langfuse observation."""
    return _ObserveSpanContext(
        name,
        as_type=as_type,
        trace_id=trace_id,
        input=input,
        metadata=metadata,
        model=model,
        model_parameters=model_parameters,
    )


def start_manual_generation(
    *,
    name: str,
    trace_id: Optional[str] = None,
    model: Optional[str] = None,
    model_parameters: Optional[dict[str, Any]] = None,
    input: Any = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Any:
    """
    Create a manual Langfuse generation for async SSE generators without attaching OTel contextvars
    across yield boundaries. Attaches to active parent observation/trace when present.
    """
    client = get_langfuse_client()
    if client is None:
        return _NOOP_OBS

    try:
        active_trace = client.get_current_trace_id()
        active_obs = client.get_current_observation_id()
        tc: Optional[TraceContext] = None
        if active_trace:
            tc = {"trace_id": active_trace}
            if active_obs:
                tc["parent_span_id"] = active_obs
        elif trace_id is not None:
            tc = {"trace_id": trace_id}

        obs_kwargs: dict[str, Any] = {
            "name": name,
            "as_type": "generation",
        }
        if tc is not None:
            obs_kwargs["trace_context"] = tc
        if model is not None:
            obs_kwargs["model"] = model
        if model_parameters is not None:
            obs_kwargs["model_parameters"] = sanitize_for_trace(model_parameters)
        if input is not None:
            obs_kwargs["input"] = sanitize_for_trace(input)
        if metadata is not None:
            obs_kwargs["metadata"] = sanitize_for_trace(metadata)

        inner = client.start_observation(**obs_kwargs)
        return SafeObservationWrapper(inner)
    except Exception as exc:
        log.debug(f"Langfuse start_manual_generation('{name}') skipped safely: {exc}")
        return _NOOP_OBS


def _clamp_attr(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return value[:200]


class _BindAttributesContext:
    """Sync & async wrapper around Langfuse propagate_attributes enforcing 200-char limits."""

    def __init__(
        self,
        *,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        version: Optional[str] = None,
    ) -> None:
        self._session_id = _clamp_attr(session_id)
        self._user_id = _clamp_attr(user_id)
        self._version = _clamp_attr(version)
        self._tags = [str(t)[:200] for t in tags] if tags is not None else None
        self._metadata = (
            {str(k)[:200]: str(v)[:200] for k, v in metadata.items()}
            if metadata is not None
            else None
        )
        self._cm: Any = None

    def _enter(self) -> None:
        if not is_tracing_enabled():
            return None
        try:
            self._cm = propagate_attributes(
                session_id=self._session_id,
                user_id=self._user_id,
                tags=self._tags,
                metadata=self._metadata,
                version=self._version,
            )
            self._cm.__enter__()
        except Exception as exc:
            log.debug(f"Langfuse bind_trace_attributes enter skipped safely: {exc}")
            self._cm = None
        return None

    def _exit(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        if self._cm is None:
            return
        try:
            self._cm.__exit__(exc_type, exc_val, exc_tb)
        except Exception as exc:
            log.debug(f"Langfuse bind_trace_attributes exit skipped safely: {exc}")
        finally:
            self._cm = None

    def __enter__(self) -> None:
        return self._enter()

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self._exit(exc_type, exc_val, exc_tb)

    async def __aenter__(self) -> None:
        return self._enter()

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self._exit(exc_type, exc_val, exc_tb)


def bind_trace_attributes(
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
    version: Optional[str] = None,
) -> _BindAttributesContext:
    """Propagate trace-level attributes (clamped to Langfuse SDK 200-char limits)."""
    return _BindAttributesContext(
        session_id=session_id,
        user_id=user_id,
        tags=tags,
        metadata=metadata,
        version=version,
    )
