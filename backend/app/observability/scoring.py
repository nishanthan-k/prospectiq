from typing import Any, Literal, Optional, Union

from app.core.logger import log
from app.observability.client import get_langfuse_client, is_tracing_enabled
from app.observability.tracing import sanitize_for_trace


def emit_score(
    name: str,
    value: Union[float, int, bool, str],
    *,
    trace_id: Optional[str] = None,
    observation_id: Optional[str] = None,
    data_type: Literal["NUMERIC", "CATEGORICAL", "BOOLEAN"] = "NUMERIC",
    comment: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """Emit a fail-safe Langfuse score to either the active OTel trace or explicit trace_id."""
    if not is_tracing_enabled():
        return None
    client = get_langfuse_client()
    if client is None:
        return None

    try:
        active_trace = client.get_current_trace_id()
        target_trace_id = active_trace or trace_id
        if not target_trace_id:
            return None

        clean_comment = comment[:500] if comment is not None else None
        clean_metadata = sanitize_for_trace(metadata) if metadata is not None else None

        if isinstance(value, str):
            client.create_score(
                name=name,
                value=value,
                trace_id=target_trace_id,
                observation_id=observation_id,
                data_type="CATEGORICAL",
                comment=clean_comment,
                metadata=clean_metadata,
            )
        else:
            numeric_value = (1.0 if value else 0.0) if isinstance(value, bool) else float(value)
            numeric_type: Literal["NUMERIC", "BOOLEAN"] = (
                "BOOLEAN" if data_type == "BOOLEAN" else "NUMERIC"
            )
            client.create_score(
                name=name,
                value=numeric_value,
                trace_id=target_trace_id,
                observation_id=observation_id,
                data_type=numeric_type,
                comment=clean_comment,
                metadata=clean_metadata,
            )
    except Exception as exc:
        log.debug(f"Langfuse emit_score('{name}') skipped safely: {exc}")
    return None
