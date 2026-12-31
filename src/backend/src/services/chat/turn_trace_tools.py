"""What a chat turn did, as spans under its MLflow root trace: its tool calls.

The same span a crew or flow writes for a tool call (see
``otel_tracing/event_bridge._bridge_tool_to_mlflow``): the tool's name, its
masked arguments and its result. The requests to the model between them are
written the same way by ``turn_trace_models``.

The root is kept by execution id rather than read from MLflow's active span: a
tool runs on a thread the engine chose, where the turn's span may not be
active. A span is written when its call ends, with the call's own start time,
so calls that overlap need no pairing.

Best-effort, like the root: a problem in MLflow never reaches the turn.
"""

import logging
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Dict, Iterator, Optional

from src.services.trace.tool_args import tool_args_text

if TYPE_CHECKING:
    from mlflow.entities import LiveSpan

logger = logging.getLogger(__name__)

# execution id -> the open root span of that turn.
_open_roots: Dict[str, "LiveSpan"] = {}


@contextmanager
def steps_traced(execution_id: str, root: Optional["LiveSpan"]) -> Iterator[None]:
    """Record this turn's steps under ``root`` while the block runs."""
    if root is None:
        yield
        return
    _open_roots[execution_id] = root
    try:
        yield
    finally:
        _open_roots.pop(execution_id, None)


def _nanoseconds(moment: Optional[datetime]) -> Optional[int]:
    return None if moment is None else int(moment.timestamp() * 1_000_000_000)


def record_finished(
    execution_id: str,
    name: str,
    span_type: str,
    *,
    inputs: Dict[str, object],
    outputs: Dict[str, object],
    started_at: Optional[datetime],
    attributes: Optional[Dict[str, object]] = None,
    failed: bool = False,
) -> None:
    """Write one finished step under the turn's root, if the turn is traced."""
    root = _open_roots.get(execution_id)
    if root is None:
        return
    try:
        import mlflow

        span = mlflow.start_span_no_context(
            name=name,
            span_type=span_type,
            parent_span=root,
            inputs=inputs,
            start_time_ns=_nanoseconds(started_at),
        )
        span.set_attributes(attributes or {})
        span.end(outputs=outputs, status="ERROR" if failed else "OK")
    except Exception:  # noqa: BLE001 — tracing is best-effort
        logger.debug("[light_agent] mlflow %s span skipped", name, exc_info=True)


def trace_tool_call(
    execution_id: str, event: object, result: str, *, failed: bool = False
) -> None:
    """Write one finished tool call; nothing when the turn is not traced."""
    tool_name = str(getattr(event, "tool_name", "") or "tool")
    record_finished(
        execution_id,
        tool_name,
        "TOOL",
        inputs={
            "tool": tool_name,
            "args": tool_args_text(getattr(event, "tool_args", None)),
        },
        outputs={"result": result},
        started_at=getattr(event, "started_at", None),
        failed=failed,
    )
