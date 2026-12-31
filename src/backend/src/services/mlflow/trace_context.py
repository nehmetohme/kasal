"""Bind hosted UC tracing to the requesting async task, never another teamspace.

MLflow's public set_destination rejects UnityCatalog table-prefix locations.
set_experiment uses the destination registry internally but writes its global
slot. Keep this compatibility seam in one place and exercise it against the
installed SDK: its context-local slot is what the UC processor and exporter read.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

if TYPE_CHECKING:
    from mlflow.entities import LiveSpan
    from opentelemetry.sdk.trace import SpanProcessor

_destination: ContextVar[Any] = ContextVar(
    "kasal_hosted_trace_destination", default=None
)


def bind_destination(destination: Any) -> None:
    if destination is not None:
        from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION

        _MLFLOW_TRACE_USER_DESTINATION.set(destination, context_local=True)
    _destination.set(destination)


@contextmanager
def traces_stored_at(destination: object) -> Iterator[None]:
    """Store the traces this thread makes in the block at ``destination``,
    whatever another one points MLflow at meanwhile."""
    from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION as chosen

    before = chosen._context_local_value.get()
    chosen.set(destination, context_local=True)
    try:
        yield
    finally:
        chosen.set(before, context_local=True)


@contextmanager
def outside_any_trace() -> Iterator[None]:
    """Begin a trace of its own in the block, whatever trace the caller was in.

    A task inherits the trace that was open when it was created. One that
    outlives it would add its spans to a trace that is over, and MLflow drops
    those without a word.
    """
    from mlflow.tracing.provider import get_context_api
    from opentelemetry.context import Context

    contexts = get_context_api()
    token = contexts.attach(Context())
    try:
        yield
    finally:
        contexts.detach(token)


def leave_the_run_of_others(root: Optional["LiveSpan"]) -> None:
    """Take ``root``'s trace out of a run that this thread did not open.

    MLflow notes on a new trace the run that was started last in the whole
    process, such as the evaluation of another answer. When that evaluation ends,
    it deletes the traces of its run that it did not judge.
    """
    trace_id = getattr(root, "trace_id", None)
    if not trace_id:
        return
    import mlflow
    from mlflow.tracing.constant import TraceMetadataKey
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    own = mlflow.active_run()
    with InMemoryTraceManager.get_instance().get_trace(trace_id) as trace:
        if trace is None:
            return
        noted = trace.info.trace_metadata.get(TraceMetadataKey.SOURCE_RUN)
        if noted and (own is None or noted != own.info.run_id):
            del trace.info.trace_metadata[TraceMetadataKey.SOURCE_RUN]


def wait_until_sent(processor: Optional["SpanProcessor"], limit_seconds: float) -> None:
    """Wait, in a thread, until the traces that ended with ``processor`` are sent.

    MLflow sends in the background: batches of spans, then a queue. Its public
    flush also closes that queue while it waits, and every other trace that ends
    meanwhile is then sent on the spot: on the event loop, for as long as a
    server that is down takes to give up. So this empties the first and watches
    the second.
    """
    if processor is None:
        return
    give_up = time.monotonic() + limit_seconds
    exporter = getattr(processor, "span_exporter", None)
    processor.force_flush(int(limit_seconds * 1000))
    if batcher := getattr(exporter, "_span_batcher", None):
        batcher.flush()  # Unity Catalog has batches of its own before the queue
    queue = getattr(getattr(exporter, "_async_queue", None), "_queue", None)
    while getattr(queue, "unfinished_tasks", 0) and time.monotonic() < give_up:
        time.sleep(0.05)


def sending_of_recorded_traces() -> Callable[[float], None]:
    """A function that waits, in a thread, until the traces ended so far are sent."""
    from mlflow.tracing.provider import _get_span_processor

    return partial(wait_until_sent, _get_span_processor())


def has_destination() -> bool:
    return _destination.get() is not None
