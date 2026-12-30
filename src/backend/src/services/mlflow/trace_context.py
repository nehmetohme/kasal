"""Bind hosted UC tracing to the requesting async task, never another teamspace.

MLflow's public set_destination rejects UnityCatalog table-prefix locations.
set_experiment uses the destination registry internally but writes its global
slot. Keep this compatibility seam in one place and exercise it against the
installed SDK: its context-local slot is what the UC processor and exporter read.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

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


def sending_of_recorded_traces() -> Callable[[float], None]:
    """A function that waits, in a thread, until the traces ended so far are sent.

    MLflow sends in the background: batches of spans, then a queue. Its public
    flush also closes that queue while it waits, and every other trace that ends
    meanwhile is then sent on the spot: on the event loop, for as long as a
    server that is down takes to give up. So this empties the first and watches
    the second.
    """
    from mlflow.tracing.provider import _get_span_processor

    processor = _get_span_processor()
    background = getattr(
        getattr(processor, "span_exporter", None), "_async_queue", None
    )
    queue = getattr(background, "_queue", None)

    def wait(limit_seconds: float) -> None:
        give_up = time.monotonic() + limit_seconds
        if processor is not None:
            processor.force_flush(int(limit_seconds * 1000))
        while getattr(queue, "unfinished_tasks", 0) and time.monotonic() < give_up:
            time.sleep(0.05)

    return wait


def has_destination() -> bool:
    return _destination.get() is not None
