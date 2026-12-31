"""Keep a trace that is open while MLflow is pointed at an experiment.

``mlflow.set_experiment`` sets up MLflow's tracing anew: it sends what is waiting
and closes the processor that sent it. A trace that is still open began with that
processor and ends with it. MLflow means to send it on the spot then, but a closed
OpenTelemetry processor refuses it ("Processor is already shutdown, ignoring
call"), and the trace is lost. In the server process that is a chat being answered
while an evaluation of another one starts.

So a processor that was replaced stays in service, and is closed at a later change
once no trace that began with it is open. All spans of a trace go through the one it
began with: another one sends them later than the end of their trace, and MLflow
takes the trace for damaged. That one also keeps its own server, which may no longer
be the one in use.

This changes two functions inside MLflow, which has no public way to say it;
``test_open_traces`` runs against the installed version.
"""

import threading
from typing import TYPE_CHECKING, Callable, List, Optional

if TYPE_CHECKING:
    from mlflow.tracing.processor.base_mlflow import BaseMlflowSpanProcessor
    from mlflow.tracing.trace_manager import _Trace
    from opentelemetry.sdk.trace import ReadableSpan

#: As long as MLflow itself waits for a processor it replaces.
_SENDING_SECONDS = 30.0


def _sender_of(trace: Optional["_Trace"]) -> Optional["BaseMlflowSpanProcessor"]:
    """The processor that ``trace`` began with."""
    from mlflow.tracing.processor.base_mlflow import BaseMlflowSpanProcessor

    root = trace.get_root_span() if trace is not None else None
    began_with = getattr(getattr(root, "_span", None), "_span_processor", None)
    for processor in getattr(began_with, "_span_processors", ()):
        if isinstance(processor, BaseMlflowSpanProcessor):
            return processor
    return None


def _senders_in_use() -> List["BaseMlflowSpanProcessor"]:
    """The processors that the traces with an open span began with."""
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    manager = InMemoryTraceManager.get_instance()
    with manager._lock:
        is_open = [
            trace
            for trace in list(manager._traces.values())
            if any(s.end_time_ns is None for s in list(trace.span_dict.values()))
        ]
        return [sender for trace in is_open if (sender := _sender_of(trace))]


def _end_where_it_began(
    end: Callable[["BaseMlflowSpanProcessor", "ReadableSpan"], None],
) -> Callable[["BaseMlflowSpanProcessor", "ReadableSpan"], None]:
    """MLflow's ``on_end``, by the processor that the span's trace began with."""

    def on_end(processor: "BaseMlflowSpanProcessor", span: "ReadableSpan") -> None:
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        manager = InMemoryTraceManager.get_instance()
        context = span.context
        trace_id = context and manager.get_mlflow_trace_id_from_otel_id(
            context.trace_id
        )
        sender = None
        if trace_id:
            with manager.get_trace(trace_id) as trace:
                sender = _sender_of(trace)
        end(sender or processor, span)

    return on_end


class _RetireWhenDone:
    """MLflow's ``retire_batch_processor``, put off while a trace needs the processor."""

    def __init__(self, retire: Callable[["BaseMlflowSpanProcessor"], None]) -> None:
        self._retire = retire
        self._replaced: List["BaseMlflowSpanProcessor"] = []
        self._changing = threading.Lock()

    def __call__(self, processor: "BaseMlflowSpanProcessor") -> None:
        from src.services.mlflow.trace_context import wait_until_sent

        if processor._batch_delegate is None:
            return  # it sends on the spot, and is never closed
        # What has ended is sent before the change, as MLflow does it.
        wait_until_sent(processor, _SENDING_SECONDS)
        with self._changing:
            earlier = [old for old in self._replaced if old is not processor]
            in_use = _senders_in_use()
            needed = [old for old in earlier if old in in_use]
            # Never closed at once: until the change is made, a trace can still
            # begin with it.
            self._replaced = [*needed, processor]
            for old in earlier:
                if old not in needed:
                    self._retire(old)


def keep_open_traces() -> None:
    """Have MLflow keep what open traces need. Call before a trace begins."""
    from mlflow.tracing.processor import base_mlflow

    retire = base_mlflow.retire_batch_processor
    if not isinstance(retire, _RetireWhenDone):
        base_mlflow.retire_batch_processor = _RetireWhenDone(retire)
        processor = base_mlflow.BaseMlflowSpanProcessor
        setattr(processor, "on_end", _end_where_it_began(processor.on_end))
