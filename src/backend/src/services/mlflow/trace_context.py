"""Bind hosted UC tracing to the requesting async task, never another teamspace.

MLflow's public set_destination rejects UnityCatalog table-prefix locations.
set_experiment uses the destination registry internally but writes its global
slot. Keep this compatibility seam in one place and exercise it against the
installed SDK: its context-local slot is what the UC processor and exporter read.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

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


def has_destination() -> bool:
    return _destination.get() is not None
