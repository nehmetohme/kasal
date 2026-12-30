"""Tracing the server process's work to a teamspace's own MLflow server.

The server a teamspace sets in Configuration → MLflow, for work done in the
FastAPI process: chats, planning, generation. A crew or flow subprocess holds a
single run and points all of MLflow at it (``mlflow_setup._setup_local_mlflow``).
This process holds every teamspace's work at once, so the choice is bound to the
caller's context. MLflow itself has one server at a time: a trace is a job on it
like any other (``tracking_server``) until it is SENT, and MLflow then stays
there until a job needs another server.
"""

import asyncio
import logging
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, ContextManager, Dict, Iterator, Optional, Tuple

from src.services.mlflow.trace_context import (
    sending_of_recorded_traces,
    traces_stored_at,
)
from src.services.mlflow.tracking_server import TrackingServerBusy, tracking_server

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OwnServer:
    uri: str
    experiment_id: str


_chosen: ContextVar[Optional[OwnServer]] = ContextVar(
    "kasal_own_mlflow_server", default=None
)
# teamspace -> (its server, when to look again)
_known: Dict[str, Tuple[OwnServer, float]] = {}

#: Seconds MLflow is kept on a server that does not take its traces.
_SEND_LIMIT = 60.0

_count_lock = threading.Lock()
_open_traces = 0


def own_server_chosen() -> bool:
    """Whether this context's traces go to a server of the teamspace's own."""
    return _chosen.get() is not None


def own_server_trace_open() -> bool:
    """Whether this process is recording, or still sending, a trace to one."""
    return _open_traces > 0


def forget_own_servers() -> None:
    _known.clear()


async def choose_known_server(group_key: str) -> bool:
    """Bind the teamspace's server if it was looked up lately; else bind none."""
    server, until = _known.get(group_key, (None, 0.0))
    if server is None or until <= time.monotonic():
        _chosen.set(None)
        return False
    await _choose(server)
    return True


async def _choose(server: OwnServer) -> None:
    """Bind it, and have MLflow there already when a trace opens on the loop."""
    import mlflow

    _chosen.set(server)
    if mlflow.get_tracking_uri() != server.uri:
        await asyncio.to_thread(_move_to, server.uri)


def _move_to(uri: str) -> None:
    try:
        with tracking_server(uri, wait_seconds=0, stay=True):
            pass
    except TrackingServerBusy:
        logger.debug("MLflow is in use with another server; not moved yet")


async def choose_own_server(
    group_key: str, group_id: Optional[str], ttl_seconds: float, label: str
) -> Optional[bool]:
    """Bind the server the teamspace configured.

    None when it configured none (its traces go to Databricks), False when that
    server cannot be used now.
    """
    from src.services.mlflow.mlflow_setup import _configured_local_target

    try:
        target = await _configured_local_target(group_id)
    except Exception as exc:  # noqa: BLE001 — tracing never fails the caller
        logger.warning("[%s] Own MLflow server not resolved: %s", label, exc)
        return None
    if target is None:
        return None
    server = await asyncio.to_thread(_connect, *target, label)
    if server is None:
        return False
    _known[group_key] = (server, time.monotonic() + ttl_seconds)
    await _choose(server)
    return True


def _connect(uri: str, experiment: str, label: str) -> Optional[OwnServer]:
    from src.services.mlflow import local

    if not local.is_reachable(uri):
        logger.info("[%s] No MLflow server at %s; not traced", label, uri)
        return None
    return OwnServer(uri, local.ensure_experiment(uri, experiment))


@contextmanager
def on_chosen_server() -> Iterator[bool]:
    """Have MLflow on this context's own server while a trace is recorded.

    Yields False when it cannot be: another job has MLflow on another server.
    The trace is then left out rather than written there. Yields True, and
    changes nothing, for a context without a server of its own.

    MLflow is kept there until the trace is sent, which is after the block. The
    caller, who may be on the event loop, does not wait for that.
    """
    global _open_traces
    server = _chosen.get()
    if server is None:
        yield True
        return

    from mlflow.entities.trace_location import MlflowExperimentLocation

    turn = tracking_server(server.uri, wait_seconds=0, stay=True)
    try:
        turn.__enter__()
    except TrackingServerBusy:
        logger.info("A job is using another MLflow server — not traced")
        yield False
        return
    with _count_lock:
        _open_traces += 1
    try:
        with traces_stored_at(MlflowExperimentLocation(server.experiment_id)):
            yield True
    finally:
        threading.Thread(
            target=_leave_once_sent,
            args=(turn, sending_of_recorded_traces()),
            daemon=True,
        ).start()


def _leave_once_sent(
    turn: ContextManager[None], wait_until_sent: Callable[[float], None]
) -> None:
    global _open_traces
    try:
        wait_until_sent(_SEND_LIMIT)
    except Exception:  # noqa: BLE001 — a lost trace is no reason to stay forever
        logger.debug("Could not wait for MLflow to send", exc_info=True)
    finally:
        with _count_lock:
            _open_traces -= 1
        turn.__exit__(None, None, None)
