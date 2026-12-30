"""Which MLflow server this process talks to, while several jobs use MLflow.

MLflow keeps one server for the whole process, and Kasal uses two: Databricks
and the one a teamspace sets in Configuration → MLflow. A job that only switches
and switches back moves every other job with it, minutes-long evaluations
included, and their records then go to the wrong server.

So jobs on the same server share it, one that needs another server waits until
they are done, and the last one out puts back what was there (unless a job ``stay``s).
"""

import os
import threading
from contextlib import contextmanager
from typing import Iterator, Optional

from src.core.exceptions import KasalError

DATABRICKS = "databricks"

#: Seconds a short job (one a person waits for) waits for its turn.
SHORT_WAIT = 10.0
#: Seconds a background job waits: others can take many minutes.
LONG_WAIT = 1800.0

_changed = threading.Condition()
#: The jobs under way, the server they share, and the one to put back after them.
_jobs = 0
_shared: Optional[str] = None
_before: Optional[str] = None


class TrackingServerBusy(KasalError):
    """Other jobs kept MLflow on another server for too long (503)."""

    status_code = 503
    detail = "MLflow is in use with another server. Try again in a few minutes."


@contextmanager
def tracking_server(
    uri: Optional[str], wait_seconds: Optional[float] = None, *, stay: bool = False
) -> Iterator[None]:
    """Have MLflow use the server at ``uri`` in this block; ``None`` keeps it on
    the one the process has by itself. Blocking: call it from a worker thread.

    ``stay`` leaves the process on that server afterwards, for work that comes
    back to it all the time: every switch makes MLflow send and close what it
    has, in the time of whoever switches.

    Raises:
        TrackingServerBusy: another server was still in use after ``wait_seconds``
            (``SHORT_WAIT`` unless given).
    """
    _join(uri, SHORT_WAIT if wait_seconds is None else wait_seconds)
    if stay:
        # MLflow also writes the server there, for the processes this one starts.
        # They set up their own, from what ``main.py`` launches with.
        os.environ["MLFLOW_TRACKING_URI"] = DATABRICKS
    try:
        yield
    finally:
        _leave(stay_at=uri if stay else None)


def _join(uri: Optional[str], wait_seconds: float) -> None:
    global _jobs, _shared, _before
    import mlflow

    with _changed:
        if not _changed.wait_for(
            lambda: not _jobs or _shared == (uri or _before), timeout=wait_seconds
        ):
            raise TrackingServerBusy()
        before = _before if _jobs else mlflow.get_tracking_uri()
        wanted = uri or before
        _choose(wanted)
        _jobs, _shared, _before = _jobs + 1, wanted, before


def _leave(stay_at: Optional[str] = None) -> None:
    global _jobs, _before

    with _changed:
        _jobs -= 1
        _before = stay_at or _before
        if not _jobs:
            _changed.notify_all()
            _choose(_before)


def _choose(uri: Optional[str]) -> None:
    """Switch only when needed: a switch also resets MLflow's tracing."""
    import mlflow

    if uri and mlflow.get_tracking_uri() != uri:
        mlflow.set_tracking_uri(uri)


def in_use_elsewhere(uri: str) -> bool:
    """Whether a job has MLflow on another server than ``uri`` right now."""
    with _changed:
        return bool(_jobs) and _shared != uri
