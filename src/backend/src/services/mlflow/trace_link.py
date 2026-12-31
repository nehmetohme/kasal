"""The link from a run to its MLflow trace.

The run's page opens the trace with it, and an evaluation puts its scores there.
"""

import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from mlflow.entities import LiveSpan
    from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


async def link_run_to_trace(
    job_id: str,
    root: Optional["LiveSpan"],
    session: Optional["AsyncSession"] = None,
) -> None:
    """Store the trace of ``root`` on the run ``job_id``.

    The id comes from the root itself, never from "the last active trace" of the
    process, which can be another conversation's. A run is not worse off without
    the link, so a failure is only logged.
    """
    from mlflow.entities import NoOpSpan

    trace_id = getattr(root, "trace_id", None)
    if isinstance(root, NoOpSpan) or not isinstance(trace_id, str) or not trace_id:
        return  # nothing was recorded
    from src.services.execution.status import ExecutionStatusService

    try:
        await ExecutionStatusService.update_mlflow_trace_id(
            job_id, trace_id, session=session
        )
    except Exception:  # noqa: BLE001 — see above
        logger.warning("Could not save the run's MLflow trace link", exc_info=True)
