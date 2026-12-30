"""Evaluate a completed run without being asked, when its workspace wants that.

``finalization`` calls ``schedule_automatic_evaluation`` once a run's COMPLETED
status is stored. The evaluation is the one a user starts by hand, run in the
background: it never delays the run, and a failure is only a warning.

A run is evaluated when its own teamspace has tracing, evaluation and automatic
evaluation on in Configuration → MLflow, and it has no evaluation yet. The test
runs of a prompt optimization are left out.
"""

import asyncio
import logging

from src.db.session import routed_scoped_session
from src.services.execution.run_records import RunRecordService
from src.utils.user_context import GroupContext

logger = logging.getLogger(__name__)

#: ``execution_history.trigger_type`` of the runs a prompt optimization starts to
#: test its prompts. It scores them itself.
OPTIMIZATION_TRIGGER = "optimization"

#: Runs being evaluated now: the end of a run can be written more than once, and
#: the evaluation's id is only stored when MLflow has answered.
_in_progress: set[str] = set()
#: Starting one holds a database connection while MLflow answers, so runs that
#: finish together take turns.
_one_start_at_a_time = asyncio.Lock()


def schedule_automatic_evaluation(job_id: str) -> None:
    """Evaluate ``job_id`` in the background if its teamspace asks for it."""
    from src.services.execution.run_shutdown import start_background

    work = _evaluate(job_id)
    try:
        start_background(work, name=f"automatic-evaluation-{job_id}")
    except RuntimeError:  # called from a thread with no loop
        work.close()
        logger.warning("Run %s is not evaluated: no running event loop", job_id)


async def _evaluate(job_id: str) -> None:
    if job_id in _in_progress:
        return
    _in_progress.add(job_id)
    try:
        async with _one_start_at_a_time:
            await _evaluate_if_wanted(job_id)
    except Exception as error:  # noqa: BLE001 — the run is finished and stays as it is
        logger.warning("Automatic evaluation of run %s failed: %s", job_id, error)
    finally:
        _in_progress.discard(job_id)


async def _evaluate_if_wanted(job_id: str) -> None:
    from src.services.mlflow.service import MLflowService

    async with routed_scoped_session() as session:
        run = await RunRecordService(session).get_run_by_job_id(job_id)
        if run is None or not run.group_id or run.mlflow_evaluation_run_id:
            return
        if run.trigger_type == OPTIMIZATION_TRIGGER:
            return
        mlflow = MLflowService(session, group_id=run.group_id)
        if not await mlflow.evaluates_automatically():
            return
        await mlflow.trigger_evaluation(
            job_id,
            group_context=GroupContext(
                group_ids=[run.group_id], group_email=run.group_email
            ),
        )
