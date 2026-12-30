"""Opening an evaluation's MLflow run while other evaluations are under way.

MLflow keeps two things for the whole process: the active experiment, and the
run to continue when ``MLFLOW_RUN_ID`` is set. So a run is opened one at a time,
in the experiment it belongs to, and nothing is left behind for the next one.

What is written to the run a thread has opened stays with it. A trace does not:
MLflow stores it with the run that was started last in the whole process, which
can be another teamspace's. So an evaluation stores its rows itself
(``stored_rows``) instead of leaving that to ``mlflow.genai.evaluate``.
"""

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Sequence

from src.core.logger import LoggerManager
from src.services.mlflow.local import ensure_experiment
from src.services.mlflow.mlflow_parent_setup import release_process_binding
from src.services.mlflow.trace_context import traces_stored_at
from src.services.mlflow.tracking_server import DATABRICKS

if TYPE_CHECKING:
    from mlflow import ActiveRun
    from mlflow.entities import Experiment

logger = LoggerManager.get_instance().system

_opening = threading.Lock()


def create_experiment(
    name: str, group_id: Optional[str], tracking_uri: str = DATABRICKS
) -> None:
    """Create ``group_id``'s experiment unless it is there. On a server of one's
    own, one that was deleted in MLflow comes back, as it does for a trace."""
    import mlflow

    with _opening:
        if tracking_uri != DATABRICKS:
            ensure_experiment(tracking_uri, name)
        release_process_binding(group_id)
        mlflow.set_experiment(name)


@contextmanager
def new_evaluation_run(
    job_id: str, experiment_name: str, group_id: Optional[str]
) -> Iterator["ActiveRun"]:
    """A new run for the evaluation of ``job_id``, active in this thread."""
    import mlflow

    with _opening:
        release_process_binding(group_id)
        mlflow.set_experiment(experiment_name)
        opened = mlflow.start_run(run_name=f"evaluation-{job_id}")
    with opened as run:
        yield run


@contextmanager
def continued_evaluation_run(run_id: str, group_id: Optional[str]) -> Iterator[None]:
    """The run ``new_evaluation_run`` made, active again in this thread."""
    import mlflow

    with _opening:
        _record_no_model_calls()
        release_process_binding(group_id)
        experiment = _choose_experiment_of(run_id)
        _end_other_run(run_id)
        opened = mlflow.start_run(run_id=run_id)
    with opened as run, traces_stored_at(_trace_location(run, experiment)):
        yield


def stored_rows(
    rows: Sequence[Dict[str, object]], run_id: str
) -> List[Dict[str, object]]:
    """The rows to judge, each with the trace its scores are attached to, stored
    with ``run_id``. Call inside ``continued_evaluation_run``.

    While tracing is switched off, as a chat of a teamspace without MLflow does
    for the whole process, nothing is stored: the row is judged without.
    """
    import mlflow
    from mlflow.entities import NoOpSpan
    from mlflow.tracking import MlflowClient

    stored = []
    for row in rows:
        if "trace" not in row:
            with mlflow.start_span(
                name="evaluated answer", span_type="CHAIN", run_id=run_id
            ) as span:
                span.set_inputs(row.get("inputs"))
                span.set_outputs(row.get("outputs"))
            if isinstance(span, NoOpSpan):
                stored.append(row)
                continue
            trace = MlflowClient().get_trace(span.trace_id, display=False, flush=True)
            row = {**row, "trace": trace}
        stored.append(row)
    return stored


def _record_no_model_calls() -> None:
    """Keep MLflow from tracing every model call of the process, chats of other
    teamspaces included, for as long as it evaluates: it does so unless told not
    to. This process traces its own calls itself."""
    import mlflow

    mlflow.autolog(disable=True, silent=True)


def _trace_location(run: "ActiveRun", experiment: Optional["Experiment"]) -> object:
    """Where the experiment of ``run`` keeps its traces: its Unity Catalog tables
    when it has them, else the experiment itself."""
    from mlflow.entities.trace_location import MlflowExperimentLocation

    return getattr(experiment, "trace_location", None) or MlflowExperimentLocation(
        run.info.experiment_id
    )


def _end_other_run(run_id: str) -> None:
    """Close a run an earlier job left open in this worker thread."""
    import mlflow

    try:
        active = mlflow.active_run()
        if active and active.info.run_id != run_id:
            mlflow.end_run()
    except Exception as exc:  # noqa: BLE001 — start_run says so if it matters
        logger.debug("Could not end stale active run: %s", exc)


def _choose_experiment_of(run_id: str) -> Optional["Experiment"]:
    """The run's experiment, made the active one: MLflow continues no other run."""
    import mlflow
    from mlflow.tracking import MlflowClient

    try:
        client = MlflowClient()
        experiment = client.get_experiment(client.get_run(run_id).info.experiment_id)
        if experiment and getattr(experiment, "name", None):
            return mlflow.set_experiment(experiment.name)
    except Exception as exc:  # noqa: BLE001 — start_run says so if it matters
        logger.debug("Could not choose the evaluation run's experiment: %s", exc)
    return None
