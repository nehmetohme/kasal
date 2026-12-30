"""Starting an MLflow evaluation of one finished run.

``MLflowService.trigger_evaluation`` hands off here. The run is scored with
MLflow 3's GenAI judges against the SAME experiment tracing and GEPA use: the
evaluation run is created in a thread (MLflow calls block), its id is recorded on
the execution so the UI can link to it, and the judges then complete in the
background while the request returns.
"""

import asyncio
from typing import TYPE_CHECKING, Dict, Optional, Protocol

from src.core.exceptions import KasalError
from src.core.logger import LoggerManager
from src.services.execution.run_records import RunRecordService
from src.services.mlflow import local
from src.services.mlflow.run_links import (
    evaluation_input_text,
    evaluation_prediction_text,
)
from src.services.mlflow.tracking_server import DATABRICKS
from src.services.settings.models import ModelConfigService
from src.utils.auth_context import AuthContext
from src.utils.user_context import GroupContext

if TYPE_CHECKING:
    from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner

logger = LoggerManager.get_instance().system

#: Evaluations completing in the background. The loop keeps only a weak
#: reference to a task, so an unreferenced one can be collected mid-run.
_PENDING_EVALUATIONS: "set[asyncio.Task[None]]" = set()

#: How many evaluations judge at once. Each holds a thread of the pool the whole
#: server shares for minutes; the others wait their turn.
MAX_JUDGING = 2
_judging = asyncio.Semaphore(MAX_JUDGING)


class _EvaluationHost(Protocol):
    """What starting an evaluation reads from ``MLflowService``."""

    @property
    def group_id(self) -> Optional[str]: ...

    @property
    def execution_service(self) -> RunRecordService: ...

    @property
    def model_config_service(self) -> ModelConfigService: ...

    async def is_evaluation_enabled(self) -> bool: ...

    async def configured_judge_model(self) -> Optional[str]: ...

    async def _resolve_judge_model(
        self, configured_judge_model: Optional[str] = None
    ) -> str: ...

    async def configured_crew_traces_experiment(self) -> str: ...

    async def _configured_workspace_url(self) -> Optional[str]: ...

    async def configured_local_uri(self) -> Optional[str]: ...

    async def advanced_settings(self) -> Dict[str, int]: ...

    async def _store_evaluation_run_id(
        self, job_id: str, info: Dict[str, object]
    ) -> None: ...


async def trigger_run_evaluation(
    host: _EvaluationHost, job_id: str, group_context: Optional[GroupContext] = None
) -> Dict[str, object]:
    """
    MLflow 3.x-style evaluation for agent runs leveraging existing traces where possible.
    - Builds a minimal evaluation dataset from the recorded execution (and traces if available)
    - Runs mlflow.genai.evaluate with the built-in judges, called through
      LLMManager under ``group_context`` (see ``evaluation_judges``)
    - Returns the evaluation run metadata for deep-linking in the UI, with its
      ``url`` when it is on the teamspace's own MLflow server
    """
    logger.info(
        "Triggering MLflow evaluation for job_id=%s, group_id=%s",
        job_id,
        host.group_id,
    )

    # Check toggle
    if not await host.is_evaluation_enabled():
        raise RuntimeError("MLflow evaluation is disabled for this workspace")

    # Load execution by job_id (respect group isolation if provided)
    exec_obj = await host.execution_service.get_run_by_job_id(
        job_id=job_id,
        group_ids=[host.group_id] if host.group_id else None,
    )
    if not exec_obj:
        raise RuntimeError(f"No execution found for job_id={job_id}")

    from src.services.mlflow.evaluation_judges import (
        current_judge_route,
        resolve_judge_model,
    )

    # Resolve judge model using the model configuration system
    configured_judge = await host.configured_judge_model()
    judge_model_route = await host._resolve_judge_model(configured_judge)
    judge_model = await resolve_judge_model(configured_judge, host.model_config_service)
    tracking_uri = await evaluation_server(host)
    auth_context = (
        await evaluation_auth(host.group_id, judge_model_route)
        if tracking_uri == DATABRICKS
        else None
    )

    # Create evaluation runner with extracted parameters
    from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner

    runner = MLflowEvaluationRunner(
        exec_obj=exec_obj,
        job_id=job_id,
        # From the execution record: the fallback when traces are unavailable.
        inputs_text=evaluation_input_text(exec_obj.inputs or {}),
        prediction_text=evaluation_prediction_text(exec_obj.result),
        judge_model_route=judge_model_route,
        judge_model_defaulted=judge_model_route.endswith(
            "databricks-claude-sonnet-4-5"
        ),
        # Evaluate against the SAME experiment tracing/GEPA use — the
        # configured name (Configuration.tsx), not a hardcoded default.
        experiment_name=await host.configured_crew_traces_experiment(),
        max_rows=(await host.advanced_settings())["evaluation_max_rows"],
        judge_model=judge_model,
        judge_route=current_judge_route(group_context, host.group_id),
        tracking_uri=tracking_uri,
    )

    # Create evaluation run in background thread
    info: Dict[str, object] = await asyncio.to_thread(runner.create_run, auth_context)
    _schedule_evaluation_completion(runner, info, auth_context, job_id)
    await host._store_evaluation_run_id(job_id, info)
    if tracking_uri == DATABRICKS:
        return info
    url = local.run_url(tracking_uri, str(info["experiment_id"]), str(info["run_id"]))
    return {**info, "url": url}


async def evaluation_server(host: _EvaluationHost) -> str:
    """The MLflow server an evaluation is written to: the one Configuration →
    MLflow names as in use. Databricks when a workspace is configured, else the
    teamspace's own server.

    Raises:
        KasalError: that server does not answer (503).
    """
    if await host._configured_workspace_url():
        return DATABRICKS
    uri = await host.configured_local_uri()
    if not uri:
        return DATABRICKS
    if not await asyncio.to_thread(local.is_reachable, uri):
        raise KasalError(
            f"No MLflow server answers at {uri}. Start it, or change it in "
            "Configuration → MLflow.",
            status_code=503,
        )
    return uri


async def evaluation_auth(
    group_id: Optional[str], judge_model_route: str
) -> Optional[AuthContext]:
    """The auth a Databricks-served judge is called with; None for others.

    PAT/SPN, never OBO, to avoid scope issues (as the crew subprocess does).
    """
    if not judge_model_route.startswith("databricks/"):
        return None
    from src.utils.databricks_auth import get_auth_context
    from src.utils.user_context import UserContext

    # UserContext is a contextvar: set the group explicitly so
    # get_auth_context() finds this group's credential.
    if group_id:
        UserContext.set_group_context(
            GroupContext(group_ids=[group_id], group_email=None, access_token=None)
        )
        logger.info(
            "[MLflowService] Set UserContext with group_id=%s for PAT lookup",
            group_id,
        )
    auth_context = await get_auth_context(user_token=None)
    if not auth_context:
        raise RuntimeError("Failed to configure authentication for MLflow evaluation")
    return auth_context


async def _complete_evaluation(
    runner: "MLflowEvaluationRunner",
    run_id: str,
    auth_context: Optional[AuthContext],
) -> None:
    async with _judging:
        await asyncio.to_thread(runner.complete_evaluation, run_id, auth_context)


def _schedule_evaluation_completion(
    runner: "MLflowEvaluationRunner",
    info: Dict[str, object],
    auth_context: Optional[AuthContext],
    job_id: str,
) -> None:
    """Log the evaluation's metrics in the background once its run exists."""
    if not isinstance(info, dict):
        return
    logger.info(
        "[MLflowService] MLflow evaluation run created for job_id=%s: "
        "experiment_id=%s, run_id=%s",
        job_id,
        info.get("experiment_id"),
        info.get("run_id"),
    )
    run_id = info.get("run_id")
    if not run_id:
        return
    try:
        task = asyncio.create_task(
            _complete_evaluation(runner, str(run_id), auth_context)
        )
    except RuntimeError as exc:  # no running loop
        logger.warning("[MLflowService] Evaluation not scheduled: %s", exc)
        return
    _PENDING_EVALUATIONS.add(task)
    task.add_done_callback(_PENDING_EVALUATIONS.discard)
