"""Which MLflow server an evaluation is written to, and what its page is."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.exceptions import KasalError
from src.services.mlflow.service import MLflowService

from .support import make_service

LOCAL = "http://127.0.0.1:5000"
WORKSPACE = "https://workspace.example.com"


@pytest.fixture
def evaluation():
    """A service whose runner writes nothing, and the settings of two teamspaces."""
    servers = {"g1": LOCAL, "g2": None}
    runner = MagicMock()
    runner.return_value.create_run.return_value = {
        "experiment_id": "7",
        "run_id": "r1",
        "experiment_name": "kasal-g1-traces",
    }
    auth = AsyncMock(return_value=SimpleNamespace(token="t", workspace_url=WORKSPACE))

    def service(group_id="g1", workspace=None):
        svc = make_service(group_id)
        svc.repo.is_evaluation_enabled = AsyncMock(return_value=True)
        svc.repo.get_local_tracking_uri = AsyncMock(
            side_effect=lambda group_id: servers[group_id]
        )
        svc.repo.get_advanced = AsyncMock(return_value={})
        svc.model_config_service.get_model_config = AsyncMock(
            return_value={"provider": "databricks"}
        )
        svc.execution_service.get_run_by_job_id = AsyncMock(
            return_value=SimpleNamespace(
                inputs={"question": "q"}, result="a", mlflow_trace_id=None
            )
        )
        svc._configured_workspace_url = AsyncMock(return_value=workspace)
        svc._store_evaluation_run_id = AsyncMock()
        return svc

    with (
        patch("src.services.mlflow.evaluation_runner.MLflowEvaluationRunner", runner),
        patch("src.utils.databricks_auth.get_auth_context", auth),
        patch("src.services.mlflow.local.is_reachable", return_value=True) as answers,
        patch.object(
            MLflowService,
            "configured_crew_traces_experiment",
            AsyncMock(return_value="kasal-g1-traces"),
        ),
    ):
        yield SimpleNamespace(
            service=service, runner=runner, auth=auth, answers=answers
        )


def _server(evaluation):
    return evaluation.runner.call_args.kwargs["tracking_uri"]


async def test_without_databricks_it_is_the_one_from_the_settings(evaluation):
    result = await evaluation.service().trigger_evaluation("job-1")

    assert _server(evaluation) == LOCAL
    assert result["url"] == f"{LOCAL}/#/experiments/7/runs/r1"


async def test_no_databricks_sign_in_is_needed_for_it(evaluation):
    evaluation.auth.return_value = None

    await evaluation.service().trigger_evaluation("job-1")

    evaluation.auth.assert_not_awaited()


async def test_a_databricks_workspace_comes_first(evaluation):
    result = await evaluation.service(workspace=WORKSPACE).trigger_evaluation("job-1")

    assert (_server(evaluation), result.get("url")) == ("databricks", None)


async def test_the_server_of_another_teamspace_is_not_used(evaluation):
    result = await evaluation.service("g2").trigger_evaluation("job-1")

    assert (_server(evaluation), result.get("url")) == ("databricks", None)


async def test_a_server_that_is_not_running_is_an_error_and_nothing_is_stored(
    evaluation,
):
    evaluation.answers.return_value = False
    service = evaluation.service()

    with pytest.raises(KasalError, match=f"No MLflow server answers at {LOCAL}") as e:
        await service.trigger_evaluation("job-1")

    assert e.value.status_code == 503
    evaluation.runner.assert_not_called()
    service._store_evaluation_run_id.assert_not_awaited()
