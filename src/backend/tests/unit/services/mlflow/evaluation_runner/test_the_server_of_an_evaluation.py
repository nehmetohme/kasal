"""An evaluation is written to the MLflow server it was given, on the real library."""

import shutil
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.tracking import MlflowClient, fluent

from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner
from src.services.mlflow.tracking_server import tracking_server

NAME = "kasal-team-a-traces"


@pytest.fixture(scope="module")
def empty_store(tmp_path_factory):
    """MLflow takes seconds to set up a store, so it is done once and copied."""
    path = tmp_path_factory.mktemp("mlflow") / "empty.db"
    MlflowClient(f"sqlite:///{path}").search_experiments()
    return path


@pytest.fixture(autouse=True)
def servers(empty_store, tmp_path, monkeypatch):
    """The server the process uses, and the one from Configuration → MLflow."""
    monkeypatch.chdir(tmp_path)  # MLflow keeps artifacts in ./mlruns
    for name in ("process", "configured"):
        shutil.copy(empty_store, tmp_path / f"{name}.db")
    before = mlflow.get_tracking_uri()
    process, configured = (
        f"sqlite:///{tmp_path}/{name}.db" for name in ("process", "configured")
    )
    mlflow.set_tracking_uri(process)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.setenv(name, "x")  # so that it is put back afterwards
        monkeypatch.delenv(name)
    yield SimpleNamespace(process=process, configured=configured)
    monkeypatch.undo()
    mlflow.set_tracking_uri(before)


class _Evaluation(MLflowEvaluationRunner):
    """The real runner, with a judge that needs no model."""

    during_judging = staticmethod(lambda: None)

    def __init__(self, tracking_uri):
        super().__init__(
            exec_obj=SimpleNamespace(
                id=1, group_id="team-a", status="COMPLETED", mlflow_trace_id=None
            ),
            job_id="job-1",
            inputs_text="question",
            prediction_text="answer",
            judge_model_route="m",
            judge_model_defaulted=False,
            experiment_name=NAME,
            tracking_uri=tracking_uri,
        )

    def _run_genai_evaluate(self, eval_data, scorers):
        self.during_judging()

    def _log_evaluation_results(self, eval_result, scorers):
        mlflow.log_metric("relevance", 1.0)


def _runs(uri):
    client = MlflowClient(uri)
    ids = [e.experiment_id for e in client.search_experiments()]
    return client.search_runs(ids)


def test_it_is_written_to_the_configured_server_and_nowhere_else(servers):
    evaluation = _Evaluation(servers.configured)
    run_id = evaluation.create_run(None)["run_id"]
    evaluation.complete_evaluation(run_id, None)

    (run,) = _runs(servers.configured)
    assert (run.info.run_id, run.data.metrics["relevance"]) == (run_id, 1.0)
    assert _runs(servers.process) == []
    assert mlflow.get_tracking_uri() == servers.process


def test_it_stays_there_when_something_else_is_done_with_mlflow(servers):
    """Optimize reads the judges from the same server every few seconds, and put
    the process's own server back each time."""
    evaluation = _Evaluation(servers.configured)
    run_id = evaluation.create_run(None)["run_id"]
    reading = tracking_server(servers.configured)
    reading.__enter__()
    evaluation.during_judging = lambda: reading.__exit__(None, None, None)
    evaluation.complete_evaluation(run_id, None)

    (run,) = _runs(servers.configured)
    assert run.data.metrics["relevance"] == 1.0


def test_an_experiment_deleted_in_mlflow_comes_back(servers):
    client = MlflowClient(servers.configured)
    client.delete_experiment(client.create_experiment(NAME))

    run_id = _Evaluation(servers.configured).create_run(None)["run_id"]

    experiment = client.get_experiment(client.get_run(run_id).info.experiment_id)
    assert (experiment.name, experiment.lifecycle_stage) == (NAME, "active")
