"""What else switches MLflow's server leaves an evaluation under way alone.

An evaluation runs for minutes. Meanwhile someone opens Optimize, saves the
settings, follows a trace link or chats in another teamspace.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import mlflow
import pytest

from src.services.mlflow import mlflow_parent_setup, tracking_server
from src.services.mlflow.experiment_setup import create_databricks_experiment
from src.services.mlflow.service import _experiment_id_by_name
from src.services.mlflow.tracking_server import TrackingServerBusy, in_use_elsewhere
from src.services.prompt_optimization.gepa.mlflow_session import (
    MLflowBackend,
    mlflow_session,
)

LOCAL = "http://127.0.0.1:1"
AUTH = SimpleNamespace(workspace_url="https://workspace.example.com", token="t")


@pytest.fixture(autouse=True)
def process(monkeypatch):
    """The real choice of a server; no server is called."""
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri("databricks")
    monkeypatch.setattr(tracking_server, "SHORT_WAIT", 0.01)
    monkeypatch.setattr(mlflow, "set_experiment", MagicMock())
    monkeypatch.setattr(mlflow, "get_experiment_by_name", MagicMock())
    yield
    monkeypatch.undo()
    mlflow.set_tracking_uri(before)


def test_reading_the_judges_does_not_move_it():
    reading = mlflow_session(MLflowBackend(kind="local", experiment="e", uri=LOCAL))
    reading.__enter__()
    with tracking_server.tracking_server(LOCAL):
        reading.__exit__(None, None, None)

        assert mlflow.get_tracking_uri() == LOCAL


def test_reading_the_judges_of_another_server_does_not_move_it():
    databricks = MLflowBackend(kind="databricks", experiment="/e", auth=AUTH)
    with tracking_server.tracking_server(LOCAL):
        with pytest.raises(TrackingServerBusy):
            with mlflow_session(databricks):
                pytest.fail("it moved the evaluation")

        assert mlflow.get_tracking_uri() == LOCAL


def test_saving_the_settings_of_a_databricks_teamspace_does_not_move_it():
    with tracking_server.tracking_server(LOCAL):
        with pytest.raises(TrackingServerBusy):
            create_databricks_experiment(AUTH, "/Shared/e")

        assert mlflow.get_tracking_uri() == LOCAL


def test_a_trace_link_of_a_databricks_teamspace_does_not_move_it():
    with tracking_server.tracking_server(LOCAL):
        assert _experiment_id_by_name(AUTH, "/Shared/e") == ""

        assert mlflow.get_tracking_uri() == LOCAL


@pytest.fixture
def signed_in(monkeypatch):
    for name in ("HOST", "CLIENT_ID", "CLIENT_SECRET"):
        monkeypatch.setenv(f"DATABRICKS_{name}", "https://workspace.example.com")
    sign_in = MagicMock()
    sign_in.return_value.config.authenticate.return_value = {
        "Authorization": "Bearer t"
    }
    monkeypatch.setattr("databricks.sdk.WorkspaceClient", sign_in)


def _prepare_a_chat():
    return mlflow_parent_setup._setup_sync("/Shared/e", None, None, None, "Chat")


@pytest.mark.usefixtures("signed_in")
def test_a_chat_of_a_databricks_teamspace_goes_untraced_meanwhile():
    with tracking_server.tracking_server(LOCAL):
        assert (_prepare_a_chat(), mlflow.get_tracking_uri()) == (False, LOCAL)


@pytest.mark.usefixtures("signed_in")
def test_an_evaluation_does_not_move_a_chat_that_is_being_prepared(monkeypatch):
    seen = []

    def set_experiment(name):
        seen.append((in_use_elsewhere(LOCAL), mlflow.get_tracking_uri()))
        raise RuntimeError("enough")

    monkeypatch.setattr(mlflow, "set_experiment", set_experiment)
    with pytest.raises(RuntimeError, match="enough"):
        _prepare_a_chat()

    assert seen == [(True, "databricks")]
    assert not in_use_elsewhere(LOCAL)


def test_optimizing_a_crew_counts_as_using_the_server(monkeypatch):
    from src.services.prompt_optimization import crew_runner

    seen = []

    def start(job):
        seen.append((in_use_elsewhere("databricks"), mlflow.get_tracking_uri()))
        raise RuntimeError("enough")

    monkeypatch.setattr(crew_runner, "_start_run", start)
    monkeypatch.setattr(mlflow, "set_registry_uri", MagicMock())
    monkeypatch.setattr(mlflow, "MlflowClient", MagicMock())
    monkeypatch.setattr(
        crew_runner,
        "CrewOptimizationJob",
        lambda loop, **options: SimpleNamespace(loop=loop, **options),
    )
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "x")
    with pytest.raises(RuntimeError, match="enough"):
        crew_runner.CrewRunnerMixin._execute_crew_optimization_sync(
            MagicMock(), registry_uri=LOCAL
        )

    assert seen == [(True, LOCAL)]
    assert not in_use_elsewhere("databricks")


def _optimize_a_template(registry_uri=LOCAL):
    from src.services.prompt_optimization.template_runner import TemplateRunnerMixin

    TemplateRunnerMixin._execute_optimization_sync(
        loop=MagicMock(),
        template_name="detect_intent",
        baseline="b",
        examples=["e"],
        input_key="message",
        target_model="m",
        judge_model="j",
        reflection_model="r",
        max_metric_calls=1,
        registry_uri=registry_uri,
        prompt_name="p",
        group_context=None,
    )


def test_optimizing_a_template_counts_as_using_the_server(monkeypatch):
    seen = []

    def register(**prompt):
        seen.append((in_use_elsewhere("databricks"), mlflow.get_tracking_uri()))
        raise RuntimeError("enough")

    monkeypatch.setattr(mlflow, "set_registry_uri", MagicMock())
    client = MagicMock(register_prompt=register)
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **options: client)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "x")
    with pytest.raises(RuntimeError, match="enough"):
        _optimize_a_template()

    assert seen == [(True, LOCAL)]
    assert not in_use_elsewhere("databricks")


@pytest.mark.parametrize("kind", ["crew", "template"])
def test_an_optimization_that_fails_early_gives_the_server_back(monkeypatch, kind):
    from src.services.prompt_optimization import crew_runner, template_runner

    monkeypatch.setattr(mlflow, "set_registry_uri", MagicMock())
    monkeypatch.setattr(mlflow, "MlflowClient", MagicMock())
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "x")
    fail = MagicMock(side_effect=RuntimeError("enough"))
    monkeypatch.setattr(crew_runner, "_disable_autologging", fail)
    monkeypatch.setattr(template_runner, "_make_reflection_fn", fail)
    monkeypatch.setattr(
        crew_runner,
        "CrewOptimizationJob",
        lambda loop, **options: SimpleNamespace(loop=loop, **options),
    )
    with pytest.raises(RuntimeError, match="enough"):
        if kind == "crew":
            crew_runner.CrewRunnerMixin._execute_crew_optimization_sync(
                MagicMock(), registry_uri=LOCAL
            )
        _optimize_a_template()

    assert not in_use_elsewhere("databricks")
    assert mlflow.get_tracking_uri() == "databricks"


def test_an_optimization_on_databricks_is_not_moved_either(monkeypatch):
    seen = []
    monkeypatch.setattr(mlflow, "set_registry_uri", MagicMock())
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "x")

    def register(**prompt):
        seen.append(in_use_elsewhere(LOCAL))
        raise RuntimeError("enough")

    client = MagicMock(register_prompt=register)
    monkeypatch.setattr(mlflow, "MlflowClient", lambda **options: client)
    with pytest.raises(RuntimeError, match="enough"):
        _optimize_a_template("databricks-uc")

    assert seen == [True]


def test_deploying_a_crew_does_not_move_it(monkeypatch):
    from src.services.deployment.crew import CrewDeploymentService

    monkeypatch.setattr(mlflow, "start_run", MagicMock())
    crew = {"name": "c", "agents": [], "tasks": []}
    deploy = CrewDeploymentService(MagicMock())._create_mlflow_model_blocking
    with tracking_server.tracking_server(LOCAL):
        with pytest.raises(TrackingServerBusy):
            deploy(crew, MagicMock())

        assert mlflow.get_tracking_uri() == LOCAL
