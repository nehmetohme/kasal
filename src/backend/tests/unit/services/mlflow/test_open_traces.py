"""A trace that is open while MLflow is pointed at an experiment is not lost.

Every evaluation and optimization does that, and so does the first trace of a
teamspace. MLflow then closes what sends its traces and starts anew. A chat still
being answered had begun with the old one, and its trace never arrived: MLflow
listed its steps without a question, an answer or an end.

Traces are sent in the background here, as in the app.
"""

import asyncio
import threading

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.services.mlflow.evaluation_run import new_evaluation_run
from src.services.mlflow.tracing import start_root_trace

from ..chat.traced_turn_support import (
    ModelAgent,
    looks_up,
    mlflow_store,
    says,
    traced_turn,
    tracing_ready,
)

EXPERIMENT = "chat-tools-test"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch) as uri, tracing_ready():
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
        mlflow.tracing.reset()  # it chose how to send when it was set up
        mlflow.tracing.enable()
        yield uri
        mlflow.flush_trace_async_logging()
        mlflow.tracing.reset()


def _an_evaluation_starts():
    with new_evaluation_run("other-job", EXPERIMENT, None):
        pass


def _traces(uri=None):
    """What arrived: the state of each trace and its spans."""
    mlflow.flush_trace_async_logging()
    client = MlflowClient(uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    found = client.search_traces(locations=[experiment.experiment_id])
    return {
        trace.data.spans[0].name: (
            trace.info.state.value,
            [span.name for span in trace.data.spans[1:]],
        )
        for trace in found
    }


def _senders():
    """The threads that send spans in the background."""
    return [t for t in threading.enumerate() if "BatchSpan" in t.name]


async def test_a_chat_being_answered_as_an_evaluation_starts_is_kept_whole():
    agent = ModelAgent(
        "a1",
        looks_up({"query": "a"}),
        says("done"),
        meanwhile=lambda: asyncio.to_thread(_an_evaluation_starts),
    )

    await traced_turn(agent, "exec-a")

    steps = ["llm_call", "crm_find_customer", "llm_call"]
    assert _traces() == {"chat_kickoff:exec-a": ("OK", steps)}


def test_so_is_a_step_that_was_under_way():
    with start_root_trace("crew_generation"), mlflow.start_span("plan"):
        _an_evaluation_starts()

    assert _traces() == {"crew_generation": ("OK", ["plan"])}


def test_so_is_a_trace_that_sees_several_start():
    with start_root_trace("crew_generation"):
        _an_evaluation_starts()
        with mlflow.start_span("plan"):
            _an_evaluation_starts()
            _an_evaluation_starts()

    assert _traces() == {"crew_generation": ("OK", ["plan"])}


def test_it_arrives_on_the_server_it_began_on(store, tmp_path):
    """Another teamspace's server may be in use by the time it ends."""
    others = f"sqlite:///{tmp_path / 'others.db'}"
    with start_root_trace("crew_generation"):
        mlflow.set_tracking_uri(others)
        mlflow.set_experiment(EXPERIMENT)

    assert _traces(others) == {}
    assert _traces(store) == {"crew_generation": ("OK", [])}


def test_what_is_no_longer_needed_is_closed():
    before = len(_senders())
    with start_root_trace("crew_generation"):
        for _ in range(3):
            _an_evaluation_starts()
    for _ in range(3):
        with start_root_trace("another"):
            pass
        _an_evaluation_starts()

    assert len(_senders()) <= before + 1
