"""A crew's or flow's trace is found by its name, its question and its answer.

It stood in MLflow's list as "kasal:" and the id of the run.
"""

import asyncio
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.services.mlflow.mlflow_setup import execute_with_mlflow_trace_async
from src.services.mlflow.setup_result import MlflowSetupResult
from src.services.otel_tracing.mlflow_exporter import KasalMLflowSpanExporter

from ...chat.traced_turn_support import mlflow_store
from .support import make_span


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch):
        mlflow.tracing.enable()
        yield


def _setup(config, inputs=None, label="crew_kickoff"):
    """What the run's process knows of the run when it starts it."""
    setup = MlflowSetupResult(
        enabled=True, tracing_ready=True, otel_exporter_active=True
    )

    async def kickoff():
        return None

    asyncio.run(
        execute_with_mlflow_trace_async(
            kickoff, setup, config, inputs, trace_label=label, execution_id="job-1"
        )
    )
    return setup


def _run(setup, *, asked="{'topic': 'tides'}", answered="The moon.", also=()):
    exporter = KasalMLflowSpanExporter("job-1", setup)
    exporter.export(
        [
            make_span(
                event_type="crew_started", extra_attrs={"kasal.extra.inputs": asked}
            ),
            *also,
            make_span(
                event_type="crew_completed",
                output_content=answered,
                start_time=3000,
                end_time=4000,
            ),
        ]
    )
    client = MlflowClient()
    stored_in = client.get_experiment_by_name("chat-tools-test").experiment_id
    (trace,) = client.search_traces(locations=[stored_in])
    return trace


@pytest.mark.parametrize("label", ["crew_kickoff", "flow_kickoff"])
def test_it_has_the_name_of_the_run(label):
    trace = _run(_setup({"run_name": "Tides report"}, label=label))

    assert trace.data.spans[0].name == f"{label}:Tides report"
    assert trace.data.spans[0].attributes["job_id"] == "job-1"


def test_a_name_among_the_inputs_counts_too():
    trace = _run(_setup({}, {"run_name": "Tides report"}))

    assert trace.data.spans[0].name == "crew_kickoff:Tides report"


def test_a_run_without_a_name_has_its_id():
    assert _run(_setup({})).data.spans[0].name == "crew_kickoff:job-1"


def test_the_list_shows_what_was_asked_and_answered():
    info = _run(_setup({}), answered="The moon.\n\nAnd the sun.").info

    assert info.request_preview == "{'topic': 'tides'}"
    assert info.response_preview == "The moon. And the sun."


def test_the_run_keeps_the_session_of_its_chat():
    info = _run(_setup({"session_id": "chat-1"})).info

    assert info.trace_metadata["mlflow.trace.session"] == "chat-1"


@pytest.mark.parametrize(
    "inputs, asked",
    [
        # Every run has a name among its inputs, a run of a chat a session too.
        ({"topic": "tides", "run_name": "r", "session_id": "s"}, "{'topic': 'tides'}"),
        ({"run_name": "r"}, "Write about the moon"),
        ({"flow_id": "f", "run_name": "r", "job_id": "j"}, "Write about the moon"),
    ],
)
def test_what_kasal_adds_to_the_inputs_is_not_what_was_asked(inputs, asked):
    prompt = {"kasal.extra.task_prompt": "Write about the moon"}
    task = [
        make_span(event_type="task_started", task_name="t", extra_attrs=prompt),
        make_span(event_type="task_completed", task_name="t", end_time=2500),
    ]

    info = _run(_setup({}), asked=str(inputs), also=task).info

    assert info.request_preview == asked


@pytest.mark.parametrize(
    "inputs, asked",
    [
        ({"topic": "tides", "run_name": "r"}, "{'topic': 'tides'}"),
        ({"run_name": "r"}, "Write about the moon"),
    ],
)
def test_a_trace_that_mlflow_writes_itself_says_the_same(inputs, asked):
    """Where traces are stored in Unity Catalog, there is no exporter."""
    setup = MlflowSetupResult(enabled=True, tracing_ready=True)
    config = {"tasks": [{"description": "Write about the moon"}]}

    async def kickoff():
        return SimpleNamespace(raw="The moon.\n\nAnd the sun.")

    asyncio.run(
        execute_with_mlflow_trace_async(
            kickoff, setup, config, inputs, trace_label="crew_kickoff"
        )
    )

    (trace,) = mlflow.search_traces(return_type="list")
    assert trace.info.request_preview == asked
    assert trace.info.response_preview == "The moon. And the sun."
