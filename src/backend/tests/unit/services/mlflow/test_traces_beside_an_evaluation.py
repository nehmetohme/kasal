"""An evaluation leaves the traces of everybody else alone.

MLflow notes on a new trace the run that was started last in the PROCESS. When an
evaluation ends, it deletes the traces of its run it did not judge. The server
process holds evaluations, chats and generations side by side, so a chat that
began while an answer was being judged was deleted with them.
"""

import asyncio
import threading

import mlflow
import pytest
from mlflow.genai.scorers import scorer
from mlflow.tracking import MlflowClient

from src.services.mlflow.evaluation_run import (
    continued_evaluation_run,
    new_evaluation_run,
    stored_rows,
)
from src.services.mlflow.tracing import start_root_trace

from ..chat.traced_turn_support import (
    ToolAgent,
    mlflow_store,
    traced_turn,
    tracing_ready,
)

EXPERIMENT = "chat-tools-test"
SOURCE_RUN = "mlflow.sourceRun"


@pytest.fixture
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch), tracing_ready():
        mlflow.tracing.enable()
        yield


def _traces():
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    found = client.search_traces(locations=[experiment.experiment_id])
    return {trace.data.spans[0].name: trace for trace in found}


async def _while_an_answer_is_judged(work):
    """Run ``work`` while another run's evaluation waits for its judge."""
    judging, done = threading.Event(), threading.Event()

    @scorer
    def patient_judge(outputs):
        judging.set()
        assert done.wait(20)
        return True

    def evaluate():
        with new_evaluation_run("other-job", EXPERIMENT, None) as run:
            run_id = run.info.run_id
        with continued_evaluation_run(run_id, None):
            row = {"inputs": {"query": "q"}, "outputs": {"response": "a"}}
            rows = stored_rows([row], run_id)
            mlflow.genai.evaluate(data=rows, scorers=[patient_judge])
        return run_id

    evaluation = asyncio.create_task(asyncio.to_thread(evaluate))
    assert await asyncio.to_thread(judging.wait, 20)
    try:
        await work()
    finally:
        done.set()
    return await evaluation


async def test_a_chat_during_an_evaluation_stays_in_mlflow(store):
    async def chat():
        await traced_turn(ToolAgent("a1", "a"), "exec-a")

    await _while_an_answer_is_judged(chat)

    assert set(_traces()) == {"evaluated answer", "chat_kickoff:exec-a"}


@pytest.mark.parametrize("name", ["dispatcher", "crew_generation", "crew_plan"])
async def test_so_does_everything_else_the_server_traces(store, name):
    async def work():
        with start_root_trace(name, {"prompt": "p"}):
            pass

    await _while_an_answer_is_judged(work)

    assert set(_traces()) == {"evaluated answer", name}


async def test_the_evaluation_shows_only_what_it_judged(store):
    async def chat():
        await traced_turn(ToolAgent("a1", "a"), "exec-a")

    run_id = await _while_an_answer_is_judged(chat)

    traces = _traces()
    assert traces["evaluated answer"].info.trace_metadata[SOURCE_RUN] == run_id
    assert SOURCE_RUN not in traces["chat_kickoff:exec-a"].info.trace_metadata


def test_a_trace_made_in_a_run_of_its_own_stays_with_that_run(store):
    """An optimization traces its candidates in the run it opened itself."""
    with mlflow.start_run() as run, start_root_trace("candidate", {"prompt": "p"}):
        pass

    metadata = _traces()["candidate"].info.trace_metadata
    assert metadata[SOURCE_RUN] == run.info.run_id
