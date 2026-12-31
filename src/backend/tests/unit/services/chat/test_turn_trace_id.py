"""A chat's run knows its MLflow trace, as a crew's does.

Without it the run had no link to its trace, and an evaluation could not find the
trace to put its scores on.
"""

import asyncio
from unittest.mock import patch

import mlflow
import pytest

from .traced_turn_support import (
    ModelAgent,
    mlflow_store,
    says,
    traced_turn,
    traces_by_root,
    tracing_ready,
)

SAVE = "src.services.execution.status.ExecutionStatusService.update_mlflow_trace_id"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch), tracing_ready():
        mlflow.tracing.enable()
        yield


@pytest.fixture
def saved():
    ids = {}

    async def save(job_id, trace_id, **_kwargs):
        ids[job_id] = trace_id
        return True

    with patch(SAVE, save):
        yield ids


def _trace_ids():
    traces = mlflow.search_traces(return_type="list")
    return {trace.data.spans[0].name: trace.info.trace_id for trace in traces}


async def test_the_run_gets_the_id_of_its_trace(saved):
    await traced_turn(ModelAgent("a1", says("hello")), "exec-a")

    assert saved == {"exec-a": _trace_ids()["chat_kickoff:exec-a"]}


async def test_two_chats_at_once_each_get_their_own(saved):
    both = asyncio.Barrier(2)
    a = ModelAgent("a1", says("a"), meanwhile=both.wait)
    b = ModelAgent("a2", says("b"), meanwhile=both.wait)

    await asyncio.gather(traced_turn(a, "exec-a"), traced_turn(b, "exec-b"))

    ids = _trace_ids()
    assert saved == {
        "exec-a": ids["chat_kickoff:exec-a"],
        "exec-b": ids["chat_kickoff:exec-b"],
    }


async def test_a_chat_that_failed_has_one_too(saved):
    with pytest.raises(ConnectionError):
        await traced_turn(ModelAgent("a1", ConnectionError("gone")), "exec-a")

    assert saved == {"exec-a": _trace_ids()["chat_kickoff:exec-a"]}


async def test_an_id_that_cannot_be_saved_does_not_cost_the_answer(store):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("the database is away")

    with patch(SAVE, broken):
        result, _ = await traced_turn(ModelAgent("a1", says("hello")), "exec-a")

    assert result.raw == "hello"
    assert list(traces_by_root()) == ["chat_kickoff:exec-a"]


async def test_an_untraced_chat_saves_none(saved):
    with tracing_ready(False):
        await traced_turn(ModelAgent("a1", says("hello")), "exec-a")

    assert saved == {}
