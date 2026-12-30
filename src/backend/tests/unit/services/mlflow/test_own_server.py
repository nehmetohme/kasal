"""A chat traces to the MLflow server its teamspace set in Configuration → MLflow.

Crews and flows did. A chat did not: its setup knew only Databricks, so on a
server of one's own the turn was never traced, and all MLflow showed of it was
the question and answer an evaluation had copied there.

MLflow keeps ONE server for the whole process, and chats run side by side with
evaluations and other teamspaces' chats. So these also pin who may use it when.
"""

import asyncio
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import mlflow
import pytest
from mlflow.tracing.export.mlflow_v3 import MlflowV3SpanExporter

from src.services.mlflow import mlflow_parent_setup
from src.services.mlflow.tracing import start_root_trace
from src.services.mlflow.tracking_server import in_use_elsewhere, tracking_server

from ..chat.test_turn_trace_destination import _fake_session
from ..chat.traced_turn_support import (
    ToolAgent,
    mlflow_store,
    traced_turn,
    traces_by_root,
    workspace,
)

CALL_A = [{"result": "rows for a"}]
CALL_B = [{"result": "rows for b"}]


class _Settings:
    """Configuration → MLflow of each teamspace, and whether servers answer."""

    def __init__(self, own):
        self.own = own
        self.without_mlflow: set = set()
        self.answers = True
        self.reads: list = []

    async def target(self, group_id):
        self.reads.append(group_id)
        return self.own, f"traces-{group_id}"

    def service(self, _session, group_id=None):
        enabled = group_id not in self.without_mlflow
        return SimpleNamespace(is_enabled=AsyncMock(return_value=enabled))


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """The process is on one server ("elsewhere"), the teamspaces on another."""
    for name in ("DATABRICKS_HOST", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    s = _Settings(f"sqlite:///{tmp_path / 'own.db'}")
    mlflow_parent_setup.invalidate_parent_mlflow_cache()
    with (
        mlflow_store(tmp_path, monkeypatch) as elsewhere,
        patch("src.services.mlflow.service.MLflowService", s.service),
        patch("src.db.session.routed_scoped_session", _fake_session),
        patch("src.services.mlflow.mlflow_setup._configured_local_target", s.target),
        patch("src.services.mlflow.local.is_reachable", lambda *_a, **_k: s.answers),
    ):
        # As in production: MLflow sends a trace in the background, after its end.
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
        s.elsewhere = elsewhere
        mlflow.tracing.enable()
        yield s
        mlflow.tracing.enable()
    mlflow_parent_setup.invalidate_parent_mlflow_cache()


async def _sent():
    """Until everything recorded so far is sent, and MLflow is free again."""
    for _ in range(200):
        if not in_use_elsewhere("no such server"):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("a finished chat still keeps MLflow on its server")


async def _outputs(settings, group, execution_id):
    await _sent()
    traces = traces_by_root(settings.own, f"traces-{group}")
    assert list(traces) == [f"chat_kickoff:{execution_id}"]
    return [span.outputs for span in traces[f"chat_kickoff:{execution_id}"]]


async def test_a_chat_is_traced_on_the_teamspaces_own_server(settings):
    result, _ = await traced_turn(ToolAgent("a1", "a"), "exec-a")

    assert result.raw == "answer"
    assert await _outputs(settings, "g1", "exec-a") == CALL_A
    # Nothing of it went anywhere else.
    assert traces_by_root(settings.elsewhere) == {}


@pytest.fixture
def slow_sending():
    """Where MLflow was each time it sent a trace; sending takes a while."""
    sent_to: list = []
    send = MlflowV3SpanExporter._log_trace

    def _slow(self, *args, **kwargs):
        time.sleep(0.4)
        sent_to.append(mlflow.get_tracking_uri())
        return send(self, *args, **kwargs)

    with patch.object(MlflowV3SpanExporter, "_log_trace", _slow):
        yield sent_to


async def test_a_trace_is_sent_to_the_server_it_was_recorded_for(
    settings, slow_sending, tmp_path
):
    """MLflow sends after the chat, to the server it is on by THEN, and every
    switch sends what is left to the server it was switched to."""
    await traced_turn(ToolAgent("a1", "a"), "exec-a")
    assert slow_sending == [], "the chat waited for its trace to be sent"

    # The next message is from a teamspace with another server. Its chat may go
    # untraced, but it does not take MLflow away before ours is sent.
    first, settings.own = settings.own, f"sqlite:///{tmp_path / 'other.db'}"
    await traced_turn(ToolAgent("b1", "b"), "exec-b", group="g2")
    settings.own = first

    assert await _outputs(settings, "g1", "exec-a") == CALL_A
    assert slow_sending[0] == first


async def test_mlflow_is_not_switched_back_and_forth(settings):
    """A switch sends and closes everything first, in the time of the caller."""
    switched_to: list = []
    switch = mlflow.set_tracking_uri

    def _switch(uri):
        on_the_loop = threading.current_thread() is threading.main_thread()
        switched_to.append((uri, "on the event loop" if on_the_loop else "aside"))
        switch(uri)

    with patch.object(mlflow, "set_tracking_uri", _switch):
        for name in ("exec-a", "exec-b", "exec-c"):
            await traced_turn(ToolAgent(name, "a"), name)
            await _sent()

    assert switched_to == [(settings.own, "aside")]
    assert len(traces_by_root(settings.own, "traces-g1")) == 3


async def test_a_new_process_does_not_start_on_that_server(settings):
    """A crew's process inherits the environment, and sets up MLflow by itself."""
    await traced_turn(ToolAgent("a1", "a"), "exec-a")
    await _sent()

    assert os.environ["MLFLOW_TRACKING_URI"] == "databricks"


async def test_a_chat_begun_inside_another_trace_still_gets_its_own(settings):
    """A chat is started by the message's dispatch, inside the dispatch's trace,
    and goes on after that one has ended. MLflow drops what is added then."""
    await mlflow_parent_setup.configure_parent_mlflow_tracing(None, workspace("g1"))
    dispatched = asyncio.Event()
    agent = ToolAgent("a1", "a", meanwhile=dispatched.wait)
    with start_root_trace("dispatcher", {"message": "hi"}):
        within = asyncio.create_task(traced_turn(agent, "exec-a"))
        await asyncio.sleep(0.1)  # its kickoff begins while the dispatch lasts
        after = asyncio.create_task(_after(dispatched, "exec-b"))
    dispatched.set()
    await asyncio.gather(within, after)

    await _sent()
    traces = traces_by_root(settings.own, "traces-g1")
    assert {name: [s.outputs for s in spans] for name, spans in traces.items()} == {
        "dispatcher": [],
        "chat_kickoff:exec-a": CALL_A,
        "chat_kickoff:exec-b": CALL_B,
    }


async def _after(event, execution_id):
    await event.wait()
    return await traced_turn(ToolAgent("b1", "b"), execution_id)


async def test_two_teamspaces_at_once_each_trace_to_their_own_experiment(settings):
    a_inside, b_inside = asyncio.Event(), asyncio.Event()

    async def _both_running(mine, other):
        mine.set()
        await asyncio.wait_for(other.wait(), timeout=20)

    a = ToolAgent("a1", "a", meanwhile=lambda: _both_running(a_inside, b_inside))
    b = ToolAgent("b1", "b", meanwhile=lambda: _both_running(b_inside, a_inside))
    await asyncio.gather(
        traced_turn(a, "exec-a", group="g1"),
        traced_turn(b, "exec-b", group="g2"),
    )

    assert await _outputs(settings, "g1", "exec-a") == CALL_A
    assert await _outputs(settings, "g2", "exec-b") == CALL_B


async def test_a_teamspace_without_mlflow_does_not_cut_a_running_trace(settings):
    """Its message switches tracing off for the process, mid-way through ours."""
    settings.without_mlflow.add("g2")

    async def _other_message():
        ready = await mlflow_parent_setup.configure_parent_mlflow_tracing(
            None, workspace("g2")
        )
        assert ready is False

    agent = ToolAgent("a1", "a", meanwhile=_other_message)
    await traced_turn(agent, "exec-a")

    assert await _outputs(settings, "g1", "exec-a") == CALL_A


async def test_a_server_that_does_not_answer_leaves_the_chat_untraced(settings):
    settings.answers = False

    result, _ = await traced_turn(ToolAgent("a1", "a"), "exec-a")

    assert result.raw == "answer"
    assert traces_by_root(settings.own, "traces-g1") == {}
    assert traces_by_root(settings.elsewhere) == {}


async def test_a_job_on_another_server_leaves_the_chat_untraced(settings):
    """The chat neither waits for it nor moves it to the chat's server."""
    with tracking_server(settings.elsewhere):
        result, _ = await traced_turn(ToolAgent("a1", "a"), "exec-a")
        assert mlflow.get_tracking_uri() == settings.elsewhere

    assert result.raw == "answer"
    assert traces_by_root(settings.own, "traces-g1") == {}
    assert traces_by_root(settings.elsewhere) == {}


async def test_the_settings_are_read_once_for_messages_in_a_row(settings):
    await traced_turn(ToolAgent("a1", "a"), "exec-a")
    await traced_turn(ToolAgent("a2", "a"), "exec-b")

    assert settings.reads == ["g1"]
    await _sent()
    assert len(traces_by_root(settings.own, "traces-g1")) == 2


async def test_changed_settings_apply_to_the_next_message(settings, tmp_path):
    await traced_turn(ToolAgent("a1", "a"), "exec-a")
    await _sent()

    settings.own = f"sqlite:///{tmp_path / 'other.db'}"
    mlflow_parent_setup.invalidate_parent_mlflow_cache()  # what saving them does
    await traced_turn(ToolAgent("a2", "b"), "exec-b")

    assert await _outputs(settings, "g1", "exec-b") == CALL_B
