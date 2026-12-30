"""A chat's MLflow trace shows the tools the chat called.

The trace held only its root (the question and the answer), so a turn that
looked something up in a connected system was indistinguishable from one that
made its answer up. Crews and flows already write a TOOL span per call; a chat
writes the same shape.

These run the real wrapped tool, the chat's own handlers and a real MLflow
store, and read the trace back the way a person looking at it would.
"""

import asyncio
from unittest.mock import patch

import mlflow
import pytest

from .traced_turn_support import (
    CALL_SECONDS,
    ToolAgent,
    mlflow_store,
    traced_turn,
    traces_by_root,
    tracing_ready,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch) as uri, tracing_ready():
        yield uri


def _seconds(span):
    return (span.end_time_ns - span.start_time_ns) / 1_000_000_000


async def test_each_tool_call_is_a_span_under_the_chats_root(store):
    await traced_turn(ToolAgent("a1", "first", "second"), "exec-a")

    spans = traces_by_root()["chat_kickoff:exec-a"]
    assert [(s.name, s.span_type) for s in spans] == [("crm_find_customer", "TOOL")] * 2
    assert [s.outputs for s in spans] == [
        {"result": "rows for first"},
        {"result": "rows for second"},
    ]
    assert spans[0].inputs["tool"] == "crm_find_customer"
    assert "first" in spans[0].inputs["args"]
    assert all(s.status.status_code == "OK" for s in spans)
    assert all(_seconds(s) >= CALL_SECONDS for s in spans)


async def test_a_credential_among_the_arguments_is_masked(store):
    await traced_turn(ToolAgent("a1", "first"), "exec-a")

    (span,) = traces_by_root()["chat_kickoff:exec-a"]
    assert "api_key" in span.inputs["args"]
    assert "s3cret-value" not in span.inputs["args"]


async def test_a_failed_call_is_an_error_span_with_its_reason(store):
    await traced_turn(ToolAgent("a1", "broken"), "exec-a")

    (span,) = traces_by_root()["chat_kickoff:exec-a"]
    assert span.status.status_code == "ERROR"
    assert "the CRM is unreachable" in span.outputs["result"]
    # A call that waited for a timeout must not look as if it took no time.
    assert _seconds(span) >= CALL_SECONDS


async def test_a_long_result_says_that_it_was_cut(store):
    await traced_turn(ToolAgent("a1", "long"), "exec-a")

    (span,) = traces_by_root()["chat_kickoff:exec-a"]
    assert len(span.outputs["result"]) < 50_000
    assert span.outputs["result"].endswith("[truncated]")


async def test_two_chats_at_once_each_trace_their_own_calls(store):
    """Both agents have the role every chat's agent has."""
    a_inside, b_inside = asyncio.Event(), asyncio.Event()

    async def _both_running(mine, other):
        mine.set()
        await asyncio.wait_for(other.wait(), timeout=10)

    await asyncio.gather(
        traced_turn(
            ToolAgent("a1", "a", meanwhile=lambda: _both_running(a_inside, b_inside)),
            "exec-a",
        ),
        traced_turn(
            ToolAgent("b1", "b", meanwhile=lambda: _both_running(b_inside, a_inside)),
            "exec-b",
        ),
    )

    traces = traces_by_root()
    assert [s.outputs for s in traces["chat_kickoff:exec-a"]] == [
        {"result": "rows for a"}
    ]
    assert [s.outputs for s in traces["chat_kickoff:exec-b"]] == [
        {"result": "rows for b"}
    ]


async def test_an_untraced_chat_records_no_span(store):
    """A call must not become a trace of its own when the turn has none."""
    with tracing_ready(False):
        result, rows = await traced_turn(ToolAgent("a1", "first"), "exec-a")

    assert result.raw == "answer"
    assert traces_by_root() == {}
    assert "crmfindcustomer_run" in [kind for kind, _ in rows]


async def test_a_broken_mlflow_costs_the_chat_nothing(store):
    with patch.object(mlflow, "start_span_no_context", side_effect=OSError("down")):
        result, rows = await traced_turn(ToolAgent("a1", "first"), "exec-a")

    assert result.raw == "answer"
    assert "crmfindcustomer_run" in [kind for kind, _ in rows]
