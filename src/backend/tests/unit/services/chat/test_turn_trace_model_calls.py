"""A chat's MLflow trace shows each request to the model.

It held the question, the answer and the tools in between, but not what decided
for the tools: no model, no tokens, no time it took. The same span a crew writes.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import mlflow
import pytest

from src.core.llm.transport.completion import OpenAICompletion
from src.services.chat.turn_trace_models import trace_model_call

from .traced_turn_support import (
    CALL_SECONDS,
    ModelAgent,
    looks_up,
    mlflow_store,
    says,
    traced_turn,
    traces_by_root,
    tracing_ready,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch) as uri, tracing_ready():
        mlflow.tracing.enable()
        yield uri


def _spans(execution_id="exec-a"):
    return traces_by_root()[f"chat_kickoff:{execution_id}"]


def _said(span):
    return span.outputs["choices"][0]["message"]["content"]


def _tokens(span):
    return span.attributes["mlflow.chat.tokenUsage"]["total_tokens"]


async def test_a_chat_without_tools_shows_its_one_request(store):
    await traced_turn(ModelAgent("a1", says("hello", tokens=(100, 5))), "exec-a")

    (span,) = _spans()
    assert (span.name, span.span_type) == ("llm_call", "CHAT_MODEL")
    assert span.inputs["messages"] == [
        {"role": "system", "content": "You are an assistant"},
        {"role": "user", "content": "prompt"},
    ]
    assert _said(span) == "hello"
    assert span.attributes["mlflow.llm.model"] == "test-model"
    assert _tokens(span) == 105
    assert (span.end_time_ns - span.start_time_ns) / 1e9 >= CALL_SECONDS


async def test_requests_and_tools_stand_in_the_order_they_ran(store):
    agent = ModelAgent(
        "a1",
        looks_up({"query": "first"}, tokens=(100, 5)),
        looks_up({"query": "second"}, tokens=(200, 5)),
        says("done", tokens=(300, 20)),
    )

    await traced_turn(agent, "exec-a")

    spans = _spans()
    assert [s.span_type for s in spans] == [
        "CHAT_MODEL",
        "TOOL",
        "CHAT_MODEL",
        "TOOL",
        "CHAT_MODEL",
    ]
    requests = [s for s in spans if s.span_type == "CHAT_MODEL"]
    assert [_tokens(s) for s in requests] == [105, 205, 320]
    assert _said(requests[0]) == "[tool_calls] crm_find_customer"
    # The tool's time is not the model's.
    for one, following in zip(spans, spans[1:]):
        assert one.end_time_ns <= following.start_time_ns


async def test_the_trace_adds_up_the_tokens(store):
    agent = ModelAgent(
        "a1",
        looks_up({"query": "first"}, tokens=(100, 5)),
        says("done", tokens=(300, 20)),
    )

    await traced_turn(agent, "exec-a")

    (trace,) = mlflow.search_traces(return_type="list")
    assert trace.info.token_usage["total_tokens"] == 425


async def test_a_later_request_shows_what_the_tool_gave_back(store):
    agent = ModelAgent("a1", looks_up({"query": "first"}), says("done"))

    await traced_turn(agent, "exec-a")

    asked = _spans()[-1].inputs["messages"]
    assert [m["role"] for m in asked] == ["system", "user", "assistant", "tool"]
    (call,) = asked[2]["tool_calls"]
    assert call["function"]["name"] == "crm_find_customer"
    assert "first" in call["function"]["arguments"]
    assert "rows for first" in asked[3]["content"]


async def test_a_credential_in_a_tool_call_is_masked(store):
    secret = {"query": "first", "api_key": "s3cret-value"}

    await traced_turn(ModelAgent("a1", looks_up(secret), says("done")), "exec-a")

    for span in _spans():
        assert "s3cret-value" not in str(span.inputs)


async def test_a_failed_request_is_an_error_with_its_reason(store):
    agent = ModelAgent(
        "a1", looks_up({"query": "first"}), ConnectionError("the endpoint is gone")
    )

    with pytest.raises(ConnectionError):
        await traced_turn(agent, "exec-a")

    *_, failed = _spans()
    assert failed.span_type == "CHAT_MODEL"
    assert failed.status.status_code == "ERROR"
    assert "the endpoint is gone" in failed.outputs["error"]
    assert failed.inputs["messages"][-1]["role"] == "tool"
    assert (failed.end_time_ns - failed.start_time_ns) / 1e9 >= CALL_SECONDS


async def test_a_long_message_says_that_it_was_cut(store):
    agent = ModelAgent("a1", looks_up({"query": "long"}), says("done"))

    # Room for all of it: what the model was sent is not cut, only the trace is.
    with patch.object(
        OpenAICompletion, "get_context_window_size", lambda _llm: 1_000_000
    ):
        await traced_turn(agent, "exec-a")

    result = _spans()[-1].inputs["messages"][-1]["content"]
    assert len(result) < 50_000
    assert result.endswith("[truncated]")


async def test_two_chats_at_once_each_show_their_own_requests(store):
    """Both agents have the role and the model every chat's agent has."""
    both = asyncio.Barrier(2)
    a = ModelAgent(
        "a1", looks_up({"query": "a"}), says("answer a"), meanwhile=both.wait
    )
    b = ModelAgent(
        "a2", looks_up({"query": "b"}), says("answer b"), meanwhile=both.wait
    )

    await asyncio.gather(traced_turn(a, "exec-a"), traced_turn(b, "exec-b"))

    for name in ("a", "b"):
        spans = _spans(f"exec-{name}")
        assert [s.span_type for s in spans] == ["CHAT_MODEL", "TOOL", "CHAT_MODEL"]
        assert _said(spans[-1]) == f"answer {name}"


async def test_a_request_of_a_run_that_is_not_traced_leaves_nothing(store):
    await traced_turn(ModelAgent("a1", says("hello")), "exec-a")

    trace_model_call("exec-b", SimpleNamespace(response="hi", model="m"), str)

    assert list(traces_by_root()) == ["chat_kickoff:exec-a"]
