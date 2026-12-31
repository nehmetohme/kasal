"""MLflow's list of traces shows what was asked and what was answered.

Every chat stood there under the same words, the instruction Kasal puts before a
question, and the first lines of the prompt it was wrapped in.
"""

import mlflow
import pytest

from .traced_turn_support import (
    ModelAgent,
    chat_config,
    mlflow_store,
    says,
    traced_turn,
    tracing_ready,
)

QUESTION = "Which customers renewed last month?"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch), tracing_ready():
        mlflow.tracing.enable()
        yield


async def _listed(question, answer="Three of them."):
    agent = ModelAgent("a1", says(answer))
    await traced_turn(agent, "exec-a", config=chat_config(question))
    return _only_trace()


def _only_trace():
    (trace,) = mlflow.search_traces(return_type="list")
    return trace


def _name(trace):
    return trace.data.spans[0].name


async def test_the_question_and_the_answer_stand_in_the_list(store):
    trace = await _listed(QUESTION)

    assert trace.info.request_preview == QUESTION
    assert trace.info.response_preview == "Three of them."
    assert _name(trace) == f"chat_kickoff:{QUESTION}"


async def test_a_question_of_several_lines_is_one_line_there(store):
    trace = await _listed("Compare these:\n\n- the old plan\n- the new plan")

    asked = "Compare these: - the old plan - the new plan"
    assert trace.info.request_preview == asked


async def test_a_long_question_says_that_it_was_cut(store):
    trace = await _listed("word " * 2_000)

    assert len(trace.info.request_preview) <= 1_000
    assert trace.info.request_preview.endswith("…")
    assert len(_name(trace)) <= 100
    assert _name(trace).endswith("…")


async def test_the_trace_itself_keeps_the_question_and_the_whole_prompt(store):
    trace = await _listed(QUESTION)

    inputs = trace.data.spans[0].inputs
    assert inputs["question"] == QUESTION
    assert inputs["prompt"] == "prompt"


async def test_the_name_every_chat_starts_with_is_not_shown(store):
    """A run is named after its task until a better name is made, and the task of
    every chat is the same."""
    trace = await _listed(QUESTION)

    root = trace.data.spans[0]
    assert "Respond" not in root.name
    assert root.attributes["execution.name"] == QUESTION


async def test_a_chat_that_failed_still_shows_what_was_asked(store):
    agent = ModelAgent("a1", ConnectionError("the endpoint is gone"))

    with pytest.raises(ConnectionError):
        await traced_turn(agent, "exec-a", config=chat_config(QUESTION))

    trace = _only_trace()
    assert trace.info.request_preview == QUESTION
    assert trace.info.state == "ERROR"


async def test_the_messages_of_a_chat_are_one_session(store):
    config = chat_config(QUESTION, session_id="chat-1")

    await traced_turn(ModelAgent("a1", says("yes")), "exec-a", config=config)

    metadata = _only_trace().info.trace_metadata
    assert metadata["mlflow.trace.session"] == "chat-1"
