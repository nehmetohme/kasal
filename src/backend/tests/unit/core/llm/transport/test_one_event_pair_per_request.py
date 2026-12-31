"""Every request to the model is announced once and answered once.

A call with tools asks the model several times: decide, run the tools, decide
again. Only the call as a whole was announced, with the usage of its LAST
request, so a turn of eight requests looked like one, and its tokens were those
of the last one. A caller that owns the loop (``delegate_tool_calls``) already
got a pair per request.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core.events.types import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
    LLMCallType,
)
from src.core.llm.transport.completion import OpenAICompletion

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "look_up",
            "description": "Look something up",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def _usage(prompt, completion):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=None,
    )


def _asks_for(*queries, usage=None):
    calls = [
        SimpleNamespace(
            id=f"c-{query}",
            type="function",
            function=SimpleNamespace(
                name="look_up", arguments=f'{{"query": "{query}"}}'
            ),
        )
        for query in queries
    ]
    message = SimpleNamespace(content="", tool_calls=calls)
    choice = SimpleNamespace(finish_reason="tool_calls", message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


def _answers(text, usage=None):
    message = SimpleNamespace(content=text, tool_calls=None)
    choice = SimpleNamespace(finish_reason="stop", message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


def _llm(*responses, **settings):
    llm = OpenAICompletion(model="test-model", **settings)
    client = MagicMock()
    client.chat.completions.create.side_effect = list(responses)
    object.__setattr__(llm, "_client", client)
    return llm


@pytest.fixture
def seen():
    """The model events and tool runs of the test, in order."""
    seen = []
    kinds = (LLMCallStartedEvent, LLMCallCompletedEvent, LLMCallFailedEvent)
    with patch(
        "src.core.llm.transport.base.event_bus.emit",
        side_effect=lambda _llm, e: seen.append(e) if isinstance(e, kinds) else None,
    ):
        yield seen


def _tool(seen, result="rows"):
    def look_up(query=""):
        seen.append(f"tool {query}")
        if isinstance(result, Exception):
            raise result
        return result

    return {"look_up": look_up}


def _order(seen):
    return [e if isinstance(e, str) else e.type.replace("llm_call_", "") for e in seen]


def _completed(seen):
    return [e for e in seen if isinstance(e, LLMCallCompletedEvent)]


def test_a_call_without_tools_is_one_pair(seen):
    _llm(_answers("done", _usage(10, 2))).call("hi")

    assert _order(seen) == ["started", "completed"]


def test_each_request_of_a_call_with_tools_is_a_pair(seen):
    llm = _llm(_asks_for("a"), _asks_for("b"), _answers("done"))

    assert llm.call("hi", TOOLS, available_functions=_tool(seen)) == "done"

    pair = ["started", "completed"]
    assert _order(seen) == [*pair, "tool a", *pair, "tool b", *pair]


def test_each_has_its_own_tokens(seen):
    llm = _llm(_asks_for("a", usage=_usage(100, 5)), _answers("x", _usage(300, 20)))

    llm.call("hi", TOOLS, available_functions=_tool(seen))

    assert [e.usage["total_tokens"] for e in _completed(seen)] == [105, 320]
    assert llm.get_usage_metrics()["total_tokens"] == 425


def test_a_request_that_ended_in_tool_calls_says_which(seen):
    llm = _llm(_asks_for("a", "b"), _answers("done"))

    llm.call("hi", TOOLS, available_functions=_tool(seen))

    decided, answered = _completed(seen)
    assert decided.response == "[tool_calls] look_up, look_up"
    assert decided.call_type == LLMCallType.TOOL_CALL
    assert decided.finish_reason == "tool_calls"
    assert (answered.response, answered.finish_reason) == ("done", "stop")


def test_each_request_shows_the_conversation_it_sent(seen):
    sent = []
    llm = _llm(_asks_for("a"), _answers("done"))
    with patch(
        "src.core.llm.transport.base.event_bus.emit",
        side_effect=lambda _llm, e: (
            sent.append([m["role"] for m in e.messages])
            if isinstance(e, LLMCallStartedEvent)
            else None
        ),
    ):
        llm.call("hi", TOOLS, available_functions=_tool([]))

    assert sent == [["user"], ["user", "assistant", "tool"]]


def test_each_says_when_it_began(seen):
    """The end carries the start, so nobody has to pair the two."""
    slow = _tool(seen)["look_up"]

    def look_up(query=""):
        time.sleep(0.05)
        return slow(query)

    llm = _llm(_asks_for("a"), _answers("done"))
    llm.call("hi", TOOLS, available_functions={"look_up": look_up})

    first, second = _completed(seen)
    # The tool's time belongs to neither of the two requests.
    assert (second.started_at - first.started_at).total_seconds() >= 0.05
    assert first.started_at.tzinfo is not None


def test_the_reasoning_of_a_request_is_its_own(seen):
    first, second = _asks_for("a"), _answers("done")
    first.choices[0].message.reasoning_content = "look it up"
    second.choices[0].message.reasoning_content = "now answer"

    _llm(first, second).call("hi", TOOLS, available_functions=_tool(seen))

    assert [e.reasoning for e in _completed(seen)] == ["look it up", "now answer"]


def test_a_request_that_fails_ends_with_the_error(seen):
    llm = _llm(_asks_for("a"), ConnectionError("the endpoint is gone"))

    with pytest.raises(ConnectionError):
        llm.call("hi", TOOLS, available_functions=_tool(seen))

    assert _order(seen) == ["started", "completed", "tool a", "started", "failed"]
    failed = seen[-1]
    assert failed.started_at is not None
    assert [m["role"] for m in failed.messages] == ["user", "assistant", "tool"]


def test_a_tool_that_is_the_answer_adds_no_request(seen):
    tools = _tool(seen, "the finished report")
    tools["look_up"].result_as_answer = True
    llm = _llm(_asks_for("a"))

    answer = llm.call("hi", TOOLS, available_functions=tools)

    assert answer == "the finished report"
    assert _order(seen) == ["started", "completed", "tool a"]


def test_a_spent_budget_adds_one_request_for_the_answer(seen):
    agent = SimpleNamespace(role="Assistant")
    llm = _llm(_asks_for("a"), _answers("what I have", _usage(50, 5)))
    held_to = []

    def one_round(_llm, whose):
        held_to.append(whose)
        return 1, None

    with patch.object(OpenAICompletion, "_execution_budget", one_round):
        answer = llm.call(
            "hi", TOOLS, available_functions=_tool(seen), from_agent=agent
        )

    assert answer == "what I have"
    assert _order(seen) == ["started", "completed", "tool a", "started", "completed"]
    assert all(e.from_agent is agent for e in seen if not isinstance(e, str))
    # It is the agent's request, but the agent's spent budget does not apply.
    assert held_to == [agent, None]


def test_a_caller_with_its_own_loop_sees_no_difference(seen):
    llm = _llm(_asks_for("a"), delegate_tool_calls=True)

    llm.call("hi", TOOLS)

    assert _order(seen) == ["started", "completed"]
    assert _completed(seen)[0].started_at is not None
