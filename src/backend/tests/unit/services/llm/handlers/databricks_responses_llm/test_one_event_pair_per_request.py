"""This handler runs its own tool loop, and announces its requests as the base does:
one started and one completed event for each (see the transport's test of the same
name). On the real transport, because the announcing lives there."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.core.events.types import (
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
)
from src.services.llm.handlers.databricks_responses_llm import DatabricksResponsesLLM


def _response(*items, text="", tokens=10):
    usage = SimpleNamespace(
        input_tokens=tokens,
        output_tokens=1,
        total_tokens=tokens + 1,
        input_tokens_details=None,
        output_tokens_details=None,
    )
    return SimpleNamespace(
        id="r", output=list(items), output_text=text, usage=usage, model="test-model"
    )


def _asks_for(query, tokens=10):
    call = SimpleNamespace(
        type="function_call",
        id=f"i-{query}",
        call_id=f"c-{query}",
        name="look_up",
        arguments=f'{{"query": "{query}"}}',
        status="completed",
    )
    return _response(call, tokens=tokens)


@pytest.fixture
def seen():
    seen = []
    kinds = (LLMCallStartedEvent, LLMCallCompletedEvent, LLMCallFailedEvent)
    with patch(
        "src.core.llm.transport.base.event_bus.emit",
        side_effect=lambda _llm, e: seen.append(e) if isinstance(e, kinds) else None,
    ):
        yield seen


def _call(seen, *responses, result_as_answer=False, rounds=10):
    llm = DatabricksResponsesLLM(model="test-model", api_key="k", api="responses")

    def look_up(query=""):
        seen.append(f"tool {query}")
        return f"rows for {query}"

    look_up.result_as_answer = result_as_answer
    with (
        patch.object(
            DatabricksResponsesLLM, "_responses_create", side_effect=list(responses)
        ),
        patch.object(
            DatabricksResponsesLLM, "_execution_budget", lambda *_: (rounds, None)
        ),
    ):
        return llm.call(
            "hi",
            [{"type": "function", "function": {"name": "look_up", "parameters": {}}}],
            available_functions={"look_up": look_up},
        )


def _order(seen):
    return [e if isinstance(e, str) else e.type.replace("llm_call_", "") for e in seen]


def test_each_request_is_a_pair_with_its_own_tokens(seen):
    answer = _call(seen, _asks_for("a", 100), _response(text="done", tokens=300))

    assert answer == "done"
    assert _order(seen) == ["started", "completed", "tool a", "started", "completed"]
    decided, answered = [e for e in seen if isinstance(e, LLMCallCompletedEvent)]
    assert decided.response == "[tool_calls] look_up"
    assert (decided.usage["total_tokens"], answered.usage["total_tokens"]) == (101, 301)
    assert decided.started_at < answered.started_at


def test_a_tool_that_is_the_answer_adds_no_request(seen):
    assert _call(seen, _asks_for("a"), result_as_answer=True) == "rows for a"
    assert _order(seen) == ["started", "completed", "tool a"]


def test_a_spent_budget_adds_one_request_for_the_answer(seen):
    answer = _call(seen, _asks_for("a"), _response(text="what I have"), rounds=1)

    assert answer == "what I have"
    assert _order(seen) == ["started", "completed", "tool a", "started", "completed"]


def test_a_request_that_fails_ends_with_the_error(seen):
    with pytest.raises(ConnectionError):
        _call(seen, _asks_for("a"), ConnectionError("the endpoint is gone"))

    assert _order(seen) == ["started", "completed", "tool a", "started", "failed"]
    assert seen[-1].started_at is not None
    assert seen[-1].messages
