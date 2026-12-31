"""A single request to a model shows its model and tokens in the trace it is part of.

Sorting a message and writing a crew, an agent or a task are such requests. Their
trace said what was sent and answered, but no tokens, so MLflow counted none.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlflow
import pytest

from src.core.llm.transport.completion import OpenAICompletion
from src.services.llm.manager import LLMManager

from ...chat.traced_turn_support import mlflow_store, says

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch):
        mlflow.tracing.enable()
        yield


async def _complete(*replies, **options):
    """One completion inside a trace, by the real transport; its span."""
    llm = OpenAICompletion(model="test-model")
    endpoint = MagicMock()
    endpoint.chat.completions.create.side_effect = replies
    object.__setattr__(llm, "_client", endpoint)
    configured = AsyncMock(return_value=llm)
    with (
        patch.object(LLMManager, "configure_kasal_llm", configured),
        patch.object(LLMManager, "_get_group_id_from_context", return_value="g1"),
        mlflow.start_span("dispatcher"),
    ):
        await LLMManager.completion(messages=MESSAGES, model="test-model", **options)
    (trace,) = mlflow.search_traces(return_type="list")
    return trace, trace.data.spans[1]


async def test_it_shows_its_model_and_its_tokens():
    trace, span = await _complete(says("hello", tokens=(100, 5)))

    assert span.attributes["mlflow.llm.model"] == "test-model"
    assert trace.info.token_usage["total_tokens"] == 105


async def test_so_does_the_second_try_without_a_system_message():
    refused = ValueError("400")
    refused.response = SimpleNamespace(status_code=400)

    with patch("src.services.llm.manager.is_http_400", return_value=True):
        trace, _ = await _complete(
            refused, says("hello", tokens=(70, 5)), fallback_drop_system_on_400=True
        )

    assert trace.info.token_usage["total_tokens"] == 75


async def test_no_tokens_are_claimed_when_the_endpoint_reports_none():
    reply = says("hello")
    reply.usage = None

    trace, _ = await _complete(reply)

    assert not trace.info.token_usage
