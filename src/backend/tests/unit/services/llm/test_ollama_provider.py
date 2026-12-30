"""An Ollama model, up to the request that leaves Kasal.

Ollama serves the OpenAI protocol under ``/v1`` and knows a model by its exact
name, so both have to be right on the wire.
"""

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from openai import OpenAI

from src.core.llm.transport import LLM
from src.seeds.model_catalog_self_hosted import OLLAMA_MODELS
from src.services.llm import endpoints
from src.services.llm.manager import LLMManager
from tests.unit.services.llm.manager.support import (
    make_model_config,
    patch_session_and_config,
)


@pytest.fixture(autouse=True)
def outside_apps(monkeypatch):
    monkeypatch.setattr(endpoints, "on_databricks_apps", lambda: False)


async def _request(name, api_base=None):
    """What Kasal sends to answer one message with the Ollama model ``name``."""
    config = make_model_config(name, "ollama")
    if api_base:
        config["params"] = {"api_base": api_base}
    sent = []

    def respond(request):
        sent.append(request)
        message = {"role": "assistant", "content": "hello"}
        return httpx.Response(
            200,
            json={
                "id": "r",
                "object": "chat.completion",
                "created": 1,
                "model": name,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    p_session, p_service = patch_session_and_config(config)
    with (
        p_session,
        p_service,
        patch(
            "src.services.llm.manager.ApiKeysService.get_provider_api_key",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "openai.OpenAI",
            side_effect=lambda **options: OpenAI(**options, http_client=client),
        ),
    ):
        llm = await LLMManager.configure_kasal_llm(name, "group-1", None)
        assert isinstance(llm, LLM)
        assert llm.call([{"role": "user", "content": "hi"}]) == "hello"
    (request,) = sent
    return request


@pytest.mark.parametrize(
    "configured, called",
    [
        (None, "http://localhost:11434/v1/chat/completions"),
        (
            "https://ollama.example.com",
            "https://ollama.example.com/v1/chat/completions",
        ),
        (
            "https://ollama.example.com/v1/",
            "https://ollama.example.com/v1/chat/completions",
        ),
        (
            "https://example.com/ollama",
            "https://example.com/ollama/v1/chat/completions",
        ),
    ],
)
async def test_the_request_goes_to_ollamas_openai_address(configured, called):
    assert str((await _request("llama3.2:latest", configured)).url) == called


@pytest.mark.parametrize("name", [*OLLAMA_MODELS, "gpt-oss"])
async def test_the_model_is_named_as_ollama_knows_it(name):
    assert json.loads((await _request(name)).content)["model"] == name


async def test_no_key_of_another_provider_is_sent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-of-the-server")

    request = await _request("llama3.2:latest")

    assert "a-key-of-the-server" not in request.headers["authorization"]


async def test_inside_databricks_apps_an_address_is_needed(monkeypatch):
    monkeypatch.setattr(endpoints, "on_databricks_apps", lambda: True)

    with pytest.raises(ValueError, match="Configuration → Models"):
        await _request("llama3.2:latest")
