"""A chat message is one entry in MLflow, and its conversation is on all of them.

Every message had a second entry, "dispatcher", that said a chat had been
chosen. Nothing chooses that: a chat message is answered, and no model is asked.
In the Agent Builder a model does decide what to build, and there it stays.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import mlflow
import pytest

from src.schemas.dispatcher import DispatcherRequest
from src.services.chat.dispatcher import DispatcherService
from src.services.generation.crew.dispatch import dispatch_progressive
from src.services.generation.crews import CrewGenerationService
from src.services.mlflow.tracing import start_root_trace

from ..traced_turn_support import mlflow_store
from .support import INTENT_GENERATE_CREW, build, make_group_context

SESSION = "mlflow.trace.session"
WHO = make_group_context()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    with mlflow_store(tmp_path, monkeypatch):
        mlflow.tracing.enable()
        yield


def _entries():
    traces = mlflow.search_traces(return_type="list")
    return {trace.data.spans[0].name: trace for trace in traces}


# --- the dispatcher's own entry ---


@pytest.fixture
def dispatcher():
    svc = build(DispatcherService)
    svc._maybe_enable_mlflow_tracing = AsyncMock(return_value=True)
    svc._resolve_request_tools = AsyncMock(return_value=[])
    svc._run_intent = AsyncMock(return_value={"type": "streaming"})
    svc._route_to_capability = AsyncMock(return_value={"type": "execute_crew"})
    return svc


def _message(**fields):
    fields = {"message": "Who renewed?", "session_id": "chat-1", **fields}
    return DispatcherRequest(model="m", **fields)


@pytest.mark.parametrize("message", ["Who renewed?", "/list crews"])
async def test_a_chat_message_has_no_entry_for_its_dispatch(dispatcher, message):
    result = await dispatcher.dispatch(_message(message=message, chat_mode=True), WHO)

    assert result["generation_result"] == {"type": "streaming"}
    assert _entries() == {}


async def test_where_a_model_decides_the_entry_stays(dispatcher):
    dispatcher.detect_intent = AsyncMock(return_value=INTENT_GENERATE_CREW)

    await dispatcher.dispatch(_message(), WHO)

    (entry,) = _entries().values()
    root = entry.data.spans[0]
    assert (root.name, root.outputs["intent"]) == ("dispatcher", "generate_crew")


async def test_a_chat_that_looks_for_an_existing_crew_asks_a_model(dispatcher):
    await dispatcher.dispatch(_message(chat_mode=True, prefer_existing=True), WHO)

    assert list(_entries()) == ["dispatcher"]


async def test_the_entry_names_its_conversation_and_its_message(dispatcher):
    dispatcher.detect_intent = AsyncMock(return_value=INTENT_GENERATE_CREW)

    await dispatcher.dispatch(_message(), WHO)

    info = _entries()["dispatcher"].info
    assert info.trace_metadata[SESSION] == "chat-1"
    assert info.trace_metadata["mlflow.trace.user"] == "user@example.com"
    assert info.request_preview == "Who renewed?"


async def test_the_log_names_this_entry_not_the_one_before(dispatcher, caplog):
    dispatcher.detect_intent = AsyncMock(return_value=INTENT_GENERATE_CREW)
    with start_root_trace("someone else's"):
        pass

    with caplog.at_level(logging.INFO):
        await dispatcher.dispatch(_message(), WHO)

    entries = _entries()
    assert entries["dispatcher"].info.trace_id in caplog.text
    assert entries["someone else's"].info.trace_id not in caplog.text


# --- the entry of what the message started ---


@pytest.fixture
def generation():
    """The real progressive path; its two ways to work only leave a span."""
    service = CrewGenerationService(MagicMock())
    service.may_go_on = asyncio.Event()
    service.done = asyncio.Event()

    async def work(*_args):
        await service.may_go_on.wait()
        with mlflow.start_span("plan"):
            pass
        service.done.set()

    service._generate_crew = work
    service._run_chat_fast_path = work
    return service


async def _started_from_a_dispatch(service, **fields):
    """As in the app: the dispatch is over before the work it started begins."""
    with start_root_trace("dispatcher"):
        await dispatch_progressive(
            service, _message(**fields), "Who renewed?", [], WHO, mlflow_enabled=True
        )
    service.may_go_on.set()
    await asyncio.wait_for(service.done.wait(), 10)
    await asyncio.sleep(0.05)  # the entry is written as the task ends


async def test_a_crew_planned_for_a_message_is_an_entry_of_the_same_chat(generation):
    await _started_from_a_dispatch(generation)

    entry = _entries()["crew_generation"]
    assert [span.name for span in entry.data.spans] == ["crew_generation", "plan"]
    assert entry.info.trace_metadata[SESSION] == "chat-1"
    assert entry.info.request_preview == "Who renewed?"


async def test_an_answer_run_has_no_entry_for_a_generation(generation):
    """Nothing is generated: the answer has its own entry."""
    await _started_from_a_dispatch(generation, chat_mode=True, auto_execute=True)

    assert "crew_generation" not in _entries()


async def test_a_plan_that_a_builder_turn_waits_for_is_part_of_it(
    generation, monkeypatch
):
    monkeypatch.setattr(
        "src.services.generation.crew.dispatch.current_event_context",
        lambda: {"generation_job_id": "job-1"},
    )
    generation.may_go_on.set()

    with start_root_trace("crew_plan"):
        await dispatch_progressive(
            generation, _message(), "Who renewed?", [], WHO, mlflow_enabled=True
        )

    (entry,) = _entries().values()
    names = [span.name for span in entry.data.spans]
    assert names == ["crew_plan", "crew_generation", "plan"]
