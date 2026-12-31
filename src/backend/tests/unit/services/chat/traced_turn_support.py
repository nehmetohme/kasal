"""One traced chat turn: the real wrapped tool, the chat's handlers, a real store."""

import asyncio
import functools
import importlib
import json
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlflow
from mlflow.tracking import MlflowClient

from src.core.execution_scope import execution_scope
from src.core.llm.transport.completion import OpenAICompletion
from src.schemas.crew import CrewStreamingRequest
from src.schemas.execution import CrewConfig
from src.services.chat import turn_trace
from src.services.chat.run_handlers import BusBindings, ChatRunHandlers, RunIdentity
from src.services.chat.service import LightAgentService
from src.services.execution.runtime.executor import wrap_tool
from src.services.generation.crew.run_config import build_run_config
from src.services.tools.base import BaseTool

# Imported before any patch: see test_turn_trace_destination.
for _module in ("src.services.mlflow.tracing", "src.services.mlflow.mlflow_setup"):
    importlib.import_module(_module)

CALL_SECONDS = 0.05


#: Where a run's trace id is stored.
SAVE_TRACE_ID = (
    "src.services.execution.status.ExecutionStatusService.update_mlflow_trace_id"
)


def workspace(group_id):
    return SimpleNamespace(
        primary_group_id=group_id, group_ids=[group_id], group_email=None
    )


class Lookup(BaseTool):
    name: str = "crm_find_customer"
    description: str = "Find a customer"

    def _run(self, query: str = "", api_key: str = "") -> str:
        time.sleep(CALL_SECONDS)
        if query == "broken":
            raise RuntimeError("the CRM is unreachable")
        if query == "long":
            return "x" * 50_000
        return f"rows for {query}"


@contextmanager
def mlflow_store(tmp_path, monkeypatch):
    """A temporary MLflow store; its settings are process-wide, so put back."""
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.chdir(tmp_path)  # MLflow keeps the files of an experiment where it is
    previous_uri = mlflow.get_tracking_uri()
    previous_experiment = mlflow.tracking.fluent._active_experiment_id
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("chat-tools-test")
    try:
        yield uri
    finally:
        mlflow.set_tracking_uri(previous_uri)
        mlflow.tracking.fluent._active_experiment_id = previous_experiment


class ToolAgent:
    """Calls the tool once per query, on a worker thread as both engines do."""

    role = "Assistant"

    def __init__(self, agent_id, *queries, meanwhile=None):
        self.id = agent_id
        self._queries = queries
        self._meanwhile = meanwhile

    async def kickoff_async(self, _prompt):
        if self._meanwhile is not None:
            await self._meanwhile()
        call = wrap_tool(Lookup(), agent=self)
        for query in self._queries:
            try:
                await asyncio.to_thread(call, query=query, api_key="s3cret-value")
            except RuntimeError:
                pass  # the engine hands the error to the model and goes on
        return SimpleNamespace(raw="answer")


LOOKUP_SCHEMA = {
    "type": "function",
    "function": {
        "name": "crm_find_customer",
        "description": "Find a customer",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _reply(text, calls, tokens):
    """One answer of the endpoint; ``calls`` are arguments for the lookup tool."""
    asked, answered = tokens
    tool_calls = [
        SimpleNamespace(
            id=f"c{index}",
            type="function",
            function=SimpleNamespace(
                name="crm_find_customer", arguments=json.dumps(arguments)
            ),
        )
        for index, arguments in enumerate(calls)
    ]
    message = SimpleNamespace(content=text, tool_calls=tool_calls or None)
    usage = SimpleNamespace(
        prompt_tokens=asked,
        completion_tokens=answered,
        total_tokens=asked + answered,
        prompt_tokens_details=None,
    )
    choice = SimpleNamespace(
        finish_reason="tool_calls" if calls else "stop", message=message
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def says(text, tokens=(10, 2)):
    return _reply(text, [], tokens)


def looks_up(*calls, tokens=(10, 2)):
    return _reply("", calls, tokens)


class ModelAgent:
    """Asks the real transport, with the lookup tool; the endpoint is a script."""

    role = "Assistant"

    def __init__(self, agent_id, *replies, meanwhile=None):
        self.id = agent_id
        self.llm = OpenAICompletion(model="test-model")
        self._replies = iter(replies)
        self._meanwhile = meanwhile
        endpoint = MagicMock()
        endpoint.chat.completions.create.side_effect = self._answer
        object.__setattr__(self.llm, "_client", endpoint)

    def _answer(self, **_request):
        time.sleep(CALL_SECONDS)
        reply = next(self._replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def kickoff_async(self, prompt):
        if self._meanwhile is not None:
            await self._meanwhile()
        answer = await asyncio.to_thread(
            self.llm.call,
            [
                {"role": "system", "content": "You are an assistant"},
                {"role": "user", "content": prompt},
            ],
            [LOOKUP_SCHEMA],
            available_functions={"crm_find_customer": wrap_tool(Lookup(), agent=self)},
            from_agent=self,
        )
        return SimpleNamespace(raw=answer)


@contextmanager
def tracing_ready(ready=True):
    """The store the test chose is ready, or not, without the MLflow setup and
    without a database to keep the trace's id in.

    For a fixture or a whole test, never for one of two turns at once: patches
    that overlap put each other's stand-in back.
    """
    setup = patch.multiple(
        turn_trace,
        _tracing_ready=AsyncMock(return_value=ready),
        _destination_is_ours=lambda _ctx: True,
    )
    with setup, patch(SAVE_TRACE_ID, AsyncMock(return_value=True)):
        yield


def chat_config(question, session_id=None):
    """What a chat's kickoff gets for ``question``, from the real builders."""
    from src.services.execution.run_launch import derive_placeholder_run_name
    from src.services.generation.crew.chat_fast_path import CHAT_TASK_DESCRIPTION

    request = CrewStreamingRequest(
        prompt=question, chat_mode_type="chat", session_id=session_id
    )
    agent = {"id": "chat", "role": "Assistant", "goal": "g", "backstory": "b"}
    task = {
        "id": "chat",
        "description": CHAT_TASK_DESCRIPTION,
        "expected_output": "A helpful, complete answer to the user's request.",
        "agent_id": "chat",
    }
    config = CrewConfig(**build_run_config(request, [agent], [task]))
    config.inputs["run_name"] = derive_placeholder_run_name(
        config.agents_yaml, config.tasks_yaml
    )
    return config


async def traced_turn(agent, execution_id, group="g1", config=None):
    """One turn with the chat's own handlers on the bus."""
    turn = SimpleNamespace(
        log=lambda _msg: None, slide_edit=False, execution_id=execution_id
    )
    rows: list = []
    tracer = SimpleNamespace(
        base=lambda kind, output, *_rest: (kind, output),
        schedule=rows.append,
        main_loop=None,
    )
    run = RunIdentity(
        agent=agent,
        agent_id=agent.id,
        role_lower="assistant",
        execution_id=execution_id,
    )
    handlers = ChatRunHandlers(
        turn=turn,
        tracer=tracer,
        run=run,
        matches_run=functools.partial(LightAgentService._event_matches_run, run=run),
    )
    unused = SimpleNamespace(on_memory_query=None, on_memory_retrieval=None)
    bindings = BusBindings(handlers, unused, lambda *_: None)
    bindings.register(None)
    config = config or SimpleNamespace(model="m", inputs={}, session_id=None)
    try:
        with execution_scope(execution_id):
            result = await LightAgentService()._kickoff_with_mlflow_trace(
                agent,
                "prompt",
                config,
                execution_id,
                execution_id,
                workspace(group),
                group,
            )
    finally:
        bindings.unregister()
    return result, rows


def traces_by_root(uri=None, experiment="chat-tools-test"):
    """root name -> its other spans, in the order they started."""
    client = MlflowClient(tracking_uri=uri)
    stored_in = client.get_experiment_by_name(experiment)
    if stored_in is None:
        return {}
    found = {}
    for trace in client.search_traces(locations=[stored_in.experiment_id]):
        spans = trace.data.spans
        root = next(s for s in spans if s.parent_id is None)
        children = [s for s in spans if s.parent_id == root.span_id]
        assert len(children) == len(spans) - 1, "a span hangs outside the root"
        found[root.name] = sorted(children, key=lambda s: s.start_time_ns)
    return found
