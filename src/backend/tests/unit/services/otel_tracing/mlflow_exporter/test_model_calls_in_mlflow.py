"""A crew's trace in MLflow shows each request to the model, with its tokens.

An agent's start waits for no end event, because the bridge records none. It was
closed by the first model reply all the same, and that request then had no span.
The tokens were on the span under Kasal's own names, which MLflow does not count.

Real events, the real bridge and exporter and a real store.
"""

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from src.core.events.bus import EventBus
from src.core.events.types import (
    AgentExecutionStartedEvent,
    CrewKickoffCompletedEvent,
    CrewKickoffStartedEvent,
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
    LLMCallType,
)
from src.services.mlflow.setup_result import MlflowSetupResult
from src.services.otel_tracing.event_bridge import OTelEventBridge
from src.services.otel_tracing.mlflow_exporter import KasalMLflowSpanExporter

from ...chat.traced_turn_support import mlflow_store


class _Role:
    """What the events carry of an agent, a task and a crew."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


AGENT = _Role(role="Researcher", id="a1")
TASK = _Role(name="Find it", id="t1", description="Find it")
QUESTION = [
    {"role": "system", "content": "You are a researcher"},
    {"role": "user", "content": "find it"},
]


@pytest.fixture
def crew(tmp_path, monkeypatch):
    """Emits one crew run's events; its model spans, oldest first."""

    def run(*model_events):
        bus = EventBus()
        setup = MlflowSetupResult(enabled=True, tracing_ready=True)
        exporter = KasalMLflowSpanExporter("job-1", setup)
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        bridge = OTelEventBridge(provider.get_tracer("t"), "job-1")
        bridge.register(bus)
        bus.emit(None, CrewKickoffStartedEvent(crew_name="c", inputs={"q": "find it"}))
        bus.emit(
            AGENT, AgentExecutionStartedEvent(agent=AGENT, task=TASK, task_prompt="p")
        )
        for event in model_events:
            bus.emit(None, event)
        bus.emit(None, CrewKickoffCompletedEvent(crew_name="c", output="the answer"))
        mlflow.flush_trace_async_logging()
        client = MlflowClient()
        stored_in = client.get_experiment_by_name("chat-tools-test").experiment_id
        (trace,) = client.search_traces(locations=[stored_in])
        spans = [s for s in trace.data.spans if s.span_type == "CHAT_MODEL"]
        return trace, sorted(spans, key=lambda s: s.start_time_ns)

    with mlflow_store(tmp_path, monkeypatch):
        mlflow.tracing.enable()
        yield run


def _asked(messages=QUESTION):
    return LLMCallStartedEvent(
        messages=messages, model="test-model", from_agent=AGENT, from_task=TASK
    )


def _answered(text, prompt, completion, **more):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        **more,
    }
    return LLMCallCompletedEvent(
        messages=QUESTION,
        response=text,
        call_type=LLMCallType.LLM_CALL,
        usage=usage,
        model="test-model",
        from_agent=AGENT,
        from_task=TASK,
    )


def _said(span):
    return span.outputs["choices"][0]["message"]["content"]


def test_each_request_is_a_span_of_its_own(crew):
    _, spans = crew(
        _asked(),
        _answered("[tool_calls] look_up", 100, 5),
        _asked(),
        _answered("the answer", 300, 20),
    )

    assert [_said(s) for s in spans] == ["[tool_calls] look_up", "the answer"]
    assert all(s.end_time_ns > s.start_time_ns for s in spans)


def test_mlflow_counts_the_tokens_of_all_of_them(crew):
    trace, spans = crew(
        _asked(),
        _answered("[tool_calls] look_up", 100, 5, cached_prompt_tokens=80),
        _asked(),
        _answered("the answer", 300, 20),
    )

    first = spans[0].attributes["mlflow.chat.tokenUsage"]
    assert (first["input_tokens"], first["output_tokens"]) == (100, 5)
    assert first["cache_read_input_tokens"] == 80
    assert trace.info.token_usage["total_tokens"] == 425
    assert [s.attributes["mlflow.llm.model"] for s in spans] == ["test-model"] * 2


def test_a_request_shows_what_was_asked(crew):
    _, (span,) = crew(_asked(), _answered("the answer", 10, 2))

    assert span.inputs == {"messages": QUESTION}


def test_a_request_without_reported_tokens_claims_none(crew):
    reply = _answered("the answer", 10, 2)
    reply.usage = None

    trace, (span,) = crew(_asked(), reply)

    assert "mlflow.chat.tokenUsage" not in span.attributes
    assert not trace.info.token_usage


def test_a_failed_request_is_one_span_that_says_why(crew):
    failed = LLMCallFailedEvent(
        error="the endpoint is gone",
        model="test-model",
        from_agent=AGENT,
        from_task=TASK,
    )

    _, (span,) = crew(_asked(), failed)

    assert span.status.status_code == "ERROR"
    assert "the endpoint is gone" in str(span.outputs)


def test_the_agent_ends_with_what_it_answered_last(crew):
    trace, _ = crew(
        _asked(),
        _answered("[tool_calls] look_up", 100, 5),
        _asked(),
        _answered("the answer", 300, 20),
    )

    (agent,) = [s for s in trace.data.spans if s.name == "agent:Researcher"]
    assert agent.outputs["content"] == "the answer"
