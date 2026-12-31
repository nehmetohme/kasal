"""The requests a chat turn makes to its model, as CHAT_MODEL spans.

One span per request, in the shape a crew's trace has: the messages sent, the
reply (or the error), the model and the tokens. See ``turn_trace_tools`` for the
tools that run between them and for how a span finds its turn.
"""

from typing import Callable, Dict, List

from src.services.chat.turn_trace_tools import record_finished
from src.services.mlflow.model_calls import assistant_message, model_call_attributes
from src.services.trace.tool_args import tool_args_text


def _tool_call(call: object) -> object:
    """A tool call among the messages, with credentials in its arguments masked."""
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        return call
    function = call["function"]
    masked = {**function, "arguments": tool_args_text(function.get("arguments"))}
    return {**call, "function": masked}


def _sent(messages: object, clamp: Callable[[str], str]) -> List[object]:
    """The messages of a request as the trace keeps them."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not isinstance(messages, list):
        return []
    kept: List[object] = []
    for message in messages:
        if isinstance(message, dict):
            message = dict(message)
            if isinstance(message.get("content"), str):
                message["content"] = clamp(message["content"])
            if isinstance(message.get("tool_calls"), list):
                message["tool_calls"] = [_tool_call(c) for c in message["tool_calls"]]
        kept.append(message)
    return kept


def trace_model_call(
    execution_id: str, event: object, clamp: Callable[[str], str]
) -> None:
    """Write one answered or failed request; nothing when the turn is not traced.

    ``clamp`` cuts a text to what a trace keeps, and says so in the text.
    """
    error = getattr(event, "error", None)
    outputs: Dict[str, object]
    if error is not None:
        outputs = {"error": clamp(str(error))}
    else:
        response = getattr(event, "response", None)
        outputs = assistant_message(clamp("" if response is None else str(response)))
    usage = getattr(event, "usage", None)
    record_finished(
        execution_id,
        "llm_call",
        "CHAT_MODEL",
        inputs={"messages": _sent(getattr(event, "messages", None), clamp)},
        outputs=outputs,
        attributes=model_call_attributes(
            getattr(event, "served_model", None) or getattr(event, "model", None),
            usage if isinstance(usage, dict) else None,
        ),
        started_at=getattr(event, "started_at", None),
        failed=error is not None,
    )
