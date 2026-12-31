"""What MLflow reads on a span to know it is a request to a model.

MLflow adds up tokens, and prices them where it knows the model, from these
attributes. A span that carries the same numbers under other names counts as
nothing. Chats, crews and flows all write them through here.
"""

from typing import Mapping, Optional

# The transport's name for a count -> MLflow's (``TokenUsageKey``).
_TOKEN_COUNTS = {
    "prompt_tokens": "input_tokens",
    "completion_tokens": "output_tokens",
    "total_tokens": "total_tokens",
    "cached_prompt_tokens": "cache_read_input_tokens",
    "cache_creation_tokens": "cache_creation_input_tokens",
}


def model_call_attributes(
    model: Optional[object], usage: Optional[Mapping[str, object]]
) -> dict[str, object]:
    """The model and the tokens of one request, as MLflow reads them.

    A request whose tokens the endpoint did not report claims none, rather than
    zero.
    """
    attributes: dict[str, object] = {}
    if model:
        attributes["mlflow.llm.model"] = str(model)
    counts = {
        name: value
        for ours, name in _TOKEN_COUNTS.items()
        if isinstance(value := (usage or {}).get(ours), int)
    }
    if "input_tokens" in counts or "output_tokens" in counts:
        asked = counts.setdefault("input_tokens", 0)
        answered = counts.setdefault("output_tokens", 0)
        counts.setdefault("total_tokens", asked + answered)
        attributes["mlflow.chat.tokenUsage"] = counts
    return attributes


def assistant_message(text: str) -> dict[str, object]:
    """A reply in the shape MLflow shows as a chat message."""
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}
