"""What an MCP server receives for the arguments a model wrote.

The rules are in ``mcp_adapter_utils.parameters``: an empty value means "not
given" and is left out, anything else is converted to the type the server
declares. The tool the agent calls must let those values through to that step.
"""

from typing import Any, Dict
from unittest.mock import AsyncMock, patch

import pytest

from src.services.tools.mcp_adapter import MCPAdapter
from src.services.tools.mcp_handler import create_kasal_tool_from_mcp

SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "description": "What to click"},
        "double": {"type": "boolean"},
        "button": {"type": "string", "enum": ["left", "right"]},
        "keys": {"type": "array", "items": {"type": "string"}},
        "times": {"type": "integer"},
        "seconds": {"type": "number"},
        "options": {"type": "object"},
    },
    "required": ["target"],
}


@pytest.fixture
def server():
    """The tool as an agent gets it, and the call that would leave Kasal."""
    adapter = MCPAdapter({"url": "https://example.com/mcp", "max_retries": 1})
    adapter._tool_schemas["click"] = SCHEMA
    tool = create_kasal_tool_from_mcp(
        {
            "name": "click",
            "description": "Click something",
            "input_schema": SCHEMA,
            "adapter": adapter,
        }
    )
    with (
        patch.object(
            adapter,
            "_get_authentication_headers",
            AsyncMock(return_value={"Authorization": "Bearer x"}),
        ),
        patch.object(
            adapter, "_execute_with_transport", AsyncMock(return_value="done")
        ) as call,
    ):
        yield tool, call


def sent(call: AsyncMock) -> Dict[str, Any]:
    call.assert_awaited_once()
    return call.await_args.args[1]


def test_optional_arguments_given_as_null_are_left_out(server):
    tool, call = server

    result = tool.run(target="a", double=None, button=None, keys=None, times=None)

    assert result == "done"
    assert sent(call) == {"target": "a"}


@pytest.mark.parametrize(
    "name, value",
    [
        ("double", True),
        ("double", False),
        ("keys", ["Shift", "Alt"]),
        ("times", 2),
        ("seconds", 1.5),
        ("options", {"force": True}),
    ],
)
def test_a_value_of_the_declared_type_arrives_unchanged(server, name, value):
    tool, call = server

    assert tool.run(target="a", **{name: value}) == "done"

    received = sent(call)[name]
    assert received == value
    assert type(received) is type(value)


@pytest.mark.parametrize(
    "name, text, value",
    [
        ("double", "true", True),
        ("keys", '["Shift"]', ["Shift"]),
        ("times", "2", 2),
        ("seconds", "1.5", 1.5),
        ("options", '{"force": true}', {"force": True}),
    ],
)
def test_a_value_written_as_text_is_still_converted(server, name, text, value):
    tool, call = server

    tool.run(target="a", **{name: text})

    assert sent(call)[name] == value


@pytest.mark.parametrize("arguments", [{}, {"target": None}])
def test_a_missing_required_argument_is_refused_before_the_call(server, arguments):
    tool, call = server

    with pytest.raises(ValueError, match="target"):
        tool.run(**arguments)

    call.assert_not_awaited()


def test_the_model_is_shown_the_same_arguments_as_before(server):
    tool, _ = server

    shown = tool.args_schema.model_json_schema()

    assert shown["required"] == ["target"]
    assert {spec["type"] for spec in shown["properties"].values()} == {"string"}
    assert shown["properties"]["target"]["description"] == "What to click"
