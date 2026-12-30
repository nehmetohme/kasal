"""The chat agent must know what its connected tools are, and use them.

The failure: with an MCP server connected, the agent held its tools, called none,
and answered that it had no access or asked whether to proceed. The prompt only
said "MCP data sources attached — query them for data questions" and the server's
name.

Adding a hint next to those words hardly helped. Putting the tools in the place of
that line, and asking the agent to carry the request out instead of to respond to
it, did. A connected server can be anything, so the text names no kind of work,
and it never invites the agent to change something it was not asked to change.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from crewai.utilities.agent_utils import convert_tools_to_openai_schema

from src.services.chat.connected_tools_hint import (
    MAX_LISTED,
    build_connected_tools_hint,
)
from src.services.chat.turn_kickoff import kickoff_chat_turn
from src.services.execution.harnesses import binding_for
from src.services.execution.runtime.executor import tool_schema
from src.services.generation.crew.chat_fast_path import CHAT_TASK_DESCRIPTION
from src.services.generation.crew.run_config import ANSWER_FROM_CONVERSATION_RULE
from src.services.memory.text import strip_run_boilerplate
from src.services.tools.mcp_handler import create_kasal_tool_from_mcp


def _mcp(name):
    """A connected tool: the MCP layer keeps its wrapper on it."""
    return SimpleNamespace(name=name, _mcp_tool_wrapper=object())


def _agent(*tools):
    return SimpleNamespace(tools=list(tools))


SPEC = {"tool_configs": {"MCP_SERVERS": {"servers": ["crm"]}}}
CHAT_PROMPT = (
    f"{CHAT_TASK_DESCRIPTION}\n\n"
    "USER REQUEST — this run exists to answer it:\nwhich orders are late?\n\n"
    "MCP data sources attached — query them for data questions: crm\n\n"
    "Expected output: A helpful, complete answer to the user's request."
)
OPEN, READ = _mcp("crm_search"), _mcp("crm_read")


class TestWhatTheAgentIsTold:
    def test_it_names_the_server_and_its_tools(self):
        hint = build_connected_tools_hint(SPEC, _agent(OPEN, READ))
        assert "crm: crm_search, crm_read" in hint

    def test_it_says_to_act_instead_of_refusing_or_describing(self):
        hint = build_connected_tools_hint(SPEC, _agent(OPEN))
        assert "call it first" in hint
        assert "Do not say you lack access" in hint

    def test_it_asks_nobody_before_a_lookup_only(self):
        """A server may delete or send: never guess there, never act unasked."""
        hint = build_connected_tools_hint(SPEC, _agent(OPEN))
        assert "To look something up, do not ask first" in hint
        assert "Create, change, send or delete only what the user asked for" in hint

    def test_it_asks_for_results_that_a_tool_returned(self):
        """It had called a tool that returned no content, and invented the content."""
        hint = build_connected_tools_hint(SPEC, _agent(OPEN))
        assert "Report only what the tools returned" in hint

    def test_it_leaves_requests_that_need_no_tool_alone(self):
        """A greeting must not start a tool, so the rule is conditional."""
        hint = build_connected_tools_hint(SPEC, _agent(OPEN))
        assert "If one of them can" in hint

    def test_each_server_is_listed_with_its_own_tools(self):
        spec = {"tool_configs": {"MCP_SERVERS": {"servers": ["crm", "mail"]}}}
        hint = build_connected_tools_hint(spec, _agent(OPEN, _mcp("mail_search"), READ))
        assert "crm: crm_search, crm_read" in hint
        assert "mail: mail_search" in hint

    @pytest.mark.parametrize("engine", ["kasal", "crewai"])
    def test_a_tool_is_named_as_the_engine_gives_it_to_the_model(self, engine):
        """Each engine cleans tool names its own way ("-" stays, or becomes "_").

        A call under any other name reaches no tool: the turn failed with "The
        provider returned no content".
        """
        tool = create_kasal_tool_from_mcp(
            {
                "name": "Find-Order",
                "description": "Find an order",
                "input_schema": {"type": "object", "properties": {}},
                "adapter": object(),
            }
        )
        tool.name = "my-crm_Find-Order"
        tools = binding_for(engine).adapt_tools([tool])
        if engine == "crewai":
            sent = convert_tools_to_openai_schema(tools)[0][0]["function"]["name"]
        else:
            sent = tool_schema(tools[0])["function"]["name"]
        spec = {"tool_configs": {"MCP_SERVERS": {"servers": ["my-crm"]}}}
        hint = build_connected_tools_hint(spec, _agent(*tools))
        assert f"- my-crm: {sent}\n" in hint

    def test_a_tool_of_a_server_enabled_for_everyone_is_listed_too(self):
        """Not picked for this turn, so its server is not in the agent's config."""
        hint = build_connected_tools_hint({}, _agent(_mcp("wiki_search")))
        assert "wiki_search" in hint

    def test_a_long_list_is_cut_and_says_so(self):
        tools = [_mcp(f"crm_{n}") for n in range(MAX_LISTED + 5)]
        hint = build_connected_tools_hint(SPEC, _agent(*tools))
        assert f"crm_{MAX_LISTED - 1}" in hint
        assert f"crm_{MAX_LISTED}" not in hint
        assert "(and 5 more)" in hint


class TestWhenThereIsNothingToSay:
    @pytest.mark.parametrize(
        "agent",
        [
            pytest.param(_agent(), id="no tools"),
            pytest.param(SimpleNamespace(), id="an agent without a tool list"),
            pytest.param(
                _agent(SimpleNamespace(name="PerplexityTool")), id="built-in tools only"
            ),
        ],
    )
    def test_the_prompt_is_not_touched(self, agent):
        assert build_connected_tools_hint(SPEC, agent) == ""

    def test_a_turn_that_only_rephrases_the_last_answer_is_not_sent_to_the_tools(self):
        prompt = f"Make it shorter.\n\n{ANSWER_FROM_CONVERSATION_RULE}"
        assert build_connected_tools_hint(SPEC, _agent(OPEN), prompt) == ""

    def test_a_server_that_gave_no_tools_is_not_promised(self):
        """The server was picked but is down: claiming its tools would be false."""
        spec = {"tool_configs": {"MCP_SERVERS": {"servers": ["crm", "mail"]}}}
        assert "mail" not in build_connected_tools_hint(spec, _agent(OPEN))


class TestTheTurn:
    async def _prompt_of(self, agent, prompt="which orders are late?"):
        service = SimpleNamespace(_kickoff_with_mlflow_trace=AsyncMock())
        config = SimpleNamespace(inputs={}, model="m", output_contract=None)
        await kickoff_chat_turn(
            service,
            agent,
            config,
            "exec-1",
            "trace",
            None,
            "group-1",
            prompt,
            SPEC,
            None,
            None,
            lambda _msg: None,
        )
        return service._kickoff_with_mlflow_trace.await_args.args[1]

    async def test_the_tools_take_the_place_of_the_data_sources_line(self):
        sent = await self._prompt_of(_agent(OPEN), CHAT_PROMPT)
        assert "crm: crm_search" in sent
        assert "MCP data sources attached" not in sent
        assert sent.index("which orders are late?") < sent.index("crm: crm_search")
        assert sent.index("crm: crm_search") < sent.index("Expected output:")

    async def test_the_agent_is_asked_to_act_not_to_respond(self):
        sent = await self._prompt_of(_agent(OPEN), CHAT_PROMPT)
        assert sent.startswith("Carry out the user's request.")
        assert CHAT_TASK_DESCRIPTION not in sent

    async def test_the_users_own_words_are_never_changed(self):
        """They may quote the sentence that is replaced."""
        quoted = CHAT_PROMPT.replace(
            "which orders are late?", f"translate: {CHAT_TASK_DESCRIPTION}"
        )
        sent = await self._prompt_of(_agent(OPEN), quoted)
        assert f"translate: {CHAT_TASK_DESCRIPTION}" in sent

    async def test_a_task_without_that_line_still_gets_the_tools(self):
        """A server that is enabled for everyone is not named in the task."""
        sent = await self._prompt_of(_agent(OPEN), "which orders are late?")
        assert sent.startswith("which orders are late?")
        assert "crm: crm_search" in sent

    async def test_a_turn_without_connected_tools_is_sent_as_it_was(self):
        assert await self._prompt_of(_agent(), CHAT_PROMPT) == CHAT_PROMPT

    async def test_memory_is_searched_for_the_request_not_for_the_hint(self):
        """The CrewAI engine searches memory with the whole prompt."""
        tools = _agent(OPEN, READ)
        with_tools = strip_run_boilerplate(await self._prompt_of(tools, CHAT_PROMPT))
        assert with_tools == "which orders are late?"
