"""Telling the chat agent which connected tools it holds.

Connecting an MCP server binds its tools to the agent, but the prompt only named
the SERVER, as a "data source". A small model did not link that name to the tools
it was handed: it called nothing and answered that it had no access, or described
what it would do and asked whether to proceed.

So this names the tools themselves, as ``attachment_hint`` does for files, and
says that they can be used. They take the place of the "data sources" line, and
the task asks the agent to carry the request out instead of to respond to it: with
the hint only added next to those words, the same model still answered with a plan.

A connected server can be anything, so the text names no kind of work. It stays
conditional: a greeting must not start a tool, which is also why the call is not
forced (see ``services/llm/handlers/vllm.py``). And only a lookup is free of
questions: some servers can delete or send. A tool that needs a person's approval
still waits for it; that gate is not in the prompt.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Dict, List, Tuple

from src.services.generation.crew.chat_fast_path import CHAT_TASK_DESCRIPTION
from src.services.generation.crew.run_config import (
    ANSWER_FROM_CONVERSATION_RULE,
    MCP_SOURCES_LINE,
)
from src.services.tools.base import sanitize_tool_name

#: What a chat turn with connected tools is asked, in place of
#: ``CHAT_TASK_DESCRIPTION``. ``services.memory.text`` strips it, and the hint.
ACT_ON_THE_REQUEST = "Carry out the user's request."

_SOURCES_LINE = re.compile(rf"^{re.escape(MCP_SOURCES_LINE)}: .*$", re.MULTILINE)

#: Names listed per server before the hint switches to a count: enough for the
#: servers people connect, and a server with hundreds cannot crowd the prompt.
MAX_LISTED = 25


def _picked_servers(agent_spec: Mapping[str, object]) -> List[str]:
    """The servers chosen for this agent, longest name first."""
    configs = agent_spec.get("tool_configs")
    picked = configs.get("MCP_SERVERS") if isinstance(configs, Mapping) else None
    servers = picked.get("servers") if isinstance(picked, Mapping) else None
    names = [str(s) for s in servers] if isinstance(servers, (list, tuple)) else []
    return sorted(names, key=len, reverse=True)


def _connected_tools(agent: object) -> List[Tuple[str, str]]:
    """(name, name the model knows it by) of the agent's MCP tools.

    The two differ, and per engine: each one cleans tool names its own way, and a
    call under any other name reaches no tool. The CrewAI engine wraps each Kasal
    tool in an adapter (``_kasal_tool``) that knows its name there.
    """
    tools = getattr(agent, "tools", None)
    if not isinstance(tools, Iterable):
        return []
    found = []
    for tool in tools:
        if hasattr(getattr(tool, "_kasal_tool", tool), "_mcp_tool_wrapper"):
            name = str(getattr(tool, "name", ""))
            known_as = getattr(tool, "name_for_model", None) or sanitize_tool_name(name)
            found.append((name, str(known_as)))
    return found


def _by_server(
    tools: Iterable[Tuple[str, str]], servers: List[str]
) -> Dict[str, List[str]]:
    """The model's tool names per server. A tool is named ``<server>_<tool>``."""
    groups: Dict[str, List[str]] = {}
    for name, known_as in tools:
        server = next((s for s in servers if name.startswith(f"{s}_")), "other")
        groups.setdefault(server, []).append(known_as)
    return groups


def build_connected_tools_hint(
    agent_spec: Mapping[str, object], agent: object, prompt: str = ""
) -> str:
    """What the agent can call, or "" when nothing is connected.

    Also "" for a turn that only rephrases the last answer: it was told not to
    research the question again.
    """
    connected = _connected_tools(agent)
    if not connected or ANSWER_FROM_CONVERSATION_RULE in prompt:
        return ""
    lines = []
    servers = _picked_servers(agent_spec or {})
    for server, tools in _by_server(connected, servers).items():
        more = len(tools) - MAX_LISTED
        suffix = f" (and {more} more)" if more > 0 else ""
        lines.append(f"- {server}: {', '.join(tools[:MAX_LISTED])}{suffix}")
    return (
        "Connected tools you can call right now:\n" + "\n".join(lines) + "\n"
        "If one of them can look up or do what the request asks for, call it first "
        "instead of describing what you would do. To look something up, do not ask "
        "first, and use your best guess for an input you do not know. Create, change, "
        "send or delete only what the user asked for. Report only what the tools "
        "returned. Do not say you lack access to something they give you."
    )


def name_connected_tools(
    prompt: str, agent_spec: Mapping[str, object], agent: object
) -> str:
    """The turn's task, naming the agent's connected tools; as it was without any.

    Kasal's own sentences are replaced where Kasal puts them: the opening, and the
    last "data sources" line. The user's words stand between the two.
    """
    hint = build_connected_tools_hint(agent_spec, agent, prompt)
    if not hint:
        return prompt
    if prompt.startswith(CHAT_TASK_DESCRIPTION):
        prompt = ACT_ON_THE_REQUEST + prompt[len(CHAT_TASK_DESCRIPTION) :]
    lines = list(_SOURCES_LINE.finditer(prompt))
    if not lines:
        return f"{prompt}\n\n{hint}"
    return prompt[: lines[-1].start()] + hint + prompt[lines[-1].end() :]
