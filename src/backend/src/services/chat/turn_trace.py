"""One chat kickoff inside an MLflow root trace, in the teamspace's own experiment.

Chat runs in the server process, beside every other teamspace's turns, so its
MLflow setup is the PARENT-process one the dispatcher and the builder use
(``mlflow_parent_setup.configure_parent_mlflow_tracing``): memoized per
teamspace, its OAuth and ``set_experiment`` work on a worker thread, and no
process-wide root-trace autolog. The crew subprocess's setup, which chat used
to run every turn, is written for a process that holds a single run: it makes
blocking calls and changes process-wide MLflow state.

Where the trace goes:

- On Databricks Apps, and on an MLflow server of the teamspace's own, the parent
  setup binds the trace destination to the turn's own context, so concurrent
  turns each write to their own.
- Elsewhere the binding is process-wide. The root opens only while it is this
  teamspace's and no other setup is in flight, checked in the same synchronous
  step that opens it (a trace's experiment is fixed when its root starts).
  Otherwise the turn runs untraced rather than in another teamspace's
  experiment.

The trace carries the root span — the question, the prompt sent, the answer, the
chat session — and under it a span per request to the model
(``turn_trace_models``) and per tool call (``turn_trace_tools``).

Fully best-effort: an MLflow problem falls back to a plain kickoff, and
``kickoff_async`` runs exactly once (a real kickoff error propagates).
"""

import logging
from typing import Optional, Protocol

from src.services.chat.turn_trace_tools import steps_traced
from src.services.mlflow.own_server import own_server_chosen
from src.utils.databricks_app import is_databricks_app
from src.utils.user_context import GroupContext

logger = logging.getLogger(__name__)

_PROMPT_CAP = 20000
#: What a trace's name keeps of the question.
_NAME_CAP = 80

Prompt = str | list[dict[str, str]]


class _Agent(Protocol):
    async def kickoff_async(self, messages: Prompt) -> object:
        """Run the agent's turn."""


async def _tracing_ready(group_context: Optional[GroupContext]) -> bool:
    from src.db.session import routed_scoped_session
    from src.services.mlflow.mlflow_parent_setup import (
        configure_parent_mlflow_tracing,
    )

    async with routed_scoped_session() as session:
        return await configure_parent_mlflow_tracing(
            session, group_context, label="Chat"
        )


def _destination_is_ours(group_context: Optional[GroupContext]) -> bool:
    if is_databricks_app() or own_server_chosen():
        return True  # bound to this turn's context by the setup
    from src.services.mlflow.mlflow_parent_setup import owns_process_binding

    return owns_process_binding(group_context)


def _asked(config: object) -> str:
    """What the user wrote, without what Kasal puts around it for the model.

    "" for a config that holds no task (the kickoff was given its prompt).
    """
    from src.services.chat.turn_setup import turn_prompt
    from src.services.memory.text import strip_run_boilerplate

    try:
        return strip_run_boilerplate(turn_prompt(config))
    except ValueError:
        return ""


def _trace_inputs(
    kickoff_prompt: Prompt, run_name: str, question: str
) -> dict[str, object]:
    # The ACTUAL prompt sent to the model (conversation preamble + the current
    # message) beside the question it answers. Capped so a long conversation
    # does not bloat the trace.
    prompt = kickoff_prompt if isinstance(kickoff_prompt, str) else str(kickoff_prompt)
    if len(prompt) > _PROMPT_CAP:
        prompt = prompt[:_PROMPT_CAP] + "…[truncated]"
    asked = {"question": question} if question else {}
    return {**asked, "run_name": run_name, "prompt": prompt}


def _session_id(config: object) -> Optional[str]:
    """The conversation, which rides on the config or inside its inputs."""
    session_id = getattr(config, "session_id", None) or (
        getattr(config, "inputs", None) or {}
    ).get("session_id")
    return str(session_id) if session_id else None


async def kickoff_with_mlflow_trace(
    agent: _Agent,
    kickoff_prompt: Prompt,
    config: object,
    execution_id: str,
    trace_context: str,
    group_context: Optional[GroupContext],
) -> object:
    """Run ``agent.kickoff_async`` inside this teamspace's MLflow root trace."""

    async def _do() -> object:
        # Cooperative stop: POST /executions/{id}/stop sets this event and the
        # transport round loop checks it before every LLM round, so Stop
        # reaches an in-process chat run mid-flight. contextvars flow through
        # kickoff_async's asyncio.to_thread.
        from src.core.execution_stop import (
            bind_stop_event,
            discard_stop_event,
            reset_stop_event,
            stop_event_for,
        )

        stop_token = bind_stop_event(stop_event_for(execution_id))
        try:
            return await agent.kickoff_async(kickoff_prompt)
        finally:
            reset_stop_event(stop_token)
            discard_stop_event(execution_id)

    try:
        from src.services.mlflow.mlflow_setup import (
            extract_trace_outputs,
            set_trace_attributes,
        )
        from src.services.mlflow.session import in_one_line, show_in_list, tag_session
        from src.services.mlflow.trace_context import outside_any_trace
        from src.services.mlflow.trace_link import link_run_to_trace
        from src.services.mlflow.tracing import start_root_trace

        ready = await _tracing_ready(group_context)
    except Exception as setup_err:  # noqa: BLE001 — tracing is best-effort
        logger.warning(
            "[light_agent] MLflow setup failed; running without trace: %s",
            setup_err,
            exc_info=True,
        )
        return await _do()
    if not ready:
        logger.info("[light_agent] MLflow tracing not ready — chat kickoff untraced")
        return await _do()

    inputs_cfg = getattr(config, "inputs", None) or {}
    question = _asked(config)
    # The question before the run's name: a run starts out named after its task,
    # and every chat has the same task.
    named = question or inputs_cfg.get("run_name") or trace_context
    shown_as = in_one_line(named, _NAME_CAP)
    flow_config = {
        "model": getattr(config, "model", None),
        "execution_type": "agent",
        "run_name": shown_as,
    }
    inputs = _trace_inputs(kickoff_prompt, shown_as, question)
    # No await between this check and the root opening (see module docstring).
    if not _destination_is_ours(group_context):
        logger.info(
            "[light_agent] another teamspace holds the process-wide MLflow "
            "binding — chat kickoff untraced"
        )
        return await _do()
    root = None
    try:
        # The message's dispatch started this turn from inside its own trace.
        with (
            outside_any_trace(),
            start_root_trace(f"chat_kickoff:{shown_as}", inputs) as root,
        ):
            tag_session(
                root, _session_id(config), getattr(group_context, "group_email", None)
            )
            show_in_list(root, asked=question)
            try:
                set_trace_attributes(root, flow_config, logger, run_name=shown_as)
            except Exception:  # noqa: BLE001 — tracing is best-effort
                logger.debug("[light_agent] trace attributes skipped", exc_info=True)
            with steps_traced(execution_id, root):
                result = await _do()
            try:
                outputs = extract_trace_outputs(result, logger)
                if outputs and root is not None and hasattr(root, "set_outputs"):
                    root.set_outputs(outputs)
                show_in_list(root, answered=str(getattr(result, "raw", None) or ""))
            except Exception:  # noqa: BLE001 — tracing is best-effort
                logger.debug("[light_agent] trace outputs skipped", exc_info=True)
            return result
    finally:
        await link_run_to_trace(execution_id, root)
