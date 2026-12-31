"""What a trace says of itself in MLflow's list: its conversation, name, question
and answer. Shared by native and event-exported traces."""

import ast
import logging
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)


def session_id_from(
    config: Mapping[str, Any], inputs: Optional[Mapping[str, Any]] = None
) -> Optional[str]:
    value = config.get("session_id") or (inputs or {}).get("session_id")
    value = value or (config.get("inputs") or {}).get("session_id")
    return value if isinstance(value, str) and value.strip() else None


def tag_session(
    span: Any, session_id: Optional[str], user: Optional[str] = None
) -> None:
    """Update trace metadata while the trace is live, before either exporter flushes.

    The client API used by the event exporter does not activate its root span.
    Bind it temporarily; the context manager restores the caller's active trace.
    """
    if span is None or not session_id:
        return
    try:
        import mlflow
        from mlflow.tracing.provider import safe_set_span_in_context

        metadata = {"mlflow.trace.session": str(session_id)}
        if user:
            metadata["mlflow.trace.user"] = str(user)
        with safe_set_span_in_context(span):
            mlflow.update_current_trace(metadata=metadata)
    except Exception:
        logger.warning(
            "Could not associate the MLflow trace with its session", exc_info=True
        )


#: What the list keeps of a text (MLflow's own limit on a server of one's own).
_LISTED_TEXT = 1000


def in_one_line(text: str, longest: int = _LISTED_TEXT) -> str:
    """``text`` as the list shows it: on one line, with an ellipsis when cut."""
    line = " ".join(text.split())
    return line if len(line) <= longest else line[: longest - 1].rstrip() + "…"


def show_in_list(
    span: object, *, asked: Optional[str] = None, answered: Optional[str] = None
) -> None:
    """Show the question and the answer of a live trace in MLflow's list, which
    otherwise shows the start of whatever its root span was given."""
    if not (asked or answered):
        return
    try:
        import mlflow
        from mlflow.entities import Span
        from mlflow.tracing.provider import safe_set_span_in_context

        if not isinstance(span, Span):
            return
        with safe_set_span_in_context(span):
            mlflow.update_current_trace(
                request_preview=in_one_line(asked) if asked else None,
                response_preview=in_one_line(answered) if answered else None,
            )
    except Exception:
        logger.warning("Could not describe the MLflow trace", exc_info=True)


#: What Kasal adds to a run's inputs. Nobody asked it.
_BOOKKEEPING_INPUTS = frozenset(
    {
        "chat_user_message_id",
        "correlation_id",
        "execution_effort",
        "execution_id",
        "flow_id",
        "job_id",
        "reasoning_config",
        "resolved_effort",
        "run_name",
        "session_id",
        "trigger_hops",
    }
)


def asked_inputs(inputs: object) -> Optional[str]:
    """The inputs somebody gave a run, as text; None when there are none.

    ``inputs`` is a mapping or the text of one, as events carry it. A text that is
    not the text of a mapping is what was asked.
    """
    if isinstance(inputs, str):
        try:
            parsed = ast.literal_eval(inputs)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return inputs or None
        if not isinstance(parsed, dict):
            return None if parsed is None else inputs
        inputs = parsed
    if not isinstance(inputs, Mapping):
        return None
    given = {k: v for k, v in inputs.items() if k not in _BOOKKEEPING_INPUTS}
    return str(given) if given else None


def trace_run_name(
    config: Mapping[str, object],
    inputs: Optional[Mapping[str, object]] = None,
    execution_id: Optional[str] = None,
) -> str:
    """Resolve a human-meaningful run name for the MLflow root span.

    Mirrors the ``execution_name`` precedence in crew_preparation.py so the
    trace root span matches the run name shown elsewhere, and falls back to the
    execution id so the span is never an opaque ``"Unnamed"`` when any
    identifier is available. ``run_name`` is frequently nested under
    ``inputs`` rather than at the top level, which is why the previous
    ``config.get("run_name")`` alone produced ``crew_kickoff:Unnamed``.
    """
    nested = config.get("inputs")
    config_inputs = nested if isinstance(nested, dict) else {}
    arg_inputs = inputs if isinstance(inputs, dict) else {}
    for candidate in (
        config.get("run_name"),
        arg_inputs.get("run_name"),
        config_inputs.get("run_name"),
        config.get("crew_name"),
        config.get("name"),
        config.get("execution_id"),
        execution_id,
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return "Unnamed"
