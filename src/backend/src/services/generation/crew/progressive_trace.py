"""The MLflow root trace around one streamed crew generation.

Both steps are best-effort: a generation never fails because it could not be
traced. Neither MLflow helper raises once imported — ``start_root_trace`` is a
context manager whose body runs only on entry, and ``set_root_span_outputs``
swallows its own errors — so the one failure to absorb here is MLflow's tracing
module not importing at all.
"""

import logging
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

from src.schemas.crew import CrewStreamingRequest
from src.utils.user_context import GroupContext

logger = logging.getLogger(__name__)


@contextmanager
def trace_context(
    request: CrewStreamingRequest,
    mlflow_enabled: bool,
    group_context: Optional[GroupContext] = None,
) -> Iterator[object]:
    """The root trace span for the generation, or None when tracing is off."""
    if not mlflow_enabled:
        yield None
        return
    try:
        from src.services.mlflow.session import show_in_list, tag_session
        from src.services.mlflow.tracing import start_root_trace

        trace = start_root_trace(
            "crew_generation",
            inputs={"prompt": request.prompt, "model": request.model or "default"},
        )
    except ImportError as exc:
        logger.debug("Crew generation is not traced: %s", exc)
        yield None
        return
    with trace as root:
        # Inside a builder turn this is a step of that turn, which says these itself.
        if getattr(root, "parent_id", None) is None:
            user = getattr(group_context, "group_email", None)
            tag_session(root, request.session_id, user)
            show_in_list(root, asked=request.original_prompt or request.prompt)
        yield root


def set_trace_outputs(root_span: object, data: Dict[str, object]) -> None:
    """Populate the trace response, which otherwise shows null."""
    try:
        from src.services.mlflow.mlflow_parent_setup import set_root_span_outputs
    except ImportError as exc:
        logger.debug("Could not set the root span outputs: %s", exc)
        return
    set_root_span_outputs(root_span, data)
