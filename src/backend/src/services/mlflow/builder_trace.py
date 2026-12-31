"""An MLflow trace for a builder turn, alongside its durable activity trace."""

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from src.services.mlflow.mlflow_parent_setup import configure_parent_mlflow_tracing
from src.services.mlflow.session import tag_session
from src.services.mlflow.trace_link import link_run_to_trace
from src.services.mlflow.tracing import start_root_trace


@asynccontextmanager
async def builder_mlflow_trace(
    session: Any, mode: str, request: Any, group_context: Any, job_id: str
) -> AsyncIterator[Any]:
    enabled = await configure_parent_mlflow_tracing(
        session, group_context, label="Builder"
    )
    if not enabled:
        yield None
        return
    inputs = {
        "prompt": request.prompt if mode == "flow" else request.message,
        "model": request.model,
        "session_id": request.session_id,
        "job_id": job_id,
    }
    with start_root_trace(f"{mode}_plan", inputs) as span:
        tag_session(
            span, request.session_id, getattr(group_context, "group_email", None)
        )
        try:
            yield span
        finally:
            await link_run_to_trace(job_id, span, session)
