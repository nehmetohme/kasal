"""What happens to a run once it is started: wait, write its output, say how it ended.

``finish_run`` waits for the run and decides whether it succeeded (the rule is
in ``runner``). Its files replace the last good output only then; otherwise they
are kept under ``.failed/`` (``kasal.sdk.staging``). A command that is
interrupted asks the server to stop the run first.
"""

import asyncio
from pathlib import Path
from typing import Any, Mapping, Sequence

from kasal.sdk.artifacts import OutputError, write_run_outputs
from kasal.sdk.dashboard_chain import DASHBOARD_STEPS
from kasal.sdk.dashboard_files import dashboard_info, step_failures
from kasal.sdk.definitions import Definition, required_tool_ids
from kasal.sdk.errors import ApprovalRequired, KasalError
from kasal.sdk.fanout import label
from kasal.sdk.outcomes import (
    COMPLETED,
    ERROR,
    FAILED,
    TIMED_OUT,
    WAITING_FOR_APPROVAL,
    RunOutcome,
    run_metrics,
)
from kasal.sdk.readback import log_hint, read_run, why_not_done
from kasal.sdk.redaction import scrub
from kasal.sdk.run_context import RunContext, needles
from kasal.sdk.settings import RunSpec
from kasal.sdk.staging import (
    FAILED_FOLDER,
    keep_failed,
    prepare_staging,
    publish,
    rebased,
)
from kasal.sdk.tool_calls import no_tool_call
from kasal.sdk.tool_errors import trace_tool_answers
from kasal.sdk.transport import TransportError

__all__ = ["STOPPED", "finish_run"]

_POLL_SECONDS = 2.0
# Extra time the client waits past a run's limit, see finish_run.
_WAIT_GRACE_SECONDS = 300.0
# How a run is recorded that this command asked the server to stop.
STOPPED = "STOPPED"


async def finish_run(
    context: RunContext,
    spec: RunSpec,
    definition: Definition,
    execution_id: str,
    folder: Path,
    own: Sequence[str],
    crews: Sequence[Definition] = (),
) -> RunOutcome:
    """Wait for the run, write its output, and say how it ended.

    The output is first written to the folder's staging area; it replaces the
    last good output only when the run succeeded, else it is kept under
    ``.failed/`` and the last good output stays (``_settle``).
    """
    emit, client = context.emit, context.client
    name = label(spec.name, context.model)
    seen: list[str] = []

    def on_status(status: str) -> None:
        if not seen or seen[-1] != status:
            seen.append(status)
            emit(f"{name}: {status}")

    record: dict[str, Any] = {}
    status = ERROR
    error: str | None = None
    try:
        record = await client.wait(
            execution_id,
            poll_seconds=_POLL_SECONDS,
            # Longer than the server's own limit: the queue and the build come
            # before the server's clock starts, and the server's timeout message
            # (not this command's) should be what reaches the user.
            timeout_seconds=spec.timeout_minutes * 60.0 + _WAIT_GRACE_SECONDS,
            auto_approve=spec.auto_approve,
            on_status=on_status,
        )
        status = str(record.get("status") or ERROR).upper()
        if status != COMPLETED:
            error = str(record.get("error") or "the run did not complete")
    except asyncio.CancelledError:
        outcome = await _stop_on_interrupt(context, spec, execution_id)
        if context.interrupted is not None:
            await context.interrupted(outcome)
        raise
    except ApprovalRequired:
        # The run is left as it is: on a deployed server it can be approved there.
        status = WAITING_FOR_APPROVAL
        error = "the flow reached an approval gate — " + (
            "approve it in the UI, or set auto_approve: true for this run"
            if context.remote
            else "set auto_approve: true for this run to pass gates unattended "
            "(an in-process run ends with this command)"
        )
    except (TimeoutError, asyncio.TimeoutError) as late:
        # The client asked the server to stop the run and says what came of it.
        status = TIMED_OUT
        detail = str(late).strip()
        error = (
            f"not finished after {spec.timeout_minutes} minutes"
            + (f" ({detail})" if detail else "")
            + " — raise timeout_minutes for this run"
        )
    except (KasalError, TransportError) as failure:
        error = f"lost contact with the run: {failure}"

    # The sign-in can have been renewed while waiting: read the list now.
    secrets = needles((*context.secrets, *own))
    # What this command could not read or write (ERROR), and what the run's own
    # tools reported (FAILED): either way a completed run is not a done one.
    own_failures: list[str] = []
    tool_failures: list[str] = []
    metrics = None
    answers: Sequence[Mapping[str, Any]] = ()
    flagged: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    staging: Path | None = None
    written: tuple[Path, ...] = ()
    read = await read_run(client, execution_id, record)
    if read.failure:
        own_failures.append(read.failure)
    if read.record:
        answers = trace_tool_answers(read.traces)[0]
        metrics = run_metrics(read.record.get("result"), answers)
        try:
            staging = await asyncio.to_thread(
                prepare_staging, folder, context.settings.output_dir
            )
            result = await asyncio.to_thread(
                write_run_outputs,
                staging,
                execution=read.record,
                history=read.history,
                traces=read.traces,
                secrets=secrets,
            )
        except OutputError as refused:
            own_failures.append(f"the output was not written: {refused}")
        else:
            written = result.files
            silent, uncalled = no_tool_call(definition, crews, read.traces)
            flagged = ((*result.tool_warnings, *silent), result.degraded)
            for warning in flagged[0]:
                emit(f"warning: {name}: {warning}")
            if result.tool_errors or result.skipped or result.degraded:
                tool_failures.append(why_not_done(result))
            elif uncalled and status == COMPLETED:
                tool_failures.append(uncalled)
            elif spec.name in DASHBOARD_STEPS and status == COMPLETED:
                tool_failures += step_failures(
                    required_tool_ids(definition),
                    [path.name for path in written],
                    read.record.get("result"),
                )
    if status == COMPLETED and (own_failures or tool_failures):
        status = ERROR if own_failures else FAILED
    if status == COMPLETED and staging is None:
        status = ERROR
        own_failures.append("nothing was written for the run")
    files, settle_failure = _settle(
        staging,
        written,
        folder,
        context.settings.output_dir,
        succeeded=status == COMPLETED,
    )
    if settle_failure is not None:
        own_failures.append(settle_failure)
        status = ERROR
    problems = tool_failures + own_failures
    if problems:
        error = "; ".join(([error] if error else []) + problems)
    dashboard = None
    if read.record:
        dashboard = dashboard_info(read.record.get("result"), answers, files)
    if error is not None:
        error = str(scrub(error, secrets)) + log_hint(context.settings, definition)
        emit(f"{name}: {status} — {error}")
    else:
        emit(f"{name}: {status} — {len(files)} file(s) in {folder}")
    if status != COMPLETED:
        failed = folder / FAILED_FOLDER
        emit(
            f"{name}: {folder} keeps the outputs of its last successful run, if any"
            + (f"; this run's files are in {failed}" if files else "")
        )
    if dashboard is not None:
        emit(f"{name}: {dashboard.line()}")
    return RunOutcome(
        spec.name,
        execution_id,
        status,
        error,
        files,
        metrics=metrics,
        warnings=flagged[0],
        degraded=flagged[1],
        dashboard=dashboard,
    )


def _settle(
    staging: Path | None,
    written: Sequence[Path],
    folder: Path,
    root: Path,
    *,
    succeeded: bool,
) -> tuple[tuple[Path, ...], str | None]:
    """Make a run's files the outputs of its folder when it succeeded, else keep
    them under ``<folder>/.failed/`` and leave the last good outputs in place.

    Returns where the files are now, and what could not be done with them (an
    ``OutputError`` text; the files then stay in staging or in ``.failed/``).
    """
    failures: list[str] = []
    if succeeded and staging is not None:
        try:
            publish(staging, folder, root)
        except OutputError as refused:
            failures.append(f"the output was not written: {refused}")
        else:
            return rebased(written, staging, folder), None
    try:
        target = keep_failed(staging, folder)
    except OutputError as refused:
        return (), "; ".join([*failures, str(refused)])
    files = rebased(written, staging, target) if staging is not None else ()
    return files, ("; ".join(failures) if failures else None)


async def _stop_on_interrupt(
    context: RunContext, spec: RunSpec, execution_id: str
) -> RunOutcome:
    """Ask the server to stop the run this command will no longer wait for.

    Returns how the run was left, for the summary of a model list. Nothing was
    written for the run: the outputs of the last successful run stay in place.
    """
    name = label(spec.name, context.model)
    context.emit(f"{name}: interrupted — asking Kasal to stop {execution_id}")

    def left(status: str, error: str) -> RunOutcome:
        return RunOutcome(
            spec.name, execution_id, status, error, (), model=context.model
        )

    try:
        answer = await context.client.stop(execution_id)
    except (KasalError, TransportError, OSError):
        context.emit(
            f"{name}: the stop request did not get through; if the run is on "
            f"a server, stop {execution_id} there"
        )
        return left(
            ERROR,
            "the command was interrupted and the stop request did not get "
            "through — the run may still be running; no output was written",
        )
    state = answer.get("status") if isinstance(answer, Mapping) else None
    context.emit(
        f"{name}: stop requested" + (f" (the run is {state})" if state else "")
    )
    return left(
        STOPPED,
        "the command was interrupted (Ctrl-C or SIGTERM) and the run was asked "
        "to stop; no output was written",
    )
