"""Run the named runs of a settings file, start to finish.

A run is one crew or flow definition plus the values put into its tools. For
each run, in the order asked for:

1. resolve the run's references and merge its ``tool_configs`` into the crew;
2. refuse what must not happen unasked, BEFORE anything is written anywhere:
   a file doing what only a trusted file may, a crew or flow of the same name
   already saved on a deployed server, a tool that is not enabled there;
3. make the tools available, import the definition, start it;
4. wait for the run to end and write what it produced to a staging folder inside
   ``<output_dir>/<run name>/``;
5. only a run that succeeded (below) replaces the outputs of its folder with what
   it produced. Any other run leaves the last successful outputs in place and
   keeps its own files under ``<output_dir>/<run name>/.failed/``
   (``kasal.sdk.staging``). A run that could not start (no sign-in, an unreadable
   secret) changes nothing.

References are resolved just before each run starts, not all up front: a later
run reads a file an earlier run of the same invocation wrote
(``config_json: ${output:config/pipeline_config.json}``).

**A run succeeded when it completed AND its tools reported no error AND none of
them read its input only in part AND every file was written.** The tools answer
an error as text rather than failing the run, so "COMPLETED" alone would let a
deploy that created nothing pass as done. A tool's warnings are printed, one
``warning:`` line each, and change nothing else (``kasal.sdk.tool_flags``).

Resolved credentials exist in memory and in the request to the server. They are
never part of an event or an outcome, and the writer takes them out of every
file by value (``artifacts.scrub``); a metric view that contains one is not
written at all, and the run is reported as failed.

``validate`` (in ``kasal.sdk.validation``) is the same reading of the file
without starting anything.

**A model list** (``models:`` in the settings file, or ``run(models=...)``)
turns each run into one run per model: the same steps, with the model's
variables, its own crews on the server and its own folder,
``<output_dir>/<run>/<model>/``. ``kasal.sdk.models`` says what makes a run a
model's own, ``kasal.sdk.fanout`` in which order they start and what a failure
stops, and ``kasal.sdk.summary`` what is written at the end. There is one
runner: a plain command is the same loop with no model.

The steps are in ``kasal.sdk.run_start`` (1 to 3) and ``kasal.sdk.run_finish``
(4 and 5); this module says which runs there are, in which order they go, and
how a run that could not start is reported.
"""

import asyncio
import dataclasses
import os
import time
from typing import Sequence

from kasal.sdk.client import KasalClient
from kasal.sdk.dashboard_chain import chained
from kasal.sdk.definitions import DefinitionError, with_tool_configs
from kasal.sdk.errors import ExistsError, KasalError
from kasal.sdk.fanout import fan_out, label
from kasal.sdk.models import Plan, plan
from kasal.sdk.outcomes import (
    COMPLETED,
    ERROR,
    FAILED,
    NOT_STARTED,
    REFUSED,
    SKIPPED,
    TIMED_OUT,
    WAITING_FOR_APPROVAL,
    RunOutcome,
)
from kasal.sdk.partial_deploy import PartialDashboards
from kasal.sdk.redaction import CREDENTIAL_VARIABLES, environment_secrets, scrub
from kasal.sdk.run_context import Emit, Refused, RunContext, needles
from kasal.sdk.run_finish import finish_run
from kasal.sdk.run_start import (
    output_folder,
    refuse_unasked_changes,
    refuse_untrusted,
    resolved_values,
    run_definitions,
    short_notes,
    start_run,
)
from kasal.sdk.secrets import ResolutionError, Resolver
from kasal.sdk.session import open_client, terminate_cancels
from kasal.sdk.settings import (
    MIN_SECRET_LENGTH,
    ModelSpec,
    RunSpec,
    Settings,
    SettingsError,
    is_short_secret,
)
from kasal.sdk.summary import Summary
from kasal.sdk.transport import TransportError
from kasal.sdk.validation import Problem, select_runs, validate

__all__ = [
    "COMPLETED",
    "ERROR",
    "FAILED",
    "NOT_STARTED",
    "REFUSED",
    "SKIPPED",
    "TIMED_OUT",
    "WAITING_FOR_APPROVAL",
    "Problem",
    "RunOutcome",
    "run",
    "select_runs",
    "validate",
]


async def run(
    settings: Settings,
    names: Sequence[str],
    *,
    client: KasalClient | None = None,
    on_event: Emit | None = None,
    resolver: Resolver | None = None,
    quiet: bool = True,
    replace: bool | None = None,
    allow_hosts: Sequence[str] = (),
    trust: bool = False,
    enable_tools: bool = False,
    models: Sequence[ModelSpec] | None = None,
    keep_going: bool | None = None,
    parallel: int = 1,
    resume: bool = False,
) -> list[RunOutcome]:
    """Execute the named runs in order and stop at the first that does not succeed.

    With a model list (``models``, or ``models:`` of the settings when it is
    ``None``; an empty one is a plain command) every run is executed once per
    model, model by model, and each outcome names its model. ``keep_going``
    carries on after a failure instead of stopping; it defaults to true for a
    model list and false otherwise. ``parallel`` models run side by side, on a
    deployed server only (1 to ``models.MAX_PARALLEL``). ``resume`` does not
    run again what succeeded in the last command. A model list writes
    ``summary.json`` and ``summary.md`` into ``<output_dir>/<run>/``.

    With no ``client`` this opens Kasal itself: the deployed server of
    ``server.url``, or the app in-process on ``server.data_dir`` (no port, no
    UI). ``on_event`` receives one progress line at a time; ``quiet`` keeps the
    in-process app's own logging off the terminal.

    ``replace`` decides what happens to a crew or flow of the same name that is
    already there. In-process it defaults to true: the data folder is this
    project's own. On a deployed server it defaults to false, because the crew
    may be someone else's; the run then refuses to start and names it.
    ``allow_hosts`` names the hosts a deployed server may be on: everything
    the run sends, credentials included, goes to ``server.url``, so any host
    that is not this machine has to be listed here. ``trust`` allows what a
    file taken from someone else could misuse (see
    ``validation.trust_problems``); without it such a run is refused.
    ``enable_tools`` lets a run on a deployed server switch on, for the whole
    workspace, the tools its crews use; without it a missing tool refuses the
    run and names it. In-process the tools are always enabled: the database is
    this project's own.

    None of the four can be set in the settings file or the environment: a file
    taken from someone else must not be able to turn them on. A refused run has
    the status ``REFUSED`` and nothing was changed for it anywhere.

    Cancelling the task (Ctrl-C, or SIGTERM) asks the server to stop the run
    that is in flight before the cancellation is passed on.
    """
    if not names:
        raise SettingsError(f"{settings.path}: name at least one run to start")
    # `dashboard: true` on a deploy run: the dashboard steps follow it.
    names, unchained = chained(settings, names)
    specs = select_runs(settings, names)
    spread = plan(
        settings, models=models, keep_going=keep_going, parallel=parallel, resume=resume
    )
    emit = on_event or (lambda _line: None)
    for note in unchained:
        emit(note)
    resolver = resolver or Resolver(settings, output_dir=settings.output_dir)
    overwrite = (not settings.server.url) if replace is None else replace
    # Databricks credentials this process was started with (a service principal
    # in CI): a server or tool error can quote them like any other.
    short = [
        name
        for name in CREDENTIAL_VARIABLES
        if is_short_secret(os.environ.get(name, ""))
    ]
    if short:
        raise SettingsError(
            f"{settings.path}: {', '.join(short)} is set to a value shorter than "
            f"{MIN_SECRET_LENGTH} characters — a credential that short is almost "
            "always a mistake; unset it or set the whole value"
        )
    ambient = tuple(sorted(environment_secrets(os.environ)))

    def context(using: KasalClient, own: Sequence[str]) -> RunContext:
        return RunContext(
            settings=settings,
            client=using,
            resolver=resolver,
            emit=emit,
            replace=overwrite,
            trust=trust,
            enable_tools=enable_tools,
            ambient=ambient,
            sign_in=own,
            preparing=asyncio.Lock(),
        )

    with terminate_cancels():
        if client is not None:
            return await _run_all(context(client, ()), specs, spread)
        async with open_client(settings, emit, quiet, allow_hosts) as (opened, own):
            return await _run_all(context(opened, own), specs, spread)


async def _run_all(
    context: RunContext, specs: Sequence[RunSpec], spread: Plan
) -> list[RunOutcome]:
    """Every run of the command: once, or once per model of the list."""
    emit = context.emit
    summary = Summary(
        context.settings.output_dir,
        [spec.name for spec in specs],
        [model.name for model in spread.models],
        secrets=lambda: context.secrets,
    )
    if spread.models:
        emit(
            f"{len(spread.models)} model(s), "
            + (
                f"{spread.parallel} at a time"
                if spread.parallel > 1
                else "one at a time"
            )
            + ("" if spread.keep_going else ", stopping at the first failure")
        )
    if spread.resume:
        for note in await asyncio.to_thread(summary.carry_over):
            emit(note)
    context = dataclasses.replace(context, interrupted=summary.record)
    contexts = {model.name: context.for_model(model) for model in spread.models}

    # A deploy that created part of the views: its dashboard steps still run.
    partial = PartialDashboards(
        emit, lambda model: (contexts[model] if model else context).resolver
    )

    async def one(model: ModelSpec | None, spec: RunSpec) -> RunOutcome:
        own = context if model is None else contexts[model.name]
        return await partial.finished(await _run_one(own, spec))

    outcomes = await fan_out(specs, spread, one, summary, emit, partial.rescue)
    for problem in summary.problems:
        emit(problem)
    return outcomes


async def _run_one(context: RunContext, spec: RunSpec) -> RunOutcome:
    """One run (of one model), with how long this command spent on it."""
    started = time.monotonic()
    outcome = await _attempt(context, spec)
    return dataclasses.replace(
        outcome, model=context.model, seconds=round(time.monotonic() - started, 1)
    )


async def _attempt(context: RunContext, spec: RunSpec) -> RunOutcome:
    secrets: tuple[str, ...] = ()
    emit = context.emit
    name = label(spec.name, context.model)

    def hidden(text: str) -> str:
        return str(scrub(text, needles((*context.secrets, *secrets))))

    try:
        folder = output_folder(context.settings, spec, context.model)
        definition, crews = run_definitions(spec, context.model)
        refuse_untrusted(context, spec, crews)
        # Secret-scope reads and file reads: off the event loop.
        overlays, inputs, own = await asyncio.to_thread(
            resolved_values, spec, context.resolver
        )
        for note in short_notes(context.resolver, overlays, inputs):
            emit(f"warning: {name}: {note}")
        # Outputs read here that are older than a failed run of their folder: told, not blocked.
        for note in context.resolver.take_stale_notes():
            emit(f"warning: {note}")
        secrets = own
        crews = [with_tool_configs(crew, overlays) for crew in crews]
        async with context.preparing:
            await refuse_unasked_changes(context, definition, crews)
            execution_id = await start_run(context, spec, definition, crews, inputs)
    except (Refused, ExistsError) as refusal:
        message = hidden(_refusal_text(refusal))
        emit(f"{name}: refused — {message}")
        return RunOutcome(spec.name, "", REFUSED, message, ())
    except (
        SettingsError,
        DefinitionError,
        ResolutionError,
        KasalError,
        TransportError,
    ) as error:
        message = hidden(str(error))
        emit(f"{name}: not started — {message}")
        return RunOutcome(spec.name, "", NOT_STARTED, message, ())
    emit(f"{name}: started as {execution_id}")
    return await finish_run(
        context, spec, definition, execution_id, folder, secrets, crews
    )


def _refusal_text(refusal: BaseException) -> str:
    if isinstance(refusal, ExistsError):
        # Found only when the import ran: another client saved it meanwhile.
        return (
            f"{refusal} — it was not replaced. Pass --replace to overwrite what "
            "is saved on the server under that name"
        )
    return str(refusal)
