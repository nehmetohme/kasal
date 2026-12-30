"""What happens to a run before it runs: read, check, import, start.

``runner`` calls these in order, for one run at a time: where the run writes
(``output_folder``), its definitions, what only a trusted file may do, its
values with every reference filled in, what would change the server unasked, and
then the import and the start. Everything that can refuse a run comes before
``start_run``, the first step that writes anything to the server.
"""

from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from kasal.sdk.answers import ImportedCrew
from kasal.sdk.definitions import (
    TOOL_TITLES,
    Definition,
    load_definition,
    required_tool_ids,
)
from kasal.sdk.fanout import label
from kasal.sdk.models import flow_links, for_model
from kasal.sdk.run_context import Refused, RunContext, needles
from kasal.sdk.secrets import (
    ResolutionError,
    Resolver,
    over_redaction_note,
    warns_over_redaction,
)
from kasal.sdk.settings import (
    MIN_SECRET_LENGTH,
    RUN_NAME,
    RunSpec,
    Settings,
    SettingsError,
    is_plain_value,
    is_secret_key,
    is_short_secret,
)
from kasal.sdk.validation import trust_problems

__all__ = [
    "output_folder",
    "refuse_unasked_changes",
    "refuse_untrusted",
    "resolved_values",
    "run_definitions",
    "short_notes",
    "start_run",
]


def output_folder(settings: Settings, spec: RunSpec, model: str = "") -> Path:
    """Where the run writes, checked but not touched.

    ``<output_dir>/<run>/``, and for a model ``<output_dir>/<run>/<model>/``.
    Refused when a name is not a plain folder name, or when a folder is a
    symbolic link: the files would land, and the last run's files would be
    removed, somewhere else.
    """
    run_folder = settings.output_dir / spec.name
    if run_folder.parent != settings.output_dir:
        raise SettingsError(
            f"{settings.path}: the run name {spec.name!r} is not a plain folder name"
        )
    if model and not RUN_NAME.fullmatch(model):
        # Checked when the list is loaded; again here, where the folder is made.
        raise SettingsError(
            f"{settings.path}: the model name {model!r} is not a plain folder name"
        )
    folder = run_folder / model if model else run_folder
    if folder.is_symlink() or run_folder.is_symlink():
        raise SettingsError(
            f"{folder} is, or is below, a symbolic link — output is only written "
            "into a real folder; remove the link or choose another output_dir"
        )
    if folder.exists() and not folder.is_dir():
        raise SettingsError(f"{folder} is a file — the run needs it as a folder")
    return folder


def run_definitions(
    spec: RunSpec, model: str = ""
) -> tuple[Definition, list[Definition]]:
    """The run's definition and the crews its tool settings go into.

    For a model, each under the model's own name (``models.for_model``): two
    models never share a saved crew or flow.
    """
    definition = load_definition(spec.definition)
    crews = (
        [definition]
        if definition.kind == "crew"
        else [load_definition(path) for path in spec.crews]
    )
    if not model:
        return definition, crews
    return for_model(definition, model), [for_model(crew, model) for crew in crews]


def refuse_untrusted(
    context: RunContext, spec: RunSpec, crews: Sequence[Definition]
) -> None:
    """Stop here, before a reference is read, what only a trusted file may do."""
    blocking = [
        problem.message
        for problem in trust_problems(
            spec, crews, context.resolver, trust=context.trust
        )
        if problem.blocking
    ]
    if blocking:
        raise Refused("; ".join(blocking))


def resolved_values(
    spec: RunSpec, resolver: Resolver
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], tuple[str, ...]]:
    """The run's tool settings and inputs with every reference filled in, and
    the values among them that must never be shown or written."""
    overlays = resolver.resolve(spec.tool_configs)
    inputs = resolver.resolve(spec.inputs)
    # What came from ${secret:} and ${env:} (an environment variable is where a
    # CI job keeps its credentials), plus whatever sits under a key that names
    # a credential, however it got there.
    credentials = list(_credentials({"tool_configs": overlays, "inputs": inputs}))
    short = [
        where
        for where, text in credentials
        if is_short_secret(text) and not is_plain_value(text)
    ]
    if short:
        raise ResolutionError(
            f"{', '.join(short)}: a credential shorter than {MIN_SECRET_LENGTH} "
            "characters — it could not be hidden in the output, and a value that "
            "short is almost always a mistake; write the whole value, or a "
            "${secret:NAME} reference"
        )
    values: list[str] = sorted(resolver.sensitive_values())
    values.extend(text for _, text in credentials)
    return overlays, inputs, needles(values)


def short_notes(resolver: Resolver, overlays: Any, inputs: Any) -> list[str]:
    """Warnings for the credentials of 4 to 7 characters this run uses (see ``validate``)."""
    known = resolver.sensitive_values()
    typed = [
        where
        for where, text in _credentials({"tool_configs": overlays, "inputs": inputs})
        if warns_over_redaction(text) and not is_plain_value(text) and text not in known
    ]
    labels = [*resolver.short_secrets(), *(f"{where} (typed in)" for where in typed)]
    return [over_redaction_note(label) for label in labels]


def _credentials(value: Any, where: str = "") -> Iterator[tuple[str, str]]:
    """Each text stored under a key that names a credential, with where it sits,
    however it got there (typed in, a variable, a file)."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{where}.{key}" if where else str(key)
            if isinstance(item, str) and is_secret_key(str(key)):
                yield path, item
            else:
                yield from _credentials(item, path)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _credentials(item, f"{where}[{index}]")


async def refuse_unasked_changes(
    context: RunContext, definition: Definition, crews: Sequence[Definition]
) -> None:
    """Everything that would change the server unasked, found before any write.

    All names are looked up in one go, and the tools are checked before the
    first crew is saved: a refusal halfway would leave the crews imported so far
    on the server with nothing to run them.
    """
    client = context.client
    if not context.replace:
        # What this command saved itself is not "already there": a later run may replace it.
        flow = None
        if (
            definition.kind == "flow"
            and ("flow", definition.name) not in context.saved_here
        ):
            flow = definition.name
        existing = await client.find_existing(
            crews=[
                crew.name
                for crew in crews
                if ("crew", crew.name) not in context.saved_here
            ],
            flow=flow,
        )
        if existing:
            raise Refused(
                f"{', '.join(existing)} already saved on the server — nothing "
                "was changed. Pass --replace to overwrite what is saved there "
                "under that name"
            )
    if context.remote and not context.enable_tools:
        missing = await client.missing_tools(_tool_ids(crews))
        if missing:
            raise Refused(
                "the run needs tool(s) that are not enabled on the server: "
                f"{', '.join(_tool_label(tool) for tool in missing)} — nothing "
                "was changed. Pass --enable-tools to switch them on for the "
                "whole workspace (needs an admin), or enable them in the UI"
            )


def _tool_ids(crews: Sequence[Definition]) -> list[str]:
    needed: list[str] = []
    for crew in crews:
        needed.extend(tool for tool in required_tool_ids(crew) if tool not in needed)
    return needed


def _tool_label(tool: str) -> str:
    title = TOOL_TITLES.get(str(tool))
    return f"{title!r} ({tool})" if title else str(tool)


async def start_run(
    context: RunContext,
    spec: RunSpec,
    definition: Definition,
    crews: Sequence[Definition],
    inputs: Mapping[str, Any],
) -> str:
    """Import the run's definition with its values in place and start it."""
    client, emit = context.client, context.emit
    name = label(spec.name, context.model)
    model = spec.model or context.settings.model or None
    needed = _tool_ids(crews)
    if needed:
        enabled = await client.ensure_tools(needed)
        if enabled:
            emit(f"{name}: enabled tool(s) {', '.join(enabled)} for this workspace")
    imported_crews: list[ImportedCrew] = []
    for crew in crews:
        replace = context.replace or ("crew", crew.name) in context.saved_here
        imported_crews.append(await client.import_crew(crew, replace=replace))
        if not context.replace:
            context.saved_here.add(("crew", crew.name))
        emit(f"{name}: imported crew {imported_crews[-1].name!r}")
    # The server enforces the same limit the wait below does, so the run is
    # stopped by the server when it is due, not by this command giving up.
    run_timeout = spec.timeout_minutes * 60
    if definition.kind == "crew":
        return await client.run_crew(
            imported_crews[0].crew_id,
            inputs=inputs,
            model=model,
            run_timeout_seconds=run_timeout,
        )
    # The flow file names its crews without the model.
    links = flow_links(imported_crews, context.model) if context.model else None
    replace = context.replace or ("flow", definition.name) in context.saved_here
    flow_id = await client.import_flow(
        definition, links or imported_crews, replace=replace
    )
    if not context.replace:
        context.saved_here.add(("flow", definition.name))
    emit(f"{name}: imported flow {definition.name!r}")
    return await client.run_flow(
        flow_id, inputs=inputs, model=model, run_timeout_seconds=run_timeout
    )
