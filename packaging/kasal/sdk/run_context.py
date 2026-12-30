"""What every run of one command shares, for the modules that carry a run out.

``runner`` builds one ``RunContext`` per command (and one per model from it) and
hands it to ``run_start`` and ``run_finish``. ``Refused`` is how a step before
the start declines a run, and ``needles`` is the form in which credentials are
looked for in a text.
"""

import asyncio
import dataclasses
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Sequence

from kasal.sdk.client import KasalClient
from kasal.sdk.models import ModelResolver, model_settings
from kasal.sdk.outcomes import RunOutcome
from kasal.sdk.secrets import Resolver
from kasal.sdk.settings import ModelSpec, Settings

__all__ = ["Emit", "Refused", "RunContext", "needles"]

Emit = Callable[[str], None]


@dataclass(frozen=True)
class RunContext:
    """What every run of one invocation shares."""

    settings: Settings
    client: KasalClient
    resolver: Resolver
    emit: Emit
    replace: bool
    trust: bool
    enable_tools: bool
    # Credentials of the invocation itself, scrubbed from every text like a
    # run's own: Databricks credentials found in the environment, and the
    # sign-in used to reach Kasal. The second is a list that grows: a deployed
    # server's bearer token is only known once a request carried it.
    ambient: tuple[str, ...]
    sign_in: Sequence[str]
    # One run at a time looks at the server and imports its crews; the runs
    # themselves go side by side.
    preparing: asyncio.Lock
    # The model this context runs for; empty for a plain run.
    model: str = ""
    # Told about a run this command stopped waiting for (Ctrl-C, SIGTERM): its
    # files of the last command are gone, so its row of the summary must not
    # keep saying what they were.
    interrupted: Callable[[RunOutcome], Awaitable[None]] | None = None
    # The crews and flows this command saved itself, as (kind, name): a crew and a
    # flow may share a name, and each is a different row on the server. Recorded
    # only after an import that succeeded, and only when the existence check ran
    # (not with --replace, which replaces everything anyway). A later run of the
    # command may reuse or replace them; one saved before the command needs --replace.
    saved_here: set[tuple[str, str]] = field(default_factory=set)

    @property
    def remote(self) -> bool:
        return bool(self.settings.server.url)

    def for_model(self, model: ModelSpec) -> "RunContext":
        """This context with the model's variables, hand-offs and name."""
        settings = model_settings(self.settings, model)
        return dataclasses.replace(
            self,
            settings=settings,
            resolver=ModelResolver(self.resolver, settings, model.name),
            model=model.name,
        )

    @property
    def secrets(self) -> tuple[str, ...]:
        return needles((*self.ambient, *self.sign_in))


class Refused(Exception):
    """This command declines to start the run; the text says what to pass."""


def needles(values: Sequence[str]) -> tuple[str, ...]:
    """Each credential once, as given and without surrounding blanks.

    A value read from an environment variable or a file often ends in a
    newline, and what a server echoes is the stripped form.
    """
    both = [form for value in values if value for form in (value, value.strip())]
    return tuple(dict.fromkeys(form for form in both if form))
