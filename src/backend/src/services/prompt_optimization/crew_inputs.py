"""The saved crew a prompt optimization works on, and the values it needs.

A crew's text may hold ``{placeholders}`` that a run's inputs fill in. The test
runs of an optimization get those values from the user, and a crew that needs one
nobody gave is refused: its test runs would work on the literal ``{topic}`` and
the scores would say nothing about the crew.
"""

import uuid
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from src.models.agent import Agent
from src.models.crew import Crew
from src.models.task import Task
from src.services.catalog.crew_run_config import (
    ENGINE_INPUT_KEYS,
    refuse_engine_inputs,
)
from src.services.execution.runtime.placeholders import placeholder_names
from src.utils.user_context import GroupContext


@dataclass(frozen=True)
class SavedCrew:
    """A crew with the agents and tasks its workspace can read."""

    crew: Crew
    agents: List[Agent]
    tasks: List[Task]

    def needed_inputs(self) -> List[str]:
        """The values a run of this crew fills in, in the order they appear.

        A name the engine keeps for itself is left out: nobody can give it.
        """
        texts: List[object] = []
        for agent in self.agents:
            texts += [agent.role, agent.goal, agent.backstory, *_tool_settings(agent)]
        for task in self.tasks:
            texts += [task.description, task.expected_output, *_tool_settings(task)]
        return [
            name for name in placeholder_names(*texts) if name not in ENGINE_INPUT_KEYS
        ]

    def checked_inputs(self, inputs: Mapping[str, object]) -> Dict[str, object]:
        """``inputs``, when they hold every value the crew needs.

        Raises:
            EngineInputsRefused: ``inputs`` names an engine setting.
            ValueError: a value is missing or blank; the message names them all.
        """
        refuse_engine_inputs(inputs)
        missing = [name for name in self.needed_inputs() if _is_blank(inputs.get(name))]
        if missing:
            raise ValueError(
                f"Crew '{self.crew.name}' needs a value for: {', '.join(missing)}"
            )
        return dict(inputs)


def _tool_settings(entity: object) -> List[object]:
    """The values in an agent's or a task's tool settings."""
    configs = getattr(entity, "tool_configs", None)
    if not isinstance(configs, dict):
        return []
    return [
        value
        for config in configs.values()
        if isinstance(config, dict)
        for value in config.values()
    ]


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


async def load_saved_crew(
    session: AsyncSession, crew_id: str, group_context: Optional[GroupContext]
) -> SavedCrew:
    """The crew with its agents and tasks, read through the services owning them.

    Raises:
        ValueError: no such crew in the caller's workspace, or it has no agents
            or no tasks.
    """
    from src.services.catalog.agents import AgentService
    from src.services.catalog.crews import CrewService
    from src.services.catalog.tasks import TaskService

    # The crews PK is a UUID column — normalize the string id and treat any
    # malformed value the same as not-found (clean 400, not a 500).
    try:
        crew_key = uuid.UUID(str(crew_id))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Crew '{crew_id}' not found") from exc
    # get_by_group takes a GroupContext, so the group check lives in the owning
    # service rather than here; the agents' and tasks' checks match it.
    crew = await CrewService(session).get_by_group(crew_key, group_context)
    if crew is None:
        raise ValueError(f"Crew '{crew_id}' not found")

    agent_service = AgentService(session)
    task_service = TaskService(session)
    agents = [
        await agent_service.get_with_group_check(i, group_context)
        for i in (crew.agent_ids or [])
    ]
    tasks = [
        await task_service.get_with_group_check(i, group_context)
        for i in (crew.task_ids or [])
    ]
    saved = SavedCrew(crew, [a for a in agents if a], [t for t in tasks if t])
    if not saved.agents or not saved.tasks:
        raise ValueError("Crew has no agent/task records to optimize")
    return saved
