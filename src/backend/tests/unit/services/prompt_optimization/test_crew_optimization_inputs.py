"""Input values for a crew's prompt optimization.

Every test run of the crew uses the values given. A crew that needs a value
nobody gave is refused before anything is run or saved, and a rewrite that
changes which values the crew takes is never tried.
"""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.core.exceptions import BadRequestError
from src.models.agent import Agent
from src.models.crew import Crew
from src.models.task import Task
from src.schemas.prompt_optimization import CrewOptimizationRequest
from src.services.prompt_optimization import run_state
from src.services.prompt_optimization import service as svc_module
from src.services.prompt_optimization.gepa import candidate_run, crew_prompts
from src.services.prompt_optimization.gepa.crew_job import CrewOptimizationJob
from src.services.prompt_optimization.service import PromptOptimizationService
from src.utils.user_context import GroupContext
from tests.unit.services.prompt_optimization.service.support import (
    CrewOptimizationHarness,
    crew_fixture,
)

CREW_ID = uuid.UUID("aaaaaaaa-2222-4000-8000-00000000000a")
AGENT_ID = "aaaaaaaa-0000-4000-8000-00000000000a"
TASK_ID = "aaaaaaaa-1111-4000-8000-00000000000a"
MINE = GroupContext(group_ids=["ws-a"], group_email="a@example.com")
THEIRS = GroupContext(group_ids=["ws-b"], group_email="b@example.com")


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        for model in (Agent, Task, Crew):
            await connection.run_sync(lambda sync, m=model: m.__table__.create(sync))
    async with async_sessionmaker(engine, expire_on_commit=False)() as opened:
        yield opened
    await engine.dispose()


async def _save_crew(session, *, agent=None, task=None):
    """One crew in ``ws-a``, with these fields on its agent and its task."""
    agent_fields = {"role": "Writer", "goal": "Write", "backstory": "b", "llm": "m"}
    task_fields = {"description": "Write a post", "expected_output": "A post"}
    session.add(
        Agent(
            id=AGENT_ID,
            name="Writer",
            group_id="ws-a",
            tools=[],
            **{**agent_fields, **(agent or {})},
        )
    )
    session.add(
        Task(
            id=TASK_ID,
            name="Write",
            agent_id=AGENT_ID,
            group_id="ws-a",
            tools=[],
            **{**task_fields, **(task or {})},
        )
    )
    session.add(
        Crew(
            id=CREW_ID,
            name="Posts",
            group_id="ws-a",
            agent_ids=[AGENT_ID],
            task_ids=[TASK_ID],
        )
    )
    await session.commit()


@pytest.fixture
def service(session):
    """The real service on that database, stopping where a run would start."""
    made = PromptOptimizationService(session)
    made._rubric_with_feedback = AsyncMock(side_effect=lambda rubric, *_: rubric)
    made._prepare_run_labels = AsyncMock(
        return_value=SimpleNamespace(
            feedback_count=0,
            judge_ids=[],
            expectations={},
            human_requirements=None,
            skipped=[],
        )
    )
    made._resolve_registry = AsyncMock(return_value=("databricks-uc", "c.s.p"))
    made._resolve_crew_traces_experiment = AsyncMock(return_value="exp")
    made._record_run = AsyncMock()
    made._run_optimization = AsyncMock()
    with (
        patch.dict(run_state._RUNS, clear=True),
        patch.object(svc_module, "resolve_run_judge", AsyncMock(return_value=("j", 1))),
    ):
        yield made


async def _start(service, inputs=None, group=MINE):
    given = {} if inputs is None else {"inputs": inputs}
    request = CrewOptimizationRequest(crew_id=str(CREW_ID), **given)
    await service.start_crew_optimization(request, group)
    return service._run_optimization.call_args.kwargs


def _nothing_happened(service):
    service._prepare_run_labels.assert_not_awaited()  # it saves the labels
    service._record_run.assert_not_awaited()
    service._run_optimization.assert_not_called()
    return not run_state._RUNS


# ------------------------------------------------------------------ starting


async def test_the_values_given_reach_the_optimization(session, service):
    await _save_crew(session, task={"description": "Write about {topic}"})

    started = await _start(service, {"topic": "tides"})

    assert started["inputs"] == {"topic": "tides"}


async def test_the_prompts_being_improved_keep_their_placeholders(session, service):
    await _save_crew(session, task={"description": "Write about {topic}"})

    started = await _start(service, {"topic": "tides"})

    assert "Write about {topic}" in started["baseline_doc"]
    assert started["tasks_yaml"]["Write"]["description"] == "Write about {topic}"


async def test_missing_values_are_all_named_and_nothing_is_started(session, service):
    await _save_crew(
        session,
        agent={"role": "{style} writer", "goal": "{goal}", "backstory": "{past}"},
        task={
            "description": "Write about {topic} for {my-reader}",
            "expected_output": "{words} words",
        },
    )

    with pytest.raises(ValueError) as refusal:
        await _start(service, {"topic": "tides", "goal": "g"})

    assert "style, past, my-reader, words" in str(refusal.value)
    assert _nothing_happened(service)


@pytest.mark.parametrize("blank", ["", "   ", None])
async def test_a_blank_value_counts_as_missing(session, service, blank):
    await _save_crew(session, task={"description": "Write about {topic}"})

    with pytest.raises(ValueError, match="topic"):
        await _start(service, {"topic": blank})

    assert _nothing_happened(service)


@pytest.mark.parametrize("value", [0, False])
async def test_zero_and_no_are_values(session, service, value):
    await _save_crew(session, task={"description": "Write about {topic}"})

    assert (await _start(service, {"topic": value}))["inputs"] == {"topic": value}


async def test_a_value_used_only_in_a_tools_settings_is_needed_too(session, service):
    await _save_crew(
        session, task={"tool_configs": {"Report": {"report_id": "{report}"}}}
    )

    with pytest.raises(ValueError, match="report"):
        await _start(service)


async def test_a_crew_without_placeholders_starts_without_values(session, service):
    await _save_crew(session)

    assert (await _start(service))["inputs"] == {}


async def test_an_engine_setting_is_refused_as_in_a_normal_run(session, service):
    await _save_crew(session)

    with pytest.raises(BadRequestError, match="process"):
        await _start(service, {"process": "hierarchical"})

    assert _nothing_happened(service)


async def test_the_judge_is_told_the_task_with_the_values_filled_in(session, service):
    await _save_crew(
        session,
        task={
            "description": "Write about {topic} with {api_key}",
            "expected_output": "{words} words",
        },
    )

    started = await _start(
        service, {"topic": "tides", "words": 200, "api_key": "s3cret-value"}
    )

    assert "Write about tides" in started["objective"]
    assert "200 words" in started["rubric"]
    # The judge's prompt is kept in MLflow, where a run's secrets are masked.
    assert "s3cret-value" not in started["objective"] + started["rubric"]


async def test_another_teamspaces_crew_is_not_found(session, service):
    await _save_crew(session, task={"description": "Write about {topic}"})

    with pytest.raises(ValueError, match="not found") as refusal:
        await _start(service, group=THEIRS)

    assert "topic" not in str(refusal.value)


# ------------------------------------------------------- what a crew needs


async def test_the_page_can_ask_which_values_a_crew_needs(session, service):
    await _save_crew(
        session,
        agent={"goal": "Write in {style}"},
        task={
            "description": "Write about {topic} in {style}, during {process}",
            "tool_configs": {"Report": {"report_id": "{report}", "limit": 5}},
        },
    )

    needed = await service.get_crew_inputs(str(CREW_ID), MINE)

    # {process} is an engine setting: nobody can give a value for it.
    assert needed.inputs == ["style", "topic", "report"]


async def test_what_another_teamspaces_crew_needs_is_not_told(session, service):
    await _save_crew(session, task={"description": "Write about {topic}"})

    with pytest.raises(ValueError, match="not found"):
        await service.get_crew_inputs(str(CREW_ID), THEIRS)


# ------------------------------------------------------------ the test runs


async def test_a_test_run_is_started_with_the_values():
    created = AsyncMock(return_value={})

    with patch("src.services.execution.service.ExecutionService") as execution:
        execution.return_value.create_execution = created
        await asyncio.to_thread(
            candidate_run._sync_run_crew,
            asyncio.get_running_loop(),
            agents_yaml={"Writer": {"role": "r"}},
            tasks_yaml={"Write": {"description": "About {topic}"}},
            model="m",
            timeout=5,
            inputs={"topic": "tides"},
        )

    assert created.await_args.args[0].inputs == {"topic": "tides"}
    # The run says what it is: the optimization scores it, nobody else should.
    assert created.await_args.kwargs["trigger_type"] == "optimization"


class TestCandidates(CrewOptimizationHarness):
    """What happens to the rewrites, with a crew that takes ``{topic}``."""

    @pytest.fixture(autouse=True)
    def _a_crew_that_takes_a_topic(self):
        self.base = _with_topic(crew_fixture()[0])
        fixture = (self.base, *crew_fixture()[1:])
        module = "tests.unit.services.prompt_optimization.service.support"
        with (
            patch(f"{module}.crew_fixture", lambda: fixture),
            patch.dict(run_state._RUNS, clear=True),
        ):
            yield

    def _run(self, *docs):
        return self._drive(list(docs), samples_env="1", inputs={"topic": "tides"})

    def test_every_test_run_uses_the_values(self):
        rewrite = self.base.replace("Find facts", "Find good facts")

        run = self._run(self.base, rewrite)

        assert run.executions["inputs"] == [{"topic": "tides"}] * 2

    @pytest.mark.parametrize(
        "text",
        [
            "Do the research on tides",  # the value put in place of its name
            "Do the research",
            "Do the research on {topic} for {reader}",  # a value nobody is asked for
        ],
    )
    def test_a_rewrite_that_takes_other_values_is_never_run(self, text):
        rewrite = self.base.replace("Do the research on {topic}", text)
        assert rewrite != self.base

        run = self._run(self.base, rewrite)

        assert run.executions["n"] == 1
        assert run.scored[1][0] == ""

    def test_a_rewrite_may_move_a_placeholder(self):
        rewrite = self.base.replace(
            "Do the research on {topic}", "Do the research"
        ).replace("Find facts", "Find facts on {topic}")

        assert self._run(self.base, rewrite).executions["n"] == 2


def _with_topic(doc):
    changed = doc.replace("Do the research", "Do the research on {topic}")
    assert changed != doc
    return changed


def test_the_model_that_rewrites_is_told_to_keep_the_placeholders():
    rules = crew_prompts.CREW_REFLECTION_PROMPT_TEMPLATE

    assert "{placeholder}" in rules


def test_a_job_without_values_is_as_before():
    job = CrewOptimizationJob(
        loop=MagicMock(),
        baseline_doc="",
        field_keys=[],
        objective="",
        rubric="",
        agents_yaml={},
        tasks_yaml={},
        target_model="m",
        judge_model="j",
        reflection_model="r",
        max_metric_calls=4,
        execution_timeout=60,
        registry_uri="u",
        prompt_name="p",
    )

    assert job.inputs == {}
