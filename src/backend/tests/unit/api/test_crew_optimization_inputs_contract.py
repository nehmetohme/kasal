"""A crew's input values for prompt optimization, over HTTP and on a real database."""

import uuid

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from src.api.prompt_optimization_router import router
from src.dependencies.providers import get_group_context, get_smart_db_session
from src.models.agent import Agent
from src.models.all_models import Base
from src.models.crew import Crew
from src.models.task import Task
from src.utils.user_context import GroupContext
from tests.unit.api.conftest import register_exception_handlers

CREW_ID = "aaaaaaaa-2222-4000-8000-00000000000a"
AGENT_ID = "aaaaaaaa-0000-4000-8000-00000000000a"
TASK_ID = "aaaaaaaa-1111-4000-8000-00000000000a"
NEEDED = f"/prompt-optimization/crew-inputs/{CREW_ID}"
START = "/prompt-optimization/optimize-crew"


@pytest_asyncio.fixture
async def client():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        session.add(
            Agent(
                id=AGENT_ID,
                name="Writer",
                role="Writer",
                goal="Write in {style}",
                backstory="b",
                llm="m",
                tools=[],
                group_id="g1",
            )
        )
        session.add(
            Task(
                id=TASK_ID,
                name="Write",
                description="Write about {topic}",
                expected_output="A post",
                agent_id=AGENT_ID,
                tools=[],
                group_id="g1",
            )
        )
        session.add(
            Crew(
                id=uuid.UUID(CREW_ID),
                name="Posts",
                agent_ids=[AGENT_ID],
                task_ids=[TASK_ID],
                group_id="g1",
            )
        )
        await session.commit()

    async def session():
        async with sessions() as opened:
            yield opened
            await opened.commit()

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    app.dependency_overrides[get_smart_db_session] = session

    def acting_as(role, group_id="g1"):
        app.dependency_overrides[get_group_context] = lambda: GroupContext(
            group_ids=[group_id], group_email="me@example.com", user_role=role
        )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as opened:
        opened.acting_as = acting_as
        acting_as("editor")
        yield opened
    await engine.dispose()


async def test_it_lists_the_values_a_crew_needs(client):
    answer = await client.get(NEEDED)

    assert answer.status_code == 200
    assert answer.json() == {"inputs": ["style", "topic"]}


async def test_another_teamspace_is_told_the_crew_does_not_exist(client):
    client.acting_as("admin", "g2")

    answer = await client.get(NEEDED)

    assert answer.status_code == 404
    assert "topic" not in answer.text


async def test_an_id_that_is_not_one_is_not_found(client):
    answer = await client.get("/prompt-optimization/crew-inputs/nonsense")

    assert answer.status_code == 404


async def test_starting_without_the_values_is_refused_by_name(client):
    answer = await client.post(
        START, json={"crew_id": CREW_ID, "inputs": {"style": "haiku"}}
    )

    assert answer.status_code == 400
    assert "topic" in answer.json()["detail"]
    assert "style" not in answer.json()["detail"]


@pytest.mark.parametrize("inputs", ["tides", ["tides"]])
async def test_the_values_must_be_named(client, inputs):
    answer = await client.post(START, json={"crew_id": CREW_ID, "inputs": inputs})

    assert answer.status_code == 422


async def test_an_operator_cannot_start_an_optimization(client):
    client.acting_as("operator")

    answer = await client.post(
        START, json={"crew_id": CREW_ID, "inputs": {"style": "a", "topic": "b"}}
    )

    assert answer.status_code == 403
