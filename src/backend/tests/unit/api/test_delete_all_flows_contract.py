"""The contract of ``DELETE /flows``, over HTTP and on a real database.

It deletes every flow of the workspace or none. It used to answer "All flows
deleted successfully" whatever happened to them.
"""

import uuid

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import src.models  # noqa: F401  registers every table on Base.metadata
from src.api.flows_router import router
from src.dependencies.providers import get_group_context, get_smart_db_session
from src.models.base import Base
from src.models.crew_publication import CrewPublication
from src.models.execution_history import ExecutionHistory
from src.models.flow import Flow
from src.utils.user_context import GroupContext
from tests.unit.api.conftest import register_exception_handlers


class Workspace:
    """A database with flows in it, and the API in front of it."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def add(self, *names: str, group_id: str = "team") -> None:
        async with self.sessions() as session:
            for name in names:
                flow_id = uuid.uuid4()
                session.add(Flow(id=flow_id, name=name, group_id=group_id))
                session.add(
                    ExecutionHistory(
                        job_id=f"run-of-{name}",
                        flow_id=flow_id,
                        execution_type="flow",
                        status="COMPLETED",
                        run_name=name,
                    )
                )
                session.add(
                    CrewPublication(
                        entity_type="flow",
                        entity_id=str(flow_id),
                        external_name=name,
                        description="d",
                        protocols=["mcp"],
                        group_id=group_id,
                    )
                )
            await session.commit()

    async def make_undeletable(self, name: str) -> None:
        async with self.sessions() as session:
            await session.execute(
                text(
                    f"CREATE TRIGGER keep BEFORE DELETE ON flows WHEN OLD.name = '{name}' "
                    "BEGIN SELECT RAISE(ABORT, 'secret database detail'); END"
                )
            )
            await session.commit()

    async def names(self, column) -> set[str]:
        async with self.sessions() as session:
            return set((await session.execute(select(column))).scalars())

    async def delete_all(self, role: str = "admin") -> httpx.Response:
        async def session():
            async with self.sessions() as opened:
                try:
                    yield opened
                    await opened.commit()
                except Exception:
                    await opened.rollback()
                    raise

        app = FastAPI()
        register_exception_handlers(app)
        app.include_router(router)
        app.dependency_overrides[get_smart_db_session] = session
        app.dependency_overrides[get_group_context] = lambda: GroupContext(
            group_ids=["team"], group_email="me@example.com", user_role=role
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.delete("/flows")


@pytest_asyncio.fixture
async def workspace():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield Workspace(async_sessionmaker(engine, expire_on_commit=False))
    await engine.dispose()


async def test_every_flow_of_the_workspace_goes_and_the_answer_counts_them(workspace):
    await workspace.add("one", "two", "three")
    await workspace.add("theirs", group_id="another-team")

    answer = await workspace.delete_all()

    assert (answer.status_code, answer.json()) == (200, {"deleted": 3})
    assert await workspace.names(Flow.name) == {"theirs"}
    assert await workspace.names(CrewPublication.external_name) == {"theirs"}


async def test_the_runs_stay_in_the_history(workspace):
    await workspace.add("one", "two")

    await workspace.delete_all()

    assert await workspace.names(ExecutionHistory.run_name) == {"one", "two"}


@pytest.mark.parametrize("stuck", ["one", "two", "three"])
async def test_one_flow_that_cannot_go_keeps_them_all_and_is_named(workspace, stuck):
    everything = {"one", "two", "three"}
    await workspace.add("one", "two", "three")
    await workspace.make_undeletable(stuck)

    answer = await workspace.delete_all()

    assert answer.status_code == 500
    assert f"'{stuck}'" in answer.json()["detail"]
    assert "secret database detail" not in answer.text
    assert await workspace.names(Flow.name) == everything
    assert await workspace.names(CrewPublication.external_name) == everything


async def test_a_workspace_without_flows_answers_zero(workspace):
    answer = await workspace.delete_all()

    assert (answer.status_code, answer.json()) == (200, {"deleted": 0})


@pytest.mark.parametrize("role", ["editor", "operator"])
async def test_only_an_admin_may(workspace, role):
    await workspace.add("one")

    answer = await workspace.delete_all(role)

    assert answer.status_code == 403
    assert await workspace.names(Flow.name) == {"one"}
