"""The automatic evaluation switch, over HTTP and on a real database."""

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from src.api.mlflow_router import router
from src.dependencies.providers import get_group_context, get_smart_db_session
from src.models.all_models import Base
from src.models.mlflow_config import MLflowConfig
from src.utils.user_context import GroupContext
from tests.unit.api.conftest import register_exception_handlers


@pytest_asyncio.fixture
async def client():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        # A teamspace that evaluated by hand before the switch existed.
        session.add(MLflowConfig(group_id="g1", enabled=True, evaluation_enabled=True))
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
        acting_as("admin")
        yield opened
    await engine.dispose()


async def _switch(client):
    answer = await client.get("/mlflow/settings")
    assert answer.status_code == 200
    return answer.json()["auto_evaluation_enabled"]


async def test_it_is_off_until_switched_on_and_leaves_the_other_switch_alone(client):
    assert await _switch(client) is False

    answer = await client.patch(
        "/mlflow/settings", json={"auto_evaluation_enabled": True}
    )

    assert answer.status_code == 200
    assert answer.json()["auto_evaluation_enabled"] is True
    assert answer.json()["evaluation_enabled"] is True
    assert await _switch(client) is True


async def test_another_setting_leaves_it_alone(client):
    await client.patch("/mlflow/settings", json={"auto_evaluation_enabled": True})
    await client.patch("/mlflow/settings", json={"evaluation_enabled": False})

    assert await _switch(client) is True


async def test_another_teamspace_does_not_see_it(client):
    await client.patch("/mlflow/settings", json={"auto_evaluation_enabled": True})
    client.acting_as("admin", "g2")

    assert await _switch(client) is False


@pytest.mark.parametrize("role", ["editor", "operator"])
async def test_only_a_workspace_admin_changes_it(client, role):
    client.acting_as(role)

    answer = await client.patch(
        "/mlflow/settings", json={"auto_evaluation_enabled": True}
    )

    assert answer.status_code == 403
    assert await _switch(client) is False
