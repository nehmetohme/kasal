"""Saving an emit rule's condition, over HTTP and on a real database."""

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from src.api.triggers_router import router
from src.dependencies.providers import get_group_context, get_smart_db_session
from src.models.event_subscription import EmitRule
from src.utils.user_context import GroupContext
from tests.unit.api.conftest import register_exception_handlers


@pytest_asyncio.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(EmitRule.__table__.create)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _save(sessions, condition):
    async def session():
        async with sessions() as opened:
            yield opened
            await opened.commit()

    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    app.dependency_overrides[get_smart_db_session] = session
    app.dependency_overrides[get_group_context] = lambda: GroupContext(
        group_ids=["g1"], group_email="me@example.com", user_role="editor"
    )
    body = {"on_target": {"kind": "crew", "id": "c1"}, "event_type": "completed"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/triggers/emit-rules", json={**body, "condition": condition}
        )


async def _saved(sessions):
    async with sessions() as session:
        return list((await session.execute(select(EmitRule.condition))).scalars())


async def test_a_valid_condition_is_saved(sessions):
    answer = await _save(sessions, "score > 0.8 and state.get('region') == 'EU'")

    assert answer.status_code == 201
    assert await _saved(sessions) == [answer.json()["condition"]]


@pytest.mark.parametrize(
    "condition",
    [
        "score >",
        "import os",
        "score := 1",
        "().__class__",
        "open('file')",
        "result.format(1)",
        "[x for x in result]",
        "lambda: 1",
    ],
)
async def test_an_invalid_condition_is_refused_and_nothing_is_saved(
    sessions, condition
):
    answer = await _save(sessions, condition)

    assert answer.status_code == 400
    assert "condition" in answer.json()["detail"]
    assert await _saved(sessions) == []


@pytest.mark.parametrize("condition", [None, "", "  "])
async def test_an_empty_condition_is_no_condition(sessions, condition):
    answer = await _save(sessions, condition)

    assert (answer.status_code, answer.json()["condition"]) == (201, None)
