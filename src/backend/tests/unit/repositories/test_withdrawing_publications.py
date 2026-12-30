"""Withdrawing the publications of deleted crews, on a real database."""

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.models.all_models import Base
from src.models.crew_publication import CrewPublication
from src.repositories.crew_publication_repository import PublicationRepository


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine)() as session:
        for group in ("ours", "theirs"):
            session.add(
                CrewPublication(
                    entity_type="crew",
                    entity_id=f"crew-of-{group}",
                    group_id=group,
                    external_name=f"crew_of_{group}",
                    description="A crew",
                )
            )
        await session.flush()
        yield session
    await engine.dispose()


async def _published(session):
    return list(
        (await session.execute(select(CrewPublication.group_id))).scalars().all()
    )


async def test_a_workspaces_publications_are_withdrawn_without_the_others(session):
    removed = await PublicationRepository(session).delete_publications(
        "crew", group_ids=["ours"]
    )

    assert (removed, await _published(session)) == (1, ["theirs"])


async def test_withdrawing_from_every_workspace_at_once_is_refused(session):
    with pytest.raises(ValueError, match="which workspaces"):
        await PublicationRepository(session).delete_publications("crew")

    assert await _published(session) == ["ours", "theirs"]
