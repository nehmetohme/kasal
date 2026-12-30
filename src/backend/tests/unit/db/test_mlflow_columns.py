"""``mlflowconfig.auto_evaluation_enabled`` on a database from before the column.

``create_all`` never ALTERs a table: an install gets the column from the self-heal
step at startup, Alembic users from the migration. Both leave the switch off.
"""

import importlib.util
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.db.self_heal import columns as heal
from src.models.all_models import Base
from src.repositories.mlflow_repository import MLflowRepository

MIGRATION = (
    Path(__file__).resolve().parents[3]
    / "migrations"
    / "versions"
    / "20261230_mlflow_auto_evaluation.py"
)
OLD_ROW = (
    "INSERT INTO mlflowconfig (id, enabled, evaluation_enabled, group_id) "
    "VALUES (1, 1, 1, 'g1')"
)


def _old_table(connection) -> None:
    """The table as it was, with a teamspace that evaluates by hand."""
    table = Base.metadata.tables["mlflowconfig"]
    table.create(connection)
    connection.exec_driver_sql(
        "ALTER TABLE mlflowconfig DROP COLUMN auto_evaluation_enabled"
    )
    connection.exec_driver_sql(OLD_ROW)


async def test_startup_adds_the_column_switched_off_and_keeps_the_row():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as connection:
        await connection.run_sync(_old_table)
        await heal._ensure_mlflow_config_columns(connection)
        await heal._ensure_mlflow_config_columns(connection)

    async with async_sessionmaker(engine)() as session:
        repository = MLflowRepository(session)
        assert await repository.is_evaluation_enabled("g1") is True
        assert await repository.is_auto_evaluation_enabled("g1") is False
    await engine.dispose()


def test_the_migration_does_the_same_and_can_be_undone():
    spec = importlib.util.spec_from_file_location("auto_evaluation", MIGRATION)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    read = "SELECT evaluation_enabled, auto_evaluation_enabled FROM mlflowconfig"

    with create_engine("sqlite://").begin() as connection:
        _old_table(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
            migration.upgrade()
            assert connection.exec_driver_sql(read).one() == (1, 0)
            migration.downgrade()
        kept = connection.exec_driver_sql("SELECT * FROM mlflowconfig").mappings().one()

    assert "auto_evaluation_enabled" not in kept
    assert kept["group_id"] == "g1"
