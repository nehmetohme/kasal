"""The contract for clearing memory, over HTTP and on a real local store.

Memory belongs to a workspace, not to one crew. So there is one way to clear it,
``DELETE /memory-backend/records``. ``POST /memory-backend/clear/{crew_id}`` is
gone: it answered success and cleared nothing.
"""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.memory_backend import get_memory_backend_service, router
from src.dependencies.providers import get_group_context
from src.models.user import User
from src.services.memory.engine import MemoryRecord
from src.services.memory.storage.local import LocalStorageBackend
from src.utils import memory_paths
from src.utils.user_context import GroupContext
from tests.unit.api.conftest import register_exception_handlers


@pytest.fixture(autouse=True)
def memory_root(tmp_path, monkeypatch):
    monkeypatch.setenv("KASAL_MEMORY_DIR", str(tmp_path))
    return tmp_path


def _store(group_id: str) -> LocalStorageBackend:
    folder = memory_paths.local_memory_store_dir(group_id)
    folder.mkdir(parents=True, exist_ok=True)
    return LocalStorageBackend(folder / "memory.db")


def _remember(group_id: str) -> None:
    _store(group_id).save([MemoryRecord(content=f"a fact of {group_id}")])


def _client(role: str) -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(router)
    user = User(id="u", personal_group_id="user_me", is_system_admin=False)
    app.dependency_overrides[get_group_context] = lambda: GroupContext(
        group_ids=["team"],
        group_email="me@example.com",
        user_role=role,
        current_user=user,
    )
    app.dependency_overrides[get_memory_backend_service] = lambda: AsyncMock(
        get_active_config=AsyncMock(return_value=None)
    )
    return TestClient(app)


def test_clearing_the_memory_of_one_crew_is_not_offered():
    _remember("team")

    answer = _client("admin").post(
        "/memory-backend/clear/crew-1", json={"memory_types": ["long_term"]}
    )

    assert answer.status_code == 404
    assert _store("team").count() == 1


def test_an_admin_clears_the_memory_of_the_workspace_and_of_no_other():
    _remember("team")
    _remember("another-team")

    answer = _client("admin").delete("/memory-backend/records")

    assert answer.status_code == 200
    assert _store("team").count() == 0
    assert _store("another-team").count() == 1


@pytest.mark.parametrize("role", ["editor", "operator"])
def test_a_member_who_is_not_an_admin_clears_nothing(role):
    _remember("team")

    answer = _client(role).delete("/memory-backend/records")

    assert answer.status_code == 403
    assert _store("team").count() == 1
