"""A save that was confirmed is in the database, whatever other requests do.

Every session of a file-backed SQLite database used to share one connection, and
a SQLite transaction belongs to the connection. A request that merely FINISHED
while another one was saving rolled that save back; the saving request then
committed nothing and still answered 200. A canvas was lost that way: the page held
a newer revision than the database, and reported a change made somewhere else.

These tests run the application's own engine in a new process, because the test
process itself uses an in-memory database.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]

SETUP = """
import asyncio, json
from sqlalchemy import text
from src.db import engine_state, session as db
from src.db.sqlite_loop_ownership import register_db_owner_loop

async def value():
    async with db.async_session_factory() as s:
        return (await s.execute(text("SELECT n FROM saves WHERE id = 1"))).scalar_one()

async def prepare():
    register_db_owner_loop()
    async with engine_state.engine.begin() as c:
        await c.execute(text("CREATE TABLE saves (id INTEGER PRIMARY KEY, n INTEGER)"))
        await c.execute(text("INSERT INTO saves VALUES (1, 0)"))

SET = text("UPDATE saves SET n = :n WHERE id = 1")
"""


def _run(tmp_path: Path, body: str) -> dict:
    """Run ``body`` (the inside of an async function) on the app's own engine."""
    script = (
        SETUP
        + "async def main():\n    await prepare()\n"
        + textwrap.indent(textwrap.dedent(body), "    ")
        + "\nprint('RESULT ' + json.dumps(asyncio.run(main())))\n"
    )
    env = {
        **os.environ,
        "DATABASE_TYPE": "sqlite",
        "SQLITE_DB_PATH": str(tmp_path / "app.db"),
        "LOG_DIR": str(tmp_path / "logs"),
        "PYTHONPATH": str(BACKEND),
    }
    env.pop("DATABASE_URI", None)
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, done.stderr[-2000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize(
    "meanwhile",
    [
        pytest.param("pass", id="another request only reads and ends"),
        pytest.param("await other.rollback()", id="another request fails"),
    ],
)
def test_another_request_cannot_undo_a_save(tmp_path, meanwhile):
    result = _run(
        tmp_path,
        f"""
        async with db.async_session_factory() as saving:
            await saving.execute(SET, {{"n": 9}})
            async with db.async_session_factory() as other:
                await other.execute(text("SELECT 1"))
                {meanwhile}
            await saving.commit()
        return {{"saved": await value()}}
        """,
    )
    assert result == {"saved": 9}


def test_another_request_cannot_confirm_a_save_that_then_fails(tmp_path):
    """The other direction: work that is rolled back must leave nothing behind."""
    result = _run(
        tmp_path,
        """
        async with db.async_session_factory() as failing:
            await failing.execute(SET, {"n": 5})
            async with db.async_session_factory() as other:
                seen = (await other.execute(text("SELECT n FROM saves"))).scalar_one()
                await other.commit()
            await failing.rollback()
        return {"seen_by_the_other": seen, "saved": await value()}
        """,
    )
    assert result == {"seen_by_the_other": 0, "saved": 0}


def test_many_saves_at_once_are_all_kept_and_none_is_refused(tmp_path):
    """The reason for the shared connection was "database is locked" with many
    writers. Each now waits for its turn, and every one of them succeeds."""
    result = _run(
        tmp_path,
        """
        async def save():
            async with db.async_session_factory() as s:
                await s.execute(text("SELECT n FROM saves"))
                await s.execute(text("UPDATE saves SET n = n + 1 WHERE id = 1"))
                await asyncio.sleep(0.002)
                await s.commit()
        done = await asyncio.gather(*(save() for _ in range(60)), return_exceptions=True)
        return {"errors": [str(e) for e in done if e], "saved": await value()}
        """,
    )
    assert result == {"errors": [], "saved": 60}


def test_a_request_can_read_while_another_one_is_saving(tmp_path):
    """A reader is never held up by a save in progress."""
    result = _run(
        tmp_path,
        """
        async with db.async_session_factory() as saving:
            await saving.execute(SET, {"n": 1})
            seen = await asyncio.wait_for(value(), timeout=2)
            await saving.rollback()
        return {"seen": seen}
        """,
    )
    assert result == {"seen": 0}


def test_foreign_keys_are_checked_on_every_connection(tmp_path):
    """The setting belongs to the connection, so each new one needs it."""
    result = _run(
        tmp_path,
        """
        async def setting():
            async with db.async_session_factory() as s:
                on = (await s.execute(text("PRAGMA foreign_keys"))).scalar_one()
                await asyncio.sleep(0.05)
                return on
        return {"on": await asyncio.gather(*(setting() for _ in range(8)))}
        """,
    )
    assert result == {"on": [1] * 8}
