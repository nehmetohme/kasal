"""Automatic evaluation: every completed run is evaluated once, when switched on.

A run ends here through ``persist_execution_outcome``, the last write all three
paths share, on a real database. Only the MLflow calls are replaced.
"""

import asyncio
import logging
import threading
from contextlib import asynccontextmanager

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from src.models.all_models import Base
from src.models.execution_history import ExecutionHistory
from src.models.execution_trace import ExecutionTrace
from src.models.mlflow_config import MLflowConfig
from src.services.execution import cleanup, run_shutdown
from src.services.execution import status as run_status
from src.services.execution.finalization import (
    ExecutionOutcome,
    persist_execution_outcome,
)
from src.services.mlflow import automatic_evaluation, evaluation_trigger
from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner


@pytest_asyncio.fixture
async def database(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def router_session():
        async with sessions() as session:
            yield session
            await session.commit()

    async def operation(work):
        async with sessions() as session:
            return await work(session)

    monkeypatch.setattr(run_status, "execute_db_operation_smart", operation)
    monkeypatch.setattr(cleanup, "get_smart_db_session", router_session)
    monkeypatch.setattr(
        automatic_evaluation,
        "routed_scoped_session",
        asynccontextmanager(router_session),
    )
    yield sessions
    await engine.dispose()


@pytest.fixture
def evaluated(monkeypatch):
    """The runs MLflow was asked to evaluate."""
    jobs = []

    def create_run(runner, auth_context):
        jobs.append((runner.exec_obj.group_id, runner.job_id, runner.prediction_text))
        return {"experiment_id": "1", "run_id": f"evaluation-of-{runner.job_id}"}

    async def no_auth(group_id, route):
        return None

    monkeypatch.setattr(evaluation_trigger, "evaluation_auth", no_auth)
    monkeypatch.setattr(MLflowEvaluationRunner, "create_run", create_run)
    monkeypatch.setattr(
        MLflowEvaluationRunner, "complete_evaluation", lambda *args: None
    )
    return jobs


async def _switch(
    database, group_id="g1", evaluation=True, automatic=True, tracing=True
):
    async with database() as session:
        session.add(
            MLflowConfig(
                group_id=group_id,
                enabled=tracing,
                evaluation_enabled=evaluation,
                auto_evaluation_enabled=automatic,
            )
        )
        await session.commit()


async def _run(database, job_id="run-1", group_id="g1", status="RUNNING", **fields):
    async with database() as session:
        session.add(
            ExecutionHistory(job_id=job_id, status=status, group_id=group_id, **fields)
        )
        await session.commit()


async def _finish(job_id="run-1", status="COMPLETED", result="the answer"):
    outcome = await persist_execution_outcome(
        job_id, ExecutionOutcome(status, "done", result), retry_delay=0
    )
    await run_shutdown.stop_background_work()
    return outcome


async def _stored(database, job_id="run-1"):
    async with database() as session:
        query = select(ExecutionHistory).where(ExecutionHistory.job_id == job_id)
        return (await session.execute(query)).scalar_one()


async def test_the_test_run_of_an_optimization_is_not_evaluated(database, evaluated):
    """The optimization scores it itself."""
    await _switch(database)
    await _run(database, trigger_type="optimization")

    await _finish()

    assert evaluated == []


@pytest.mark.parametrize("execution_type", ["agent", "crew", "flow"])
async def test_a_completed_run_is_evaluated(database, evaluated, execution_type):
    await _switch(database)
    await _run(database, execution_type=execution_type)

    await _finish()

    assert evaluated == [("g1", "run-1", "the answer")]
    assert (await _stored(database)).mlflow_evaluation_run_id == "evaluation-of-run-1"


async def test_it_is_evaluated_once_however_often_its_end_is_written(
    database, evaluated
):
    await _switch(database)
    await _run(database)

    await _finish()
    await _finish()

    assert len(evaluated) == 1


async def test_it_is_evaluated_once_when_its_end_is_written_twice_at_once(
    database, evaluated
):
    await _switch(database)
    await _run(database)

    await asyncio.gather(_finish(), _finish())

    assert len(evaluated) == 1


async def test_a_run_already_evaluated_by_hand_is_left_alone(database, evaluated):
    await _switch(database)
    await _run(database, mlflow_evaluation_run_id="by-hand")

    await _finish()

    assert evaluated == []
    assert (await _stored(database)).mlflow_evaluation_run_id == "by-hand"


async def test_a_run_whose_completed_status_was_already_stored_is_evaluated(
    database, evaluated
):
    """The child wrote COMPLETED and was then killed, so the parent read a failure."""
    await _switch(database)
    await _run(database, status="COMPLETED", result={"content": "the answer"})

    await _finish(status="FAILED", result=None)

    assert [job for _, job, _ in evaluated] == ["run-1"]


async def test_a_run_the_cleanup_sweep_recovers_is_evaluated(database, evaluated):
    await _switch(database)
    await _run(database)
    async with database() as session:
        session.add(
            ExecutionTrace(
                job_id="run-1",
                event_source="crew",
                event_context="crew",
                event_type="crew_completed",
                output={"content": "the answer"},
            )
        )
        await session.commit()

    assert await cleanup.ExecutionCleanupService.cleanup_zombie_jobs() == 1
    await run_shutdown.stop_background_work()

    assert evaluated == [("g1", "run-1", "the answer")]


@pytest.mark.parametrize("status", ["FAILED", "CANCELLED", "STOPPED"])
async def test_a_run_that_did_not_complete_is_not_evaluated(
    database, evaluated, status
):
    await _switch(database)
    await _run(database)

    await _finish(status=status)

    assert evaluated == []


@pytest.mark.parametrize(
    "switches",
    [None, {"automatic": False}, {"evaluation": False}, {"tracing": False}],
    ids=["nothing configured", "automatic off", "evaluation off", "tracing off"],
)
async def test_nothing_is_evaluated_unless_every_switch_is_on(
    database, evaluated, switches
):
    if switches is not None:
        await _switch(database, **switches)
    await _run(database)

    await _finish()

    assert evaluated == []


async def test_another_teamspaces_switch_has_no_effect(database, evaluated):
    await _switch(database, group_id="g2")
    await _run(database, group_id="g1")
    await _run(database, job_id="run-2", group_id=None)

    await _finish()
    await _finish("run-2")

    assert evaluated == []


async def test_a_failed_evaluation_leaves_the_run_as_it_was(
    database, evaluated, monkeypatch, caplog
):
    def refuse(runner, auth_context):
        raise RuntimeError("MLflow is down")

    monkeypatch.setattr(MLflowEvaluationRunner, "create_run", refuse)
    await _switch(database)
    await _run(database)

    with caplog.at_level(logging.WARNING):
        outcome = await _finish()

    stored = await _stored(database)
    assert outcome.persisted
    assert (stored.status, stored.result, stored.error) == (
        "COMPLETED",
        "the answer",
        None,
    )
    assert any("run-1" in r.getMessage() for r in caplog.records)


async def test_the_run_does_not_wait_for_its_evaluation(
    database, evaluated, monkeypatch
):
    released = threading.Event()
    monkeypatch.setattr(
        MLflowEvaluationRunner,
        "create_run",
        lambda runner, auth: released.wait(10) and {"run_id": "late"},
    )
    await _switch(database)
    await _run(database)

    await persist_execution_outcome("run-1", ExecutionOutcome("COMPLETED", "done", "a"))
    before = (await _stored(database)).mlflow_evaluation_run_id
    released.set()
    await run_shutdown.stop_background_work()

    assert before is None
    assert (await _stored(database)).mlflow_evaluation_run_id == "late"


async def test_only_a_few_evaluations_judge_at_the_same_time(monkeypatch):
    """Each holds a thread of the pool the whole server shares."""
    judging, most, lock = 0, 0, threading.Lock()

    class Runner:
        def complete_evaluation(self, run_id, auth_context):
            nonlocal judging, most
            with lock:
                judging += 1
                most = max(most, judging)
            threading.Event().wait(0.02)
            with lock:
                judging -= 1

    for number in range(6):
        evaluation_trigger._schedule_evaluation_completion(
            Runner(), {"run_id": str(number)}, None, "run-1"
        )
    await asyncio.gather(*evaluation_trigger._PENDING_EVALUATIONS)

    assert most == evaluation_trigger.MAX_JUDGING
