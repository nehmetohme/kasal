"""An emit rule's condition decides whether the event is sent.

It used to be saved and never read, so the event was always sent.
"""

import logging

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.models.event_subscription import EmitRule, EventSubscription
from src.models.schema import Schema
from src.models.trigger_queue import TriggerQueue
from src.repositories.trigger_queue_repository import TriggerQueueRepository
from src.services.triggers.emit_service import EmitService
from src.services.triggers.event_types import canonical_event_name

LOGGER = "src.services.triggers.emit_condition"


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        for model in (TriggerQueue, EventSubscription, EmitRule, Schema):
            await connection.run_sync(model.__table__.create)
    async with async_sessionmaker(engine, expire_on_commit=False)() as opened:
        yield opened
    await engine.dispose()


async def _events_sent(session, result, *conditions, event_type="completed", **rule):
    """How many events one finished run sends, with one rule per condition."""
    for condition in conditions:
        session.add(
            EmitRule(
                on_target={"kind": "crew", "id": "c1"},
                event_type=event_type,
                condition=condition,
                group_id="g1",
                **rule,
            )
        )
    session.add(
        EventSubscription(
            event_type=canonical_event_name("crew", "c1", event_type),
            target={"kind": "crew", "id": "c2"},
            group_id="g1",
            enabled=True,
        )
    )
    await session.commit()
    await EmitService(session).emit_for_completed_run(
        execution_type="crew",
        flow_id=None,
        crew_id="c1",
        group_id="g1",
        job_id="run-1",
        result=result,
        event_type=event_type,
    )
    return len(await TriggerQueueRepository(session).list_for_groups(["g1"]))


@pytest.mark.parametrize(
    ("result", "condition", "sent"),
    [
        ({"score": 0.9}, "score > 0.8", 1),
        ({"score": 0.7}, "score > 0.8", 0),
        ({"score": "0.9"}, "score > 0.8", 1),
        ({"approved": "true"}, "approved == True", 1),
        ({"review": {"score": 0.9}}, "state.get('score') > 0.8", 1),
        ('{"score": 0.7}', "score > 0.8", 0),
        ('```json\n{"score": 0.9}\n```', "score > 0.8", 1),
        ('Here it is:\n```json\n{"score": 0.9}\n```\nDone.', "score > 0.8", 1),
        ("the invoice is overdue", "'overdue' in result", 1),
        ("the invoice is paid", "'overdue' in result", 0),
    ],
)
async def test_the_event_is_sent_only_when_it_holds(session, result, condition, sent):
    assert await _events_sent(session, result, condition) == sent


@pytest.mark.parametrize("condition", [None, "", "  "])
async def test_a_rule_without_a_condition_always_sends(session, condition):
    assert await _events_sent(session, {"score": 0}, condition) == 1


@pytest.mark.parametrize("condition", ["missing > 1", "score.nope", "score >", "1 / 0"])
async def test_one_that_cannot_be_checked_sends_nothing_and_says_so(
    session, condition, caplog
):
    with caplog.at_level(logging.WARNING):
        assert await _events_sent(session, {"score": "a secret value"}, condition) == 0

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(condition in text for text in warnings)
    assert not any("a secret value" in text for text in warnings)


async def test_one_rule_that_holds_is_enough(session):
    assert (
        await _events_sent(session, {"score": 0.5}, "score > 0.8", "score > 0.4") == 1
    )


async def test_a_failed_run_is_checked_on_its_error(session):
    sent = await _events_sent(
        session, "Timeout after 30 s", "'Timeout' in result", event_type="failed"
    )
    assert sent == 1


async def test_only_a_rule_that_holds_gives_the_event_its_schema(session):
    session.add(
        EmitRule(
            on_target={"kind": "crew", "id": "c1"},
            event_type="completed",
            condition="score > 0.8",
            schema_ref="other-schema",
            group_id="g1",
        )
    )
    await _events_sent(session, {"score": 0.5}, None)

    [event] = await TriggerQueueRepository(session).list_for_groups(["g1"])
    assert event.payload["event"]["schema"] is None
