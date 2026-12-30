"""``{my-topic}``: an input whose name has a hyphen is filled in like any other.

The run dialog asks for a value for such a name and CrewAI fills it in, so
Kasal's own runtime, a tool's settings and a trigger must read the same names.
"""

import json
from types import SimpleNamespace

import pytest

from src.services.execution.runtime.executor import interpolate_text
from src.services.execution.runtime.task import Task
from src.services.tools.tool_factory_utils.execution_inputs import resolve_placeholders
from src.services.triggers.queue_consumer_service import TriggerQueueConsumerService


def test_a_task_gets_the_value():
    task = Task(description="Write about {my-topic}", expected_output="{my-topic} post")

    task.interpolate_inputs({"my-topic": "tides"})

    assert task.description == "Write about tides"
    assert task.expected_output == "tides post"


def test_a_tools_setting_gets_the_value():
    settings = {"report_id": "report/{my-report}"}

    assert resolve_placeholders(settings, {"my-report": "r1"}) == 1
    assert settings == {"report_id": "report/r1"}


def test_a_trigger_does_not_repeat_a_value_the_task_already_uses():
    config = SimpleNamespace(
        tasks_yaml={"Write": {"description": "About {my-topic}"}},
        inputs={"my-topic": "tides"},
    )

    TriggerQueueConsumerService._inject_event_context(
        TriggerQueueConsumerService.__new__(TriggerQueueConsumerService), config, "crew"
    )

    assert config.tasks_yaml["Write"]["description"] == "About {my-topic}"


@pytest.mark.parametrize(
    "text",
    [
        "{my-topic}",  # no value for it
        "{-topic}",
        "{1-2}",
        "{my topic}",
        json.dumps({"other": 1}),
    ],
)
def test_other_text_in_braces_stays_as_it_is(text):
    values = {"other": "x", "-topic": "x", "1-2": "x", "my topic": "x"}

    assert interpolate_text(text, values) == text
