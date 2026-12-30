"""The question a judge is given for a run whose trace holds none of its own."""

import json
from types import SimpleNamespace

import pytest

from .support import make_runner


def _judged(monkeypatch, request, **runner):
    trace = SimpleNamespace(
        data=SimpleNamespace(
            request=json.dumps(request), response=json.dumps({"response": "An answer"})
        )
    )
    subject = make_runner(**runner)
    monkeypatch.setattr(subject, "_fetch_traces", lambda ids: [trace])
    records, _ = subject._prepare_eval_data(["tr-1"], None, False, False)
    return [(r["inputs"]["query"], r["outputs"]["response"]) for r in records]


def test_a_crews_answer_is_judged_against_what_the_crew_was_asked(monkeypatch):
    # What Kasal's own trace of a crew holds: the values, not the task.
    request = {"request": "{'topic': 'tides', 'run_name': 'Write'}"}
    judged = _judged(monkeypatch, request, inputs_text="Write about tides.")
    assert judged == [("Write about tides.", "An answer")]


@pytest.mark.parametrize("key", ["query", "question"])
def test_a_question_in_the_trace_is_the_one_judged(monkeypatch, key):
    judged = _judged(monkeypatch, {key: "Why tides?"}, inputs_text="Something else")
    assert judged == [("Why tides?", "An answer")]
