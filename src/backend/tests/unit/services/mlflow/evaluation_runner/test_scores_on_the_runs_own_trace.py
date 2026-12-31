"""An evaluation puts its scores on the trace of the run it judged.

It wrote a copy of the question and the answer and scored that, so the run's own
trace never showed a score and every evaluated run stood twice in the list.
The real evaluation, store and trace; only the judge is a function.
"""

import time

import mlflow
import pytest
from mlflow.genai.scorers import scorer
from mlflow.tracing.export.async_export_queue import Task
from mlflow.tracking import MlflowClient

from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner
from src.services.mlflow.tracing import start_root_trace

from ...chat.traced_turn_support import mlflow_store
from .support import make_exec_obj, make_runner

EXPERIMENT = "chat-tools-test"
COPY = "evaluated answer"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow keeps artifacts in ./mlruns
    with mlflow_store(tmp_path, monkeypatch) as uri:
        mlflow.tracing.enable()
        yield uri


@pytest.fixture
def judged(monkeypatch):
    """What the judge was given, one (question, answer) per row."""
    seen = []

    @scorer
    def relevant(inputs, outputs):
        seen.append((inputs["query"], outputs["response"]))
        return True

    monkeypatch.setattr(
        "src.services.mlflow.evaluation_judges.judge_scorers",
        lambda *_args, **_kwargs: [relevant],
    )
    return seen


def _evaluate(store, trace_id):
    runner: MLflowEvaluationRunner = make_runner(
        exec_obj=make_exec_obj(mlflow_trace_id=trace_id),
        inputs_text="what the run was asked",
        prediction_text="what the run answered",
        experiment_name=EXPERIMENT,
        tracking_uri=store,
        judge_route=None,
    )
    run_id = runner.create_run(None)["run_id"]
    runner.complete_evaluation(run_id, None)
    return run_id


def _scores():
    """The name of each trace and the scores on it."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    found = client.search_traces(locations=[experiment.experiment_id])
    return {
        trace.data.spans[0].name: [a.name for a in trace.info.assessments]
        for trace in found
    }


def _traced(name, inputs, outputs):
    with start_root_trace(name, inputs) as root:
        root.set_outputs(outputs)
    return root.trace_id


CHAT = ("chat", {"question": "Why tides?", "prompt": "p"}, {"raw": "The moon."})
CREW = ("crew", {"request": "{'topic': 'tides'}"}, {"response": "The moon."})


@pytest.mark.parametrize("run", [CHAT, CREW], ids=["chat", "crew"])
def test_the_scores_are_on_the_runs_own_trace(store, judged, run):
    _evaluate(store, _traced(*run))

    assert _scores() == {run[0]: ["relevant"]}


def test_a_chat_is_judged_on_its_question_and_its_answer(store, judged):
    _evaluate(store, _traced(*CHAT))

    # The trace calls the answer "raw"; the run itself says what it was.
    assert judged == [("Why tides?", "what the run answered")]


def test_a_crew_is_judged_on_what_it_was_asked(store, judged):
    _evaluate(store, _traced(*CREW))

    assert judged == [("what the run was asked", "The moon.")]


def test_a_run_without_a_trace_gets_a_copy_to_score(store, judged):
    _evaluate(store, None)

    assert _scores() == {COPY: ["relevant"]}
    assert judged == [("what the run was asked", "what the run answered")]


def test_so_does_a_run_whose_trace_is_gone(store, judged):
    trace_id = _traced(*CHAT)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    client.delete_traces(experiment.experiment_id, trace_ids=[trace_id])

    _evaluate(store, trace_id)

    assert _scores() == {COPY: ["relevant"]}


def test_a_trace_that_is_still_being_sent_is_waited_for(store, judged, monkeypatch):
    """A run is evaluated the moment it ends; its trace is sent in the background.

    MLflow sends what is waiting when the evaluation chooses its experiment.
    """
    handle = Task.handle

    def slowly(task):
        time.sleep(1)
        handle(task)

    monkeypatch.setattr(Task, "handle", slowly)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    mlflow.tracing.reset()  # it chose how to send when it was set up

    trace_id = _traced(*CHAT)
    assert mlflow.get_trace(trace_id, silent=True) is None, "it was sent on the spot"
    _evaluate(store, trace_id)

    assert _scores() == {"chat": ["relevant"]}


def test_the_evaluation_lists_the_trace_it_scored(store, judged):
    trace_id = _traced(*CHAT)

    run_id = _evaluate(store, trace_id)

    linked = mlflow.search_traces(run_id=run_id, return_type="list")
    assert [trace.info.trace_id for trace in linked] == [trace_id]
