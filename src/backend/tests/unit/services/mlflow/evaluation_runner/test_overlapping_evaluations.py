"""Two evaluations at once, on the real MLflow library.

An evaluation is judged for minutes, so the next one often starts before it is
done. MLflow keeps the active experiment, and the run to continue, for the whole
process: each evaluation must still get a record of its own, in the experiment
of its own teamspace.
"""

import os
import shutil
import threading
from types import SimpleNamespace

import httpx
import mlflow
import openai
import pytest
from mlflow.genai.scorers import scorer
from mlflow.tracking import MlflowClient, fluent

from src.services.mlflow import mlflow_parent_setup
from src.services.mlflow.evaluation_runner import MLflowEvaluationRunner
from src.utils.user_context import GroupContext

WAIT = 10


@pytest.fixture(scope="module")
def empty_store(tmp_path_factory):
    """MLflow takes seconds to set up a store, so it is done once and copied."""
    path = tmp_path_factory.mktemp("mlflow") / "empty.db"
    MlflowClient(f"sqlite:///{path}").search_experiments()
    return path


@pytest.fixture(autouse=True)
def client(empty_store, tmp_path, monkeypatch):
    """An empty MLflow store in place of Databricks."""
    shutil.copy(empty_store, tmp_path / "mlflow.db")
    monkeypatch.chdir(tmp_path)  # MLflow keeps artifacts in ./mlruns
    before = mlflow.get_tracking_uri()
    store = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(store)
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.setenv(name, "x")  # so that it is put back afterwards
        monkeypatch.delenv(name)
    yield MlflowClient(store)
    monkeypatch.undo()
    mlflow.set_tracking_uri(before)


class _Evaluation(MLflowEvaluationRunner):
    """The real runner; judging waits until the test lets it go on."""

    def __init__(self, job_id, group_id):
        super().__init__(
            exec_obj=SimpleNamespace(
                id=1, group_id=group_id, status="COMPLETED", mlflow_trace_id=None
            ),
            job_id=job_id,
            inputs_text=f"question of {job_id}",
            prediction_text=f"answer of {job_id}",
            judge_model_route="m",
            judge_model_defaulted=False,
            experiment_name=f"experiment of {group_id}",
        )
        self.judging = threading.Event()
        self.go_on = threading.Event()
        self.judged_in = None

    def _run_genai_evaluate(self, eval_data, scorers):
        self.judged_in = mlflow.active_run().info.run_id
        self.judging.set()
        assert self.go_on.wait(WAIT)

    def _log_evaluation_results(self, eval_result, scorers):
        mlflow.log_param("judged", self.job_id)

    def start(self):
        self.run_id = self.create_run(None)["run_id"]
        return self

    def judge_in_background(self):
        thread = threading.Thread(
            target=self.complete_evaluation, args=(self.run_id, None)
        )
        thread.start()
        assert self.judging.wait(WAIT), "judging never started"
        return thread

    def finish(self, thread):
        self.go_on.set()
        thread.join(WAIT)
        assert not thread.is_alive()


def _record(client, run_id):
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    return {
        "name": run.info.run_name,
        "experiment": experiment.name,
        "job": run.data.params["job_id"],
        "judged": run.data.params.get("judged"),
    }


def _expected(job_id, group_id, judged):
    return {
        "name": f"evaluation-{job_id}",
        "experiment": f"experiment of {group_id}",
        "job": job_id,
        "judged": job_id if judged else None,
    }


@pytest.mark.parametrize("second_group", ["team-a", "team-b"])
def test_one_that_starts_while_another_is_judged_gets_its_own_record(
    client, second_group
):
    first = _Evaluation("job-1", "team-a").start()
    judging_first = first.judge_in_background()

    second = _Evaluation("job-2", second_group).start()
    judging_second = second.judge_in_background()
    second.finish(judging_second)
    first.finish(judging_first)

    assert second.run_id != first.run_id
    assert (first.judged_in, second.judged_in) == (first.run_id, second.run_id)
    assert _record(client, first.run_id) == _expected("job-1", "team-a", True)
    assert _record(client, second.run_id) == _expected("job-2", second_group, True)


@pytest.mark.parametrize("step", ["start", "judge"])
def test_another_teamspaces_evaluation_cannot_come_between(client, monkeypatch, step):
    """Team B starts one just as team A's is about to open its record."""
    ours = _Evaluation("job-1", "team-a")
    theirs = _Evaluation("job-2", "team-b")
    if step == "judge":
        ours.start()
    open_run = mlflow.start_run
    intruder = threading.Thread(target=theirs.start)

    def interrupted_then_opened(*args, **kwargs):
        if threading.current_thread() is not intruder and not intruder.ident:
            intruder.start()
            intruder.join(1.5)  # it finishes, or waits for us
        return open_run(*args, **kwargs)

    monkeypatch.setattr(mlflow, "start_run", interrupted_then_opened)
    if step == "start":
        ours.start()
    else:
        ours.finish(ours.judge_in_background())
    intruder.join(WAIT)

    assert _record(client, ours.run_id) == _expected("job-1", "team-a", step == "judge")
    assert _record(client, theirs.run_id) == _expected("job-2", "team-b", False)


def test_nothing_is_left_behind_for_the_next_run(client):
    evaluation = _Evaluation("job-1", "team-a").start()
    thread = evaluation.judge_in_background()

    assert "MLFLOW_RUN_ID" not in os.environ

    evaluation.finish(thread)


@pytest.mark.parametrize("chatting, keeps_it", [("team-b", False), ("team-a", True)])
def test_a_chat_of_another_teamspace_is_not_traced_into_this_experiment(
    monkeypatch, chatting, keeps_it
):
    """Chat tells by this binding whether MLflow points at its own experiment."""
    monkeypatch.setattr(mlflow_parent_setup, "_bound_group_key", chatting)

    _Evaluation("job-1", "team-a").start()

    assert (
        mlflow_parent_setup.owns_process_binding(GroupContext(group_ids=[chatting]))
        is keeps_it
    )


class _ReallyJudged(_Evaluation):
    """Judged by MLflow itself, with a scorer that waits for the test."""

    def _run_genai_evaluate(self, eval_data, scorers):
        @scorer
        def is_text(outputs):
            self.judging.set()
            assert self.go_on.wait(WAIT)
            return isinstance(outputs["response"], str)

        return MLflowEvaluationRunner._run_genai_evaluate(self, eval_data, [is_text])


def _traces(client):
    """Every trace in the store: its experiment, its run and what it holds."""
    mlflow.flush_trace_async_logging()
    return [
        (
            experiment.name,
            trace.info.trace_metadata.get("mlflow.sourceRun"),
            trace.data.request,
        )
        for experiment in client.search_experiments()
        for trace in client.search_traces(locations=[experiment.experiment_id])
    ]


@pytest.mark.parametrize("second_group", ["team-a", "team-b"])
def test_what_is_judged_is_stored_with_its_own_evaluation(client, second_group):
    first = _ReallyJudged("job-1", "team-a").start()
    second = _ReallyJudged("job-2", second_group).start()
    both_open = threading.Barrier(2, timeout=WAIT)
    start_span = mlflow.start_span

    def once_both_are_open(*args, **kwargs):
        both_open.wait()
        return start_span(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mlflow, "start_span", once_both_are_open)
        judging = [
            threading.Thread(target=one.complete_evaluation, args=(one.run_id, None))
            for one in (first, second)
        ]
        for thread in judging:
            thread.start()
        for one, thread in zip((first, second), judging):
            assert one.judging.wait(WAIT)
            one.finish(thread)

    assert sorted(_traces(client)) == sorted(
        [
            ("experiment of team-a", first.run_id, '{"query": "question of job-1"}'),
            (
                f"experiment of {second_group}",
                second.run_id,
                '{"query": "question of job-2"}',
            ),
        ]
    )


def test_a_model_call_made_meanwhile_is_not_recorded(client):
    """MLflow would trace every model call of the process while it evaluates."""
    evaluation = _ReallyJudged("job-1", "team-a").start()
    thread = evaluation.judge_in_background()

    answer = {
        "id": "1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "hi"},
            }
        ],
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=answer))
    openai.OpenAI(
        api_key="test",
        base_url="https://example.com",
        http_client=httpx.Client(transport=transport),
    ).chat.completions.create(
        model="m", messages=[{"role": "user", "content": "a private chat"}]
    )
    evaluation.finish(thread)

    assert [request for _, _, request in _traces(client)] == [
        '{"query": "question of job-1"}'
    ]


def test_a_run_without_a_trace_is_evaluated_on_its_own_answer_only(client):
    """A chat has none, and the experiment is full of the traces of other runs."""
    mlflow.set_experiment("experiment of team-a")
    for number in range(3):
        with mlflow.start_span(name=f"kasal:other-{number}") as span:
            span.set_inputs({"request": f"question of other-{number}"})
            span.set_outputs({"response": "answer of another run"})
    mlflow.flush_trace_async_logging()

    evaluation = _ReallyJudged("job-1", "team-a").start()
    evaluation.finish(evaluation.judge_in_background())

    judged = [row for _, run, row in _traces(client) if run == evaluation.run_id]
    assert judged == ['{"query": "question of job-1"}']
    metrics = client.get_run(evaluation.run_id).data.metrics
    assert metrics["prediction_length_mean"] == len("answer of job-1")


def test_an_answer_is_judged_while_tracing_is_switched_off(client):
    """A chat of a teamspace without MLflow switches it off for the process."""
    mlflow.tracing.disable()
    try:
        evaluation = _ReallyJudged("job-1", "team-a").start()
        evaluation.finish(evaluation.judge_in_background())
    finally:
        mlflow.tracing.enable()

    run = client.get_run(evaluation.run_id)
    assert (run.info.status, run.data.params.get("judged")) == ("FINISHED", "job-1")
