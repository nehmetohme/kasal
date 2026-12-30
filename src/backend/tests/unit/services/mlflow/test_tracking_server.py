"""Which MLflow server the process talks to while several jobs use MLflow.

MLflow keeps one server for the whole process. A job must stay on the server it
chose until it is done, whatever starts or ends meanwhile.
"""

import threading

import mlflow
import pytest

from src.services.mlflow.tracking_server import (
    TrackingServerBusy,
    in_use_elsewhere,
    tracking_server,
)

LOCAL = "http://127.0.0.1:1"
WAIT = 5


@pytest.fixture(autouse=True)
def process_server():
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri("databricks")
    yield
    mlflow.set_tracking_uri(before)


def test_a_job_gets_its_server_and_puts_the_old_one_back():
    with tracking_server(LOCAL):
        assert mlflow.get_tracking_uri() == LOCAL

    assert mlflow.get_tracking_uri() == "databricks"


def test_the_old_server_comes_back_after_a_failure():
    with pytest.raises(RuntimeError, match="judge failed"):
        with tracking_server(LOCAL):
            raise RuntimeError("judge failed")

    assert mlflow.get_tracking_uri() == "databricks"


def test_a_job_that_ends_does_not_move_another_one():
    earlier, longer = tracking_server(LOCAL), tracking_server(LOCAL)
    earlier.__enter__()
    longer.__enter__()

    earlier.__exit__(None, None, None)
    assert mlflow.get_tracking_uri() == LOCAL

    longer.__exit__(None, None, None)
    assert mlflow.get_tracking_uri() == "databricks"


def test_a_job_for_another_server_waits_until_the_first_is_done():
    seen = []

    def on_databricks():
        with tracking_server("databricks", wait_seconds=WAIT):
            seen.append(mlflow.get_tracking_uri())

    with tracking_server(LOCAL):
        waiting = threading.Thread(target=on_databricks)
        waiting.start()
        waiting.join(0.2)
        assert (seen, mlflow.get_tracking_uri()) == ([], LOCAL)
    waiting.join(WAIT)

    assert seen == ["databricks"]


def test_waiting_ends_with_an_error_that_says_why():
    with tracking_server(LOCAL):
        with pytest.raises(TrackingServerBusy, match="another server") as refused:
            with tracking_server("databricks", wait_seconds=0.01):
                pytest.fail("it moved the first job")
        assert mlflow.get_tracking_uri() == LOCAL

    assert refused.value.status_code == 503


def test_a_server_that_cannot_be_chosen_blocks_nobody(monkeypatch):
    with monkeypatch.context() as broken:
        broken.setattr(mlflow, "set_tracking_uri", lambda uri: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            with tracking_server(LOCAL):
                pytest.fail("it has no server")

    with tracking_server("databricks", wait_seconds=0.01):
        assert mlflow.get_tracking_uri() == "databricks"


def test_whether_a_job_uses_another_server_can_be_asked():
    assert not in_use_elsewhere("databricks")
    with tracking_server(LOCAL):
        assert in_use_elsewhere("databricks")
        assert not in_use_elsewhere(LOCAL)
    assert not in_use_elsewhere("databricks")


def test_a_job_can_keep_the_process_on_its_own_server():
    """An optimization on Databricks changes nothing, and nothing moves it."""
    with tracking_server(None):
        assert mlflow.get_tracking_uri() == "databricks"
        with tracking_server("databricks", wait_seconds=0.01):
            pass
        with pytest.raises(TrackingServerBusy):
            with tracking_server(LOCAL, wait_seconds=0.01):
                pytest.fail("it moved the optimization")


def test_it_waits_for_the_process_to_be_back_on_its_own_server():
    with tracking_server(LOCAL):
        with pytest.raises(TrackingServerBusy):
            with tracking_server(None, wait_seconds=0.01):
                pytest.fail("it is on the server of the other job")
