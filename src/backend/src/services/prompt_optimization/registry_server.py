"""An optimization stays on one MLflow server from its first step to its last."""

import functools
import os
from typing import Callable, ParamSpec, TypeVar

from src.services.mlflow.tracking_server import LONG_WAIT, tracking_server

Options = ParamSpec("Options")
Result = TypeVar("Result")


def on_registry_server(
    optimize: Callable[Options, Result],
) -> Callable[Options, Result]:
    """Run ``optimize`` with MLflow on the server its prompts are stored on (its
    ``registry_uri``, a keyword argument). For prompts in Databricks, MLflow
    stays where it is.
    """

    @functools.wraps(optimize)
    def run(*args: Options.args, **options: Options.kwargs) -> Result:
        # Quiet MLflow's background telemetry consumer: it resolves the tracking
        # scheme over HTTP with lazy imports, one of the threads in the
        # import-lock deadlock of an optimization. It must be set before mlflow
        # is imported, which the next line does.
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        registry_uri = str(options["registry_uri"])
        uri = None if registry_uri.startswith("databricks") else registry_uri
        with tracking_server(uri, LONG_WAIT):
            return optimize(*args, **options)

    return run
