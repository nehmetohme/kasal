"""The condition of an emit rule: whether a finished run's event is sent.

A condition is the same kind of expression as a flow router's, read against the
run's result, and it goes through the same evaluator (``utils/safe_eval``: no
builtins, no private names, no arbitrary calls). The result's fields can be used
by name (``score > 0.8``) or through ``state``, and the whole of it is ``result``.
"""

from types import SimpleNamespace

from src.core.exceptions import BadRequestError
from src.core.logger import LoggerManager
from src.models.event_subscription import EmitRule
from src.utils.safe_eval import UnsafeExpressionError, check_expression

logger = LoggerManager.get_instance().system


def clean_condition(condition: str | None) -> str | None:
    """The condition to save: ``None`` when it is empty.

    Raises:
        BadRequestError: It could never be evaluated
    """
    from src.services.flow_builder.modules.flow_eval_context import FLOW_CONDITION_CALLS

    text = (condition or "").strip()
    if not text:
        return None
    try:
        check_expression(text, FLOW_CONDITION_CALLS)
    except UnsafeExpressionError as error:
        raise BadRequestError(f"The condition cannot be used: {error}") from error
    return text


def rule_applies(rule: EmitRule, result: object, job_id: str) -> bool:
    """Whether the run's result meets the rule's condition; without one it does.

    A condition that cannot be checked is not met: nothing is sent, and the log
    says why, without the result.
    """
    from src.services.flow_builder.modules.flow_eval_context import (
        CONDITION_ERRORS,
        build_eval_context,
        evaluate_condition,
    )

    condition = (rule.condition or "").strip()
    if not condition:
        return True
    fields = {str(k): v for k, v in result.items()} if isinstance(result, dict) else {}
    run = SimpleNamespace(state=dict(fields) if fields else {"result": result})
    try:
        return evaluate_condition(condition, build_eval_context(run, (result,), fields))
    except CONDITION_ERRORS as error:
        logger.warning(
            "[Emit] rule %s sent nothing for run %s: its condition %r could not be "
            "checked (%s: %s)",
            rule.id,
            job_id,
            condition,
            type(error).__name__,
            error,
        )
        return False
