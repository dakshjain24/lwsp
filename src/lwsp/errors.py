"""Errors raised by `import lwsp`. Each one calls for a different reaction."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

if TYPE_CHECKING:
    from lwsp.types import EditSurvival


class LWSPError(RuntimeError):
    """Base class: any request lwsp refused or could not finish."""

    status_code = 500


class InvalidEditError(LWSPError, ValueError):
    """The edit itself is wrong (name, shape, format, ref or base model). Nothing changed: fix it and retry."""

    status_code = 400


class EditLostError(LWSPError):
    """Rounding would remove more of the edit than `max_loss` allows. Nothing changed."""

    status_code = 422

    def __init__(self, message: str, survival: dict[str, EditSurvival], max_loss: float):
        super().__init__(message)
        self.survival = survival  # only the tensors over the limit
        self.max_loss = max_loss


class ModelFrozenError(LWSPError):
    """The user froze the model and the call was told not to wait."""

    status_code = 423


class EngineError(LWSPError):
    """The server or engine failed. The message says what state it is in."""

    status_code = 503


class LaunchError(RuntimeError):
    """A launch failed for a reason you can fix or retry. Shown without a traceback."""


def explain(exc: ValidationError) -> str:
    """Say what is wrong with some settings in one line, without repeating their values, which may be secret."""
    problems = []
    for error in exc.errors(include_input=False, include_url=False):
        where = ".".join(map(str, error["loc"]))
        problems.append(f"{where}: {error['msg']}" if where else error["msg"].removeprefix("Value error, "))
    return "; ".join(problems)
