"""What every compute provider can do."""

from __future__ import annotations

import abc

from lwsp.compute.session import Session
from lwsp.settings import LaunchConfig


class ComputeProvider(abc.ABC):
    name: str

    @abc.abstractmethod
    def up(self, config: LaunchConfig) -> Session:
        """Start the server and the agent, and return the saved session."""

    @abc.abstractmethod
    def attach(self, session: Session) -> None:
        """Connect this terminal to the agent."""

    @abc.abstractmethod
    def stop(self, session: Session) -> None:
        """Shut down what `up` started, and forget the session."""

    @abc.abstractmethod
    def read_logs(self, session: Session, *, source: str = "all", lines: int = 100) -> str:
        """Read the logs directly from the machine, for when the server doesn't answer."""

    def is_gone(self, session: Session) -> bool:
        """True only when the provider confirms the machine no longer exists, for example after its time limit."""
        return False
