"""Rendering boundary for compact, application-managed display state."""

from abc import ABC, abstractmethod
from typing import Any

from rich.console import Console, RenderableType


class ConsoleView(ABC):
    """Terminal view state reconstructed from ordinary Python snapshots.

    Note: snapshots are expected to contain presentation data only.
    """

    console: Console

    def options(self) -> dict[str, Any]:
        """Constructor options needed by the renderer process."""
        return {}

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Copy the current presentation state."""
        ...

    @abstractmethod
    def restore(self, state: dict[str, Any]) -> None:
        """Replace presentation state with a provided snapshot."""
        ...

    @abstractmethod
    def render(self) -> RenderableType:
        """Render a live frame."""
        ...

    @abstractmethod
    def report(self, interrupted: bool = False) -> None:
        """Write a final report after clearing the live region."""
        ...
