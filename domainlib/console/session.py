"""Terminal management and view sessions."""

import warnings
from math import isfinite
from time import monotonic
from typing import Self
from contextlib import ExitStack
from collections.abc import Callable

from rich.live import Live
from rich.text import Text
from rich.console import Group

from domainlib.console.view import ConsoleView
from domainlib.console.streams import forward_output
from domainlib.console.messages import OutputLine, OutputBuffer
from domainlib.console.transport import ProcessDisplay


class ConsoleSession:
    """Session management for console output and updates to local state."""

    def __init__(
        self,
        view: ConsoleView,
        *,
        mode: str = "auto",
        enabled: bool = True,
        isolated: bool = True,
        width: int | None = None,
        refresh_per_second: float = 10,
        message_sink: Callable[[str | OutputLine], None] | None = None,
    ) -> None:
        if mode not in {"auto", "live", "inline", "plain"}:
            raise ValueError("display must be auto, live, inline, or plain")
        if not isfinite(refresh_per_second) or refresh_per_second <= 0:
            raise ValueError("refresh_per_second must be finite and positive")

        self.view = view
        self.mode, self.enabled = mode, enabled
        self.width = width
        self.refresh_per_second = refresh_per_second
        self.interactive = self._interactive()
        self.isolated = isolated and mode != "inline" and self.interactive
        self.process = None
        self.live = None
        self.resources = None
        self.active = False
        self.next_publish = 0.0
        self.messages = OutputBuffer(getattr(view, "preview", 7))
        self.message_sink = message_sink

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close(interrupted=exc[0] is not None)

    def _interactive(self) -> bool:
        if not self.enabled or self.mode == "plain":
            return False
        return self.mode in {"live", "inline"} or self.view.console.is_terminal

    def start(self) -> None:
        if self.active:
            raise RuntimeError("Console session is already active")

        self.messages = OutputBuffer(getattr(self.view, "preview", 7))
        if self.interactive:
            if self.isolated:
                self._start_process()
            if self.process is None:
                self._start_inline()

        self.active = True

    def _start_process(self) -> None:
        process = ProcessDisplay(
            self.view, self.width, self.refresh_per_second
        )
        try:
            process.start()
        except (RuntimeError, EOFError, OSError, ValueError) as error:
            warnings.warn(
                f"Isolated console unavailable: {error}", stacklevel=2
            )
            self.isolated = False
            return

        self.process = process
        self.resources = ExitStack()
        self.resources.enter_context(forward_output(self.message))

    def _start_inline(self) -> None:
        self.live = Live(
            console=self.view.console,
            get_renderable=self.render,
            redirect_stdout=False,
            redirect_stderr=False,
            refresh_per_second=self.refresh_per_second,
            vertical_overflow="ellipsis",
            transient=True,
        )
        self.live.start()
        self.resources = ExitStack()
        self.resources.enter_context(forward_output(self.message))

    def render(self) -> Group:
        """Render external output above the primary console view."""
        return Group(self.messages.render(), self.view.render())

    def publish(self, *, force: bool = False) -> None:
        if not self.active or self.process is None:
            return

        now = monotonic()
        if not force and now < self.next_publish:
            return

        self.next_publish = now + 1 / self.refresh_per_second
        self.process.publish(self.view.snapshot())

    def message(self, text: str | OutputLine) -> None:
        if self.message_sink is not None:
            self.message_sink(text)
        if not self.enabled:
            return

        if self.process is not None:
            self.process.message(text)
        elif self.live is not None:
            self.messages.append(text)
        else:
            content = text.text if isinstance(text, OutputLine) else text
            self.view.console.print(Text(content))

    def close(self, *, interrupted: bool = False) -> None:
        if not self.active:
            return

        self.active = False
        if self.resources is not None:
            self.resources.close()
            self.resources = None

        if self.process is not None:
            self._close_process(interrupted)
            return

        if self.live is not None:
            self.live.stop()
            self.view.console.print(self.messages.render())
            self.live = None

        if self.enabled:
            self.view.report(interrupted)

    def _close_process(self, interrupted: bool) -> None:
        process, self.process = self.process, None
        process.close(self.view.snapshot(), interrupted)
        if process.error:
            self.view.console.show_cursor(True)
            warnings.warn(process.error, stacklevel=2)
            self.view.report(interrupted)
