"""Renderer entry point."""

import sys
import signal
import traceback
from time import monotonic
from pickle import UnpicklingError
from typing import Any, BinaryIO
from importlib import import_module
from threading import Thread
from contextlib import suppress, redirect_stdout

from rich.live import Live
from rich.console import Group, Console

from domainlib.console.view import ConsoleView
from domainlib.console.messages import OutputBuffer
from domainlib.console.protocol import send, receive
from domainlib.console.transport import Mailbox


class ViewWorker:
    """Apply snapshots and refresh views under a separate clock."""

    def __init__(
        self,
        source: BinaryIO,
        output: BinaryIO,
        view: ConsoleView,
        refresh_per_second: float,
    ) -> None:
        self.source, self.output = source, output
        self.mailbox = Mailbox()
        self.view = view
        self.interval = 1 / refresh_per_second
        self.interrupted = False
        self.messages = OutputBuffer(getattr(view, "preview", 7))

    def run(self) -> None:
        live = Live(
            console=self.view.console,
            get_renderable=self.render,
            auto_refresh=False,
            transient=True,
            vertical_overflow="ellipsis",
        )
        with live:
            live.refresh()
            reader = Thread(target=self._read, daemon=True)
            reader.start()
            send(self.output, {"status": "ready"})
            self._frames(live)

        self.view.console.print(self.messages.render())
        self.view.report(self.interrupted)
        send(self.output, {"status": "closed"})

    def render(self) -> Group:
        """Render a bounded output layout for inline sessions."""
        return Group(self.messages.render(), self.view.render())

    def _read(self) -> None:
        try:
            while True:
                packet = receive(self.source)
                self.mailbox.put(packet)
                if packet["close"]:
                    return
        except (EOFError, OSError, UnpicklingError):
            self.mailbox.close(None, interrupted=True)

    def _frames(self, live: Live) -> None:
        deadline = monotonic() + self.interval
        while True:
            wait = max(0.0, deadline - monotonic())
            packet = self.mailbox.receive(timeout=wait)
            if packet is not None and self._apply(packet):
                return

            if monotonic() >= deadline:
                live.refresh()
                deadline = monotonic() + self.interval

    def _apply(self, packet: dict[str, Any]) -> bool:
        state = packet["state"]
        if state is not None:
            self.view.restore(state)

        for message in packet["messages"]:
            self.messages.append(message)

        self.interrupted = packet["interrupted"]
        return packet["close"]


def construct_view(initial: dict[str, Any]) -> ConsoleView:
    """Import the requested terminal view."""
    module, name = initial["view"].split(":", 1)
    view_type = import_module(module)
    for part in name.split("."):
        view_type = getattr(view_type, part)

    console = Console(file=sys.stderr, width=initial["width"])
    view = view_type(console=console, **initial["options"])
    view.restore(initial["state"])

    return view


def report_error(output: BinaryIO) -> None:
    """Attempt to report errors when the parent may have already exited."""
    with suppress(OSError):
        send(output, {"error": traceback.format_exc()})


def main() -> None:
    """Entry point pipe for process."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    source, output = sys.stdin.buffer, sys.stdout.buffer

    try:
        initial = receive(source)
        with redirect_stdout(sys.stderr):
            view = construct_view(initial)
            rate = initial["refresh_per_second"]
            worker = ViewWorker(source, output, view, rate)
            worker.run()
    except EOFError:
        return
    except Exception:
        report_error(output)
        raise SystemExit(1) from Exception


if __name__ == "__main__":
    main()
