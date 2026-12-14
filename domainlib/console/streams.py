"""Forward Python output through the process managing the live region."""

import re
import sys
import logging
from uuid import uuid4
from typing import Any, TextIO
from threading import RLock
from contextlib import (
    ExitStack,
    contextmanager,
    redirect_stderr,
    redirect_stdout,
)
from collections.abc import Callable, Generator

from domainlib.console.messages import OutputLine, MAX_LINE_LENGTH


class MessageStream:
    """Buffer console lines."""

    def __init__(
        self,
        stream: TextIO,
        send: Callable[[str | OutputLine], None],
        *,
        tee: bool = False,
    ) -> None:
        self.stream = stream
        self.send = send
        self.buffer = ""
        self.lock = RLock()
        self.source = uuid4().hex
        self.carriage = False
        self.dirty = False
        self.shown = False
        self.tee = tee

    @property
    def rich_proxied_file(self) -> TextIO:
        """Allow Rich to proxy live external frames to the terminal."""
        return getattr(self.stream, "rich_proxied_file", self.stream)

    def write(self, text: str) -> int:
        with self.lock:
            if self.tee:
                self.stream.write(text)

            for part in re.split(r"([\r\n])", text):
                if part == "\r":
                    self.carriage = True
                elif part == "\n":
                    self._emit(complete=True)
                    self.buffer, self.carriage = "", False
                elif part:
                    if self.carriage:
                        self.buffer, self.carriage = "", False

                    self.buffer = (self.buffer + part)[-MAX_LINE_LENGTH:]
                    self.dirty = True

        return len(text)

    def _emit(self, *, complete: bool) -> None:
        self.send(OutputLine(self.buffer, self.source, complete))
        self.dirty = False
        self.shown = not complete

    def flush(self) -> None:
        with self.lock:
            if self.tee:
                self.stream.flush()
            if self.dirty:
                self._emit(complete=False)

    def finish(self) -> None:
        """Finalize any partial lines when output forwarding stops."""
        with self.lock:
            if self.buffer or self.shown:
                self._emit(complete=True)

            self.buffer = ""
            self.carriage = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _handlers() -> set[logging.Handler]:
    loggers = [logging.getLogger()]
    registered = list(logging.Logger.manager.loggerDict.values())
    loggers.extend(
        item for item in registered if isinstance(item, logging.Logger)
    )

    handlers = set()
    for logger in loggers:
        handlers.update(logger.handlers)

    return handlers


@contextmanager
def forward_output(
    send: Callable[[str | OutputLine], None], *, tee: bool = False
) -> Generator[None]:
    """Use standard streams and existing logging handlers for a session."""
    with ExitStack() as resources:
        replacements = {}
        for name in ("stdout", "stderr"):
            original = getattr(sys, name)
            replacement = MessageStream(original, send, tee=tee)
            replacements[id(original)] = replacement
            redirect = redirect_stdout if name == "stdout" else redirect_stderr
            resources.enter_context(redirect(replacement))
            resources.callback(replacement.finish)

        for handler in _handlers():
            stream = getattr(handler, "stream", None)
            if id(stream) in replacements:
                handler.setStream(replacements[id(stream)])
                resources.callback(handler.setStream, stream)

        yield
