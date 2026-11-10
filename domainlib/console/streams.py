"""Forward Python output through the process that owns the live region."""

import sys
import logging
from threading import RLock
from contextlib import (
    ExitStack,
    contextmanager,
    redirect_stderr,
    redirect_stdout,
)


class MessageStream:
    """Buffer partial lines."""

    def __init__(self, stream, send):
        self.stream = stream
        self.send = send
        self.buffer = ""
        self.lock = RLock()

    def write(self, text: str) -> int:
        with self.lock:
            text_lines = (self.buffer + text.replace("\r", "\n")).split("\n")
            self.buffer = text_lines.pop()
            for line in text_lines:
                self.send(line)

        return len(text)

    def flush(self) -> None:
        with self.lock:
            if self.buffer:
                self.send(self.buffer)
                self.buffer = ""

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _handlers():
    loggers = [logging.getLogger()]
    registered = list(logging.Logger.manager.loggerDict.values())
    loggers.extend(
        item for item in registered if isinstance(item, logging.Logger)
    )

    return {handler for logger in loggers for handler in logger.handlers}


@contextmanager
def forward_output(send):
    """Use standard streams and existing logging handlers for a session."""
    with ExitStack() as resources:
        replacements = {}
        for name in ("stdout", "stderr"):
            original = getattr(sys, name)
            replacement = MessageStream(original, send)
            replacements[id(original)] = replacement
            redirect = redirect_stdout if name == "stdout" else redirect_stderr
            resources.enter_context(redirect(replacement))
            resources.callback(replacement.flush)

        for handler in _handlers():
            stream = getattr(handler, "stream", None)
            if id(stream) in replacements:
                handler.setStream(replacements[id(stream)])
                resources.callback(handler.setStream, stream)

        yield
